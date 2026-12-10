"""멀티턴 슬롯 상태 머신, 코퍼스 리비전 기반 stale 슬롯 정화 및 독립 질의·되묻기 포매터 모듈."""

from __future__ import annotations

from typing import Any

from src.service.documents.retrievers import OverlaySearchSnapshot


def format_clarify_message(
    plan: dict[str, Any],
    clarify_message: str | None,
) -> str:
    """라우팅 또는 Luna Stage A/B의 되묻기 사유를 사용자 친화적 한국어 안내로 포맷한다."""
    action = plan.get("action")
    if action == "confirm" and plan.get("company"):
        return f"'{plan['company']}' 공시 기준으로 확인했습니다. 어떤 지표나 항목을 조회할까요?"

    base = (clarify_message or plan.get("reason") or "").strip()
    candidates = plan.get("candidates") or []
    cand_names: list[str] = []
    for item in candidates:
        if isinstance(item, str) and item.strip():
            cand_names.append(item.strip())
        elif isinstance(item, dict) and item.get("company"):
            cand_names.append(str(item["company"]))
    cand_names = list(dict.fromkeys(cand_names))[:5]

    if cand_names:
        joined = ", ".join(cand_names)
        prefix = f"{base} " if base else ""
        return f"{prefix}어느 발행사의 공시를 조회할까요? ({joined})"
    if base:
        return base
    return "조회할 발행사명 또는 공시 항목을 조금 더 구체적으로 알려주세요."


def tracked_slots_snapshot(slot_state: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    """디버그 패널에 표시할 핵심 추적 슬롯 요약을 추출한다."""
    active_plan = slot_state.get("plan") if isinstance(slot_state.get("plan"), dict) else {}
    company = plan.get("company") or active_plan.get("company")
    doc_type = plan.get("doc_type") or active_plan.get("doc_type")
    snapshot: dict[str, Any] = {}
    if company:
        snapshot["company"] = company
    if doc_type:
        snapshot["doc_type"] = doc_type
    if slot_state.get("last_query"):
        snapshot["last_query"] = slot_state["last_query"]
    if slot_state.get("pending_confirmation"):
        snapshot["pending_confirmation"] = slot_state["pending_confirmation"]
    if slot_state.get("awaiting_metric"):
        snapshot["awaiting_metric"] = True
    return snapshot


def update_multiturn_memory(
    *,
    slot_in: dict[str, Any],
    hist_in: list[dict[str, Any]],
    sum_in: list[dict[str, Any]],
    question: str,
    standalone_query: str,
    plan: dict[str, Any],
    raw_status: str,
    contexts: list[dict[str, Any]],
    retrieved_ids: list[str],
    corpus_rev: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """단일 턴 라우팅·검색 결과를 SQLite 저장용 멀티턴 슬롯·이력·요약으로 갱신한다."""
    slot_state = dict(slot_in)
    turn_history = list(hist_in)
    turn_summaries = list(sum_in)
    action = str(plan.get("action") or raw_status)

    if raw_status == "general":
        # 일상 대화·비공시 잡담 턴은 기존 멀티턴 활성 발행사·대기 슬롯·직전 발췌를 오염시키지 않는다.
        turn_no = len(turn_history) + 1
        turn_history.append(
            {
                "turn": turn_no,
                "question": question,
                "standalone_query": standalone_query,
                "contexts": [],
            }
        )
        turn_summaries.append(
            {
                "turn": turn_no,
                "question": question[:80],
                "company": None,
                "action": "general",
                "doc_ids": [],
            }
        )
        return slot_state, turn_history, turn_summaries

    if plan.get("company"):
        slot_state["plan"] = dict(plan)

    if raw_status in {"confirm", "clarify_metric"}:
        slot_state["awaiting_metric"] = True
        slot_state.pop("pending_confirmation", None)
    elif raw_status == "clarify":
        if plan.get("suggestion"):
            slot_state["pending_confirmation"] = plan["suggestion"]
        slot_state["awaiting_metric"] = False
    else:
        slot_state["awaiting_metric"] = False
        slot_state.pop("pending_confirmation", None)

    slot_state["last_query"] = question
    if corpus_rev is not None:
        slot_state["corpus_rev"] = int(corpus_rev)
    if contexts:
        slot_state["last_contexts"] = contexts
    if retrieved_ids:
        slot_state["last_retrieved_ids"] = list(retrieved_ids)

    turn_no = len(turn_history) + 1
    turn_history.append(
        {
            "turn": turn_no,
            "question": question,
            "standalone_query": standalone_query,
            "contexts": contexts,
        }
    )
    turn_summaries.append(
        {
            "turn": turn_no,
            "question": question[:80],
            "company": plan.get("company"),
            "action": action,
            "doc_ids": [str(c.get("document_id", ""))[:10] for c in contexts],
        }
    )
    return slot_state, turn_history, turn_summaries


def sanitize_slot_state_for_snapshot(
    slot_in: dict[str, Any],
    snapshot: OverlaySearchSnapshot,
) -> dict[str, Any]:
    """문서 변경(corpus_rev 변화) 또는 사용 중단·삭제 시 기존 스레드의 stale slot_state 오염을 방지한다."""
    slot_state = dict(slot_in)
    if not slot_state:
        return slot_state

    active_ids = snapshot.active_doc_ids
    active_companies = set(snapshot.catalog.companies)
    active_doc_types = set(snapshot.catalog.doc_types)
    prev_rev = slot_state.get("corpus_rev")
    rev_changed = prev_rev != snapshot.corpus_rev

    if rev_changed:
        # 코퍼스 리비전이 변경되면 직전 발췌 캐시를 비워 편집 전·중단된 본문 재표시를 차단한다.
        slot_state.pop("last_contexts", None)
        slot_state.pop("last_retrieved_ids", None)
    else:
        raw_contexts = slot_state.get("last_contexts")
        if isinstance(raw_contexts, list):
            filtered_contexts = [
                ctx
                for ctx in raw_contexts
                if isinstance(ctx, dict) and str(ctx.get("document_id", "")) in active_ids
            ]
            if filtered_contexts:
                slot_state["last_contexts"] = filtered_contexts
            else:
                slot_state.pop("last_contexts", None)

        raw_ids = slot_state.get("last_retrieved_ids")
        if isinstance(raw_ids, list):
            filtered_ids = [str(did) for did in raw_ids if str(did) in active_ids]
            if filtered_ids:
                slot_state["last_retrieved_ids"] = filtered_ids
            else:
                slot_state.pop("last_retrieved_ids", None)

    raw_plan = slot_state.get("plan")
    if isinstance(raw_plan, dict):
        plan_copy = dict(raw_plan)
        plan_company = plan_copy.get("company")
        plan_doc_type = plan_copy.get("doc_type")
        if plan_company and str(plan_company) not in active_companies:
            slot_state.pop("plan", None)
            slot_state.pop("awaiting_metric", None)
            slot_state.pop("pending_confirmation", None)
        else:
            if (plan_doc_type and str(plan_doc_type) not in active_doc_types) or (
                plan_company
                and plan_doc_type
                and snapshot.catalog.count_scope(str(plan_company), str(plan_doc_type)) == 0
            ):
                plan_copy["doc_type"] = None
            slot_state["plan"] = plan_copy

    pending = slot_state.get("pending_confirmation")
    if pending and str(pending) not in active_companies:
        slot_state.pop("pending_confirmation", None)

    return slot_state


def record_bm25_turn_memory(
    *,
    slot_in: dict[str, Any],
    hist_in: list[dict[str, Any]],
    sum_in: list[dict[str, Any]],
    question: str,
    plan: dict[str, Any],
    contexts: list[dict[str, Any]],
    retrieved_ids: list[str],
    corpus_rev: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """bm25_top3 검색 결과를 SQLite 저장용 슬롯·이력·요약으로 갱신한다."""
    slot_state = dict(slot_in)
    turn_history = list(hist_in)
    turn_summaries = list(sum_in)
    filter_company = plan.get("company")
    if filter_company:
        slot_state["plan"] = plan
    slot_state["last_query"] = question
    if corpus_rev is not None:
        slot_state["corpus_rev"] = int(corpus_rev)
    slot_state["last_contexts"] = contexts
    slot_state["last_retrieved_ids"] = list(retrieved_ids)

    turn_no = len(turn_history) + 1
    turn_history.append(
        {
            "turn": turn_no,
            "question": question,
            "standalone_query": question,
            "contexts": contexts,
        }
    )
    turn_summaries.append(
        {
            "turn": turn_no,
            "question": question[:80],
            "company": filter_company,
            "action": "search",
            "doc_ids": [str(c.get("document_id", ""))[:10] for c in contexts],
        }
    )
    return slot_state, turn_history, turn_summaries


def format_standalone_query(question: str, plan: dict[str, Any]) -> str:
    """후속 질의에서 상속된 발행사명을 결합한 진단용 독립 질의 문자열을 생성한다."""
    company = plan.get("company")
    if company and plan.get("followup") and str(company) not in question:
        return f"{company} {question}"
    return question


__all__ = [
    "format_clarify_message",
    "format_standalone_query",
    "record_bm25_turn_memory",
    "sanitize_slot_state_for_snapshot",
    "tracked_slots_snapshot",
    "update_multiturn_memory",
]
