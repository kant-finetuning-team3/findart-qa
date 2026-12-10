"""멀티턴 슬롯 상태 머신, 코퍼스 리비전 기반 stale 슬롯 정화 및 독립 질의·되묻기 포매터 모듈."""

from __future__ import annotations

import re
from typing import Any

from src.service.documents.retrievers import OverlaySearchSnapshot
from src.service.infra.masking import mask_pii

_MARKDOWN_DELIM_RE = re.compile(r"(?:`+|\*\*|__|~~)")
_MARKDOWN_BULLET_STAR_RE = re.compile(r"(?m)^\s*\*\s+")
_MARKDOWN_ITALIC_STAR_RE = re.compile(r"(?<!\w)\*(?!\s)(.+?)(?<!\s)\*(?!\w)")
_MARKDOWN_ITALIC_UNDERSCORE_RE = re.compile(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)")
_WHITESPACE_RE = re.compile(r"\s+")
_MAX_SUMMARY_STANDALONE_CHARS = 120
_MAX_ANSWER_PREVIEW_CHARS = 160


def format_answer_preview(
    answer: str,
    *,
    max_chars: int = _MAX_ANSWER_PREVIEW_CHARS,
) -> str | None:
    """최종 답변을 PII 마스킹·마크다운/공백 정리해 최대 max_chars 길이의 1줄 요약으로 축약한다."""
    if not answer or not answer.strip():
        return None
    masked = mask_pii(answer)
    # 짝을 이루는 마크다운 강조·코드·취소선만 제거하고 기간 범위 기호(~)와 단어 내부 밑줄(_)은 보존한다.
    cleaned = _MARKDOWN_DELIM_RE.sub("", masked)
    cleaned = _MARKDOWN_BULLET_STAR_RE.sub(" ", cleaned)
    cleaned = _MARKDOWN_ITALIC_STAR_RE.sub(r"\1", cleaned)
    cleaned = _MARKDOWN_ITALIC_UNDERSCORE_RE.sub(r"\1", cleaned)
    compact = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if not compact:
        return None
    return compact[:max_chars]


def _extract_candidate_names(raw_candidates: Any) -> list[str]:
    """후보 목록(문자열 또는 dict 배열)에서 중복 없는 회사명 문자열 목록을 추출한다."""
    if not isinstance(raw_candidates, (list, tuple)):
        return []
    names: list[str] = []
    for item in raw_candidates:
        if isinstance(item, str) and item.strip():
            names.append(item.strip())
        elif isinstance(item, dict) and item.get("company"):
            names.append(str(item["company"]).strip())
    return list(dict.fromkeys(n for n in names if n))


def format_clarify_message(
    plan: dict[str, Any],
    clarify_message: str | None,
) -> str:
    """라우팅 또는 Luna Stage A/B의 되묻기 사유를 사용자 친화적 한국어 안내로 포맷한다."""
    action = plan.get("action")
    if action == "confirm" and plan.get("company"):
        return f"'{plan['company']}' 공시 기준으로 확인했습니다. 어떤 지표나 항목을 조회할까요?"

    base = (clarify_message or plan.get("reason") or "").strip()
    if plan.get("origin") == "gatekeeper_clarify":
        return base or "조회할 발행사명 또는 공시 항목을 조금 더 구체적으로 알려주세요."

    cand_names = _extract_candidate_names(plan.get("candidates"))[:5]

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
    if slot_state.get("pending_question"):
        snapshot["pending_question"] = slot_state["pending_question"]
    if slot_state.get("pending_candidates"):
        snapshot["pending_candidates"] = list(slot_state["pending_candidates"])
    if slot_state.get("last_clarify_message"):
        snapshot["last_clarify_message"] = slot_state["last_clarify_message"]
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
    clarify_message: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """단일 턴 라우팅·검색 결과를 SQLite 저장용 멀티턴 슬롯·이력·요약으로 갱신한다."""
    slot_state = dict(slot_in)
    turn_history = list(hist_in)
    turn_summaries = list(sum_in)
    action = str(plan.get("action") or raw_status)
    clean_clarify = (clarify_message or "").strip()[:300] or None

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
        compact_standalone = ((standalone_query or question).strip() or question)[
            :_MAX_SUMMARY_STANDALONE_CHARS
        ]
        turn_summaries.append(
            {
                "turn": turn_no,
                "question": question[:80],
                "standalone_query": compact_standalone,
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
        slot_state.pop("pending_question", None)
        slot_state.pop("pending_candidates", None)
        if clean_clarify:
            slot_state["last_clarify_message"] = clean_clarify
        else:
            slot_state.pop("last_clarify_message", None)
    elif raw_status in {"clarify", "unsupported_company"}:
        prev_pending_q = (slot_in.get("pending_question") or "").strip() or None
        pending_q = (plan.get("pending_question") or "").strip() or prev_pending_q
        pending_cands = _extract_candidate_names(
            plan.get("pending_candidates") or plan.get("candidates")
        )
        if pending_q:
            slot_state["pending_question"] = pending_q
        else:
            slot_state.pop("pending_question", None)
        if pending_cands:
            slot_state["pending_candidates"] = pending_cands
        else:
            slot_state.pop("pending_candidates", None)

        if raw_status == "clarify" and plan.get("suggestion"):
            slot_state["pending_confirmation"] = plan["suggestion"]
        elif raw_status == "clarify" and len(pending_cands) == 1:
            slot_state["pending_confirmation"] = pending_cands[0]
        else:
            slot_state.pop("pending_confirmation", None)
        if clean_clarify:
            slot_state["last_clarify_message"] = clean_clarify
        else:
            slot_state.pop("last_clarify_message", None)
        slot_state["awaiting_metric"] = False
    else:
        slot_state["awaiting_metric"] = False
        slot_state.pop("pending_confirmation", None)
        slot_state.pop("pending_question", None)
        slot_state.pop("pending_candidates", None)
        slot_state.pop("last_clarify_message", None)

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
    compact_standalone = ((standalone_query or question).strip() or question)[
        :_MAX_SUMMARY_STANDALONE_CHARS
    ]
    turn_summaries.append(
        {
            "turn": turn_no,
            "question": question[:80],
            "standalone_query": compact_standalone,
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
            slot_state.pop("last_clarify_message", None)
        else:
            if (plan_doc_type and str(plan_doc_type) not in active_doc_types) or (
                plan_company
                and plan_doc_type
                and snapshot.catalog.count_scope(str(plan_company), str(plan_doc_type)) == 0
            ):
                plan_copy["doc_type"] = None
            slot_state["plan"] = plan_copy

    pending = slot_state.get("pending_confirmation")
    raw_pending_cands = slot_state.get("pending_candidates")
    if pending and str(pending) not in active_companies:
        slot_state.pop("pending_confirmation", None)
        if not isinstance(raw_pending_cands, list):
            slot_state.pop("last_clarify_message", None)

    if isinstance(raw_pending_cands, list):
        filtered_cands = [
            str(cand)
            for cand in raw_pending_cands
            if isinstance(cand, str) and str(cand) in active_companies
        ]
        if filtered_cands:
            slot_state["pending_candidates"] = filtered_cands
        else:
            slot_state.pop("pending_candidates", None)
            slot_state.pop("pending_question", None)
            slot_state.pop("pending_confirmation", None)
            slot_state.pop("last_clarify_message", None)
    elif not active_companies:
        slot_state.pop("pending_candidates", None)
        slot_state.pop("pending_question", None)
        slot_state.pop("pending_confirmation", None)
        slot_state.pop("last_clarify_message", None)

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
    standalone_query: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """bm25_top3 검색 결과를 SQLite 저장용 슬롯·이력·요약으로 갱신한다."""
    slot_state = dict(slot_in)
    turn_history = list(hist_in)
    turn_summaries = list(sum_in)
    filter_company = plan.get("company")
    if filter_company:
        slot_state["plan"] = plan
    slot_state["awaiting_metric"] = False
    slot_state.pop("pending_confirmation", None)
    slot_state.pop("pending_question", None)
    slot_state.pop("pending_candidates", None)
    slot_state.pop("last_clarify_message", None)
    slot_state["last_query"] = question
    if corpus_rev is not None:
        slot_state["corpus_rev"] = int(corpus_rev)
    slot_state["last_contexts"] = contexts
    slot_state["last_retrieved_ids"] = list(retrieved_ids)

    effective_standalone = (standalone_query or question).strip() or question
    turn_no = len(turn_history) + 1
    turn_history.append(
        {
            "turn": turn_no,
            "question": question,
            "standalone_query": effective_standalone,
            "contexts": contexts,
        }
    )
    turn_summaries.append(
        {
            "turn": turn_no,
            "question": question[:80],
            "standalone_query": effective_standalone[:_MAX_SUMMARY_STANDALONE_CHARS],
            "company": filter_company,
            "action": "search",
            "doc_ids": [str(c.get("document_id", ""))[:10] for c in contexts],
        }
    )
    return slot_state, turn_history, turn_summaries


def format_standalone_query(question: str, plan: dict[str, Any]) -> str:
    """교정·보류 재개·후속 질의에서 확정된 발행사명을 반영한 진단용 독립 질의 문자열을 생성한다."""
    normalized = (plan.get("normalized_query") or "").strip()
    if normalized:
        return normalized
    company = plan.get("company")
    if company and plan.get("followup") and str(company) not in question:
        return f"{company} {question}"
    return question


__all__ = [
    "format_answer_preview",
    "format_clarify_message",
    "format_standalone_query",
    "record_bm25_turn_memory",
    "sanitize_slot_state_for_snapshot",
    "tracked_slots_snapshot",
    "update_multiturn_memory",
]
