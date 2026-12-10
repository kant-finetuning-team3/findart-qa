"""통제형 Tool-Assisted LangGraph용 4종 읽기·발췌 도구 스키마 및 결정론적 실행기."""

from __future__ import annotations

from typing import Any

from src.rag.crag.hybrid_retriever import (
    DocCandidate,
    HybridContextualRetriever,
)
from src.rag.crag.semantic_indexer import SemanticStructureDB
from src.rag.crag.span_assembler import (
    format_focused_numbered_preview,
    format_numbered_lines,
)


def build_precision_tool_schemas(*, include_out_of_scope: bool = False) -> list[dict[str, Any]]:
    """OpenAI Responses API strict=True 호환 4종 도구 정의를 반환한다.

    기본값(include_out_of_scope=False)은 batch_eval 호환을 위해 기존 4종 스키마와
    바이트 단위로 동일하며, 서비스 모드(include_out_of_scope=True)에서만
    commit_evidence.sufficiency enum에 'out_of_scope'를 추가한다.
    """
    sufficiency_enum = ["sufficient", "partial", "insufficient", "ambiguous_clarify"]
    if include_out_of_scope:
        sufficiency_enum.append("out_of_scope")
    return [
        {
            "type": "function",
            "name": "query_struct_db",
            "description": (
                "공시의 오프라인 시맨틱·표 요약 SQLite DB를 조회합니다. "
                "회사명·기간·핵심 키워드 또는 특정 doc_ids로 관련 문서 요약과 표 목록(줄 범위·단위)을 빠르게 찾습니다."
            ),
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "company": {
                        "type": ["string", "null"],
                        "description": "발행사 정식 명칭(예: HMM, LG전자) 또는 null",
                    },
                    "period": {
                        "type": ["string", "null"],
                        "description": "연도·기수 필터(예: 2024, 제55기) 또는 null",
                    },
                    "keyword": {
                        "type": ["string", "null"],
                        "description": "주제·사업부문·계정명 키워드 또는 null",
                    },
                    "doc_ids": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "description": "요약 카드를 조회할 특정 document_id 목록 또는 null",
                    },
                },
                "required": ["company", "period", "keyword", "doc_ids"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "search_hybrid",
            "description": (
                "한국어 문맥 BM25 + 밀집 임베딩 하이브리드 검색을 수행합니다. "
                "초기 후보가 빗나갔거나 동의어·계정명 재검색, 회사 필터 완화가 필요할 때 호출하세요."
            ),
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "보정·확장된 한국어 검색 질의문",
                    },
                    "company": {
                        "type": ["string", "null"],
                        "description": "발행사 제한(완화 시 null)",
                    },
                    "doc_type": {
                        "type": ["string", "null"],
                        "description": "명시적 공시유형 제한(일반 검색 시 null)",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "반환할 상위 문서 수(1~5)",
                    },
                },
                "required": ["query", "company", "doc_type", "top_k"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "read_lines",
            "description": (
                "특정 공시 문서(doc_id)에서 1-based 줄 번호 범위 [start_line, end_line]의 원문을 읽습니다. "
                "미리보기에 없던 표 하단·합계행·각주·인접 절이나 Rank 4~5 문서 내용을 확인할 때 호출하세요. (1회 최대 80줄)"
            ),
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "string",
                        "description": "관찰된 공시 문서의 document_id",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "읽기 시작할 1-based 줄 번호",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "읽기를 마칠 1-based 줄 번호 (포함)",
                    },
                },
                "required": ["doc_id", "start_line", "end_line"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "commit_evidence",
            "description": (
                "최종 답변 모델(14B)에 전달할 정확한 문서와 원문 줄 범위(line_ranges)를 확정하고 검색을 종료합니다. "
                "표 머리글·단위·상위행·합계행·각주는 코드가 자동 부착하므로 답변에 필요한 핵심 데이터/서술 줄 범위를 정확히 지정하세요."
            ),
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "evidences": {
                        "type": "array",
                        "description": "최종 전달할 1~3개 유효 근거 목록(확신 시 1개만 담아 타사 노이즈 제거)",
                        "items": {
                            "type": "object",
                            "properties": {
                                "doc_id": {
                                    "type": "string",
                                    "description": "확정할 문서의 document_id",
                                },
                                "line_ranges": {
                                    "type": "array",
                                    "description": "해당 문서에서 발췌할 1-based [start_line, end_line] 구간 목록",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "start_line": {"type": "integer"},
                                            "end_line": {"type": "integer"},
                                        },
                                        "required": ["start_line", "end_line"],
                                        "additionalProperties": False,
                                    },
                                },
                                "reason": {
                                    "type": "string",
                                    "description": "선택 사유 1줄 요약",
                                },
                            },
                            "required": ["doc_id", "line_ranges", "reason"],
                            "additionalProperties": False,
                        },
                    },
                    "confidence": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                        "description": "high: 1개 문서로 정답 확실 / medium·low: 회사 생략 등으로 2~3개 후보 경합",
                    },
                    "sufficiency": {
                        "type": "string",
                        "enum": sufficiency_enum,
                        "description": "확보한 근거의 충분성 판정",
                    },
                    "generation_mode": {
                        "type": "string",
                        "enum": ["p0lock", "b512g"],
                        "description": "단순 단일 조회는 p0lock, 계산·비교·다중항목 나열·원인 서술은 b512g",
                    },
                    "clarify_message": {
                        "type": ["string", "null"],
                        "description": "서비스 모드에서 되묻기가 필요할 때 짧은 안내 문장, 아니면 null",
                    },
                },
                "required": [
                    "evidences",
                    "confidence",
                    "sufficiency",
                    "generation_mode",
                    "clarify_message",
                ],
                "additionalProperties": False,
            },
        },
    ]


class PrecisionToolExecutor:
    """4종 도구 호출을 SemanticStructureDB와 HybridContextualRetriever로 안전 실행한다."""

    def __init__(
        self,
        sem_db: SemanticStructureDB,
        retriever: HybridContextualRetriever,
        *,
        initial_candidates: list[DocCandidate],
        query: str,
        strict_company: str | None = None,
        strict_doc_type: str | None = None,
    ) -> None:
        self.sem_db = sem_db
        self.catalog = sem_db.catalog
        self.retriever = retriever
        self.query = query
        self.strict_company = strict_company
        self.strict_doc_type = strict_doc_type

        self.observed_docs: dict[str, DocCandidate | None] = {
            c.document_id: c for c in initial_candidates
        }
        self.all_retrieved_ids: list[str] = [c.document_id for c in initial_candidates]
        self.tool_log: list[dict[str, Any]] = []

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """단일 도구 호출을 검증·실행하고 경량 JSON 직렬화 가능 결과를 반환한다."""
        if name == "query_struct_db":
            company = self.strict_company or args.get("company")
            cards = self.sem_db.query(
                company=company,
                period=args.get("period"),
                keyword=args.get("keyword"),
                doc_ids=args.get("doc_ids"),
                limit=6,
            )
            for card in cards:
                self.observed_docs.setdefault(card["doc_id"], None)
                if card["doc_id"] not in self.all_retrieved_ids:
                    self.all_retrieved_ids.append(card["doc_id"])
            res = {"matches": len(cards), "docs": cards}
            self.tool_log.append({"tool": name, "args": args, "matches": len(cards)})
            return res

        if name == "search_hybrid":
            q = str(args.get("query") or self.query)
            comp = self.strict_company or args.get("company")
            dt = self.strict_doc_type or args.get("doc_type")
            top_k = max(1, min(int(args.get("top_k") or 5), 5))
            sr = self.retriever.search(
                q,
                company=comp,
                doc_type=dt,
                top_k=top_k,
                use_company_filter=(comp is not None),
            )
            items = []
            for rank, cand in enumerate(sr["candidates"], 1):
                self.observed_docs[cand.document_id] = cand
                if cand.document_id not in self.all_retrieved_ids:
                    self.all_retrieved_ids.append(cand.document_id)
                filing = self.catalog.filings_by_id[cand.document_id]
                card = self.sem_db.get_doc_card(cand.document_id)
                preview = format_focused_numbered_preview(
                    filing, q, cand.top_chunks, max_chars=900, idf_map=self.retriever.idf_map
                )
                items.append(
                    {
                        "rank": rank,
                        "doc_id": cand.document_id,
                        "title": card["title"],
                        "summary": card["summary"],
                        "tables": card["tables"][:6],
                        "preview": preview,
                    }
                )
            res = {"query_used": q, "filter_company": sr["filter_company"], "candidates": items}
            self.tool_log.append({"tool": name, "args": args, "hits": len(items)})
            return res

        if name == "read_lines":
            did = str(args.get("doc_id") or "")
            if did not in self.catalog.filings_by_id:
                self.tool_log.append({"tool": name, "args": args, "error": "unknown_doc_id"})
                return {"error": f"존재하지 않는 doc_id입니다: {did}"}
            self.observed_docs.setdefault(did, None)
            filing = self.catalog.filings_by_id[did]
            res = format_numbered_lines(
                filing,
                int(args.get("start_line") or 1),
                int(args.get("end_line") or 40),
                max_lines=80,
            )
            self.tool_log.append(
                {
                    "tool": name,
                    "doc_id": did[:12],
                    "range": [res["start_line"], res["end_line"]],
                }
            )
            return res

        return {"error": f"지원하지 않는 도구입니다: {name}"}
