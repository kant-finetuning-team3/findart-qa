"""보조 LLM 래퍼: 질의 변환(R4), 근거 판정·재작성(R5 CRAG), 모호성 판단(M2)."""

from __future__ import annotations

import gc
import json
import re
from typing import Any

from .config import DEFAULT_AUX_MODEL, KNOWN_COMPANIES, ContextEntry
from .retrievers import extract_subject_company

# 구어체·약어를 공시 계정 용어로 보강하기 위한 규칙 기반 보조 사전
_QUERY_EXPANSION_TERMS: tuple[tuple[str, str], ...] = (
    ("실적", "매출액 영업이익 당기순이익"),
    ("매출", "매출액 영업수익"),
    ("순익", "당기순이익"),
    ("이익률", "영업이익률 매출액 영업이익"),
    ("자사주", "자기주식 취득 처분 소각"),
    ("배당", "현금배당 배당금 배당성향"),
    ("지배구조", "이사회 사외이사 감사위원회"),
    ("특수관계자", "특수관계인 계열회사 내부거래"),
    ("유증", "유상증자 신주발행"),
)

_PERIOD_HINT_RE = re.compile(r"(20\d{2}\s*년?|제\s*\d+\s*기|당기|전기|전전기)")
_CORE_TERM_RE = re.compile(r"[A-Za-z0-9]{2,}|[가-힣]{2,}")


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    """모델 출력 문자열에서 think 태그를 제거하고 첫 JSON 객체를 추출한다."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, flags=re.S)
        if brace:
            cleaned = brace.group(0)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


class AuxLLMClient:
    """HF 로컬 모델(Qwen3-1.7B), PEFT 비활성 Base 모델, 규칙 폴백을 통합 지원한다."""

    def __init__(
        self,
        backend: str = "heuristic",
        model_name: str = DEFAULT_AUX_MODEL,
        device: str | None = None,
        max_new_tokens: int = 160,
        peft_model: Any = None,
        peft_tokenizer: Any = None,
    ) -> None:
        if backend not in {"hf", "peft_disabled", "heuristic"}:
            raise ValueError(f"지원하지 않는 보조 LLM 백엔드: {backend}")
        self.backend = backend
        self.model_name = model_name
        self._device = device
        self.max_new_tokens = max_new_tokens
        self._model = peft_model
        self._tokenizer = peft_tokenizer

    def _ensure_hf_loaded(self) -> tuple[Any, Any, str]:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self._model is None or self._tokenizer is None:
            dtype = torch.bfloat16 if dev.startswith("cuda") else torch.float32
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
            ).to(dev)
            self._model.eval()
        return self._tokenizer, self._model, dev

    def _generate_json(
        self, system_prompt: str, user_prompt: str
    ) -> dict[str, Any] | None:
        import torch

        if self.backend == "peft_disabled":
            if self._model is None or self._tokenizer is None:
                raise RuntimeError("peft_disabled 백엔드에는 model과 tokenizer가 필요합니다")
            tokenizer = self._tokenizer
            model = self._model
            dev = next(model.parameters()).device
        else:
            tokenizer, model, dev = self._ensure_hf_loaded()

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = tokenizer(prompt_text, return_tensors="pt").to(dev)
        with torch.inference_mode():
            if self.backend == "peft_disabled" and hasattr(model, "disable_adapter"):
                with model.disable_adapter():
                    out_ids = model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
            else:
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )

        gen_ids = out_ids[0, inputs["input_ids"].shape[1] :]
        decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
        return _extract_first_json_object(decoded)

    def _heuristic_transform_query(self, question: str) -> dict[str, Any]:
        expansions: list[str] = []
        for trigger, extra in _QUERY_EXPANSION_TERMS:
            if trigger in question:
                expansions.append(extra)
        rewritten = (
            f"{question} {' '.join(expansions[:2])}".strip()
            if expansions
            else question
        )

        # 접속사·쉼표 기준으로 복합 요구 질문을 최대 2개 하위 질의로 분해한다.
        sub_queries: list[str] = []
        entity = extract_subject_company(question)
        subj = entity.get("subject_company") or ""
        parts = re.split(r"(?:\s+및\s+|\s*,\s*|\s+그리고\s+)", question)
        if len(parts) >= 2:
            for part in parts[:2]:
                p_clean = part.strip(" ?.은는이가을를")
                if len(p_clean) >= 4:
                    q_sub = f"{subj} {p_clean}".strip() if subj and subj not in p_clean else p_clean
                    sub_queries.append(q_sub)
        if not sub_queries and expansions:
            sub_queries.append(f"{subj} {expansions[0]}".strip())
        return {"rewritten": rewritten, "sub_queries": sub_queries[:2]}

    def transform_query(self, question: str) -> dict[str, Any]:
        """R4 질의 변환: 공시 계정 용어로 재작성하고 최대 2개의 하위 질의를 반환한다."""
        fallback = self._heuristic_transform_query(question)
        if self.backend == "heuristic":
            return fallback

        sys_prompt = (
            "당신은 한국 상장기업 공시 검색 전문가입니다. "
            "사용자 질문을 공시 본문·표 검색에 적합하도록 재작성하고 필요 시 하위 검색 질의 최대 2개를 만드세요. "
            '반드시 JSON 객체 한 개만 출력하세요: {"rewritten": "...", "sub_queries": ["..."]}'
        )
        user_prompt = (
            f"질문: {question}\n"
            "규칙:\n"
            "1. 질문에 없는 회사명을 임의로 지어내지 마세요.\n"
            "2. 공시 용어(예: 매출액, 영업이익, 연결기준, 주당배당금, 사외이사 등)를 보강하세요.\n"
            "3. sub_queries는 최대 2개까지만 간결한 검색어 문장으로 출력하세요."
        )
        parsed = self._generate_json(sys_prompt, user_prompt)
        if not parsed:
            return fallback
        rewritten = str(parsed.get("rewritten") or fallback["rewritten"]).strip()
        raw_subs = parsed.get("sub_queries")
        sub_queries: list[str] = []
        if isinstance(raw_subs, list):
            for s in raw_subs[:2]:
                s_str = str(s).strip()
                if s_str and s_str != rewritten:
                    sub_queries.append(s_str)
        return {
            "rewritten": rewritten or question,
            "sub_queries": sub_queries or fallback["sub_queries"],
        }

    def _heuristic_grade_and_rewrite(
        self,
        question: str,
        contexts: list[ContextEntry],
        top_score: float | None = None,
    ) -> dict[str, Any]:
        joined = "\n".join(c.text for c in contexts)
        entity = extract_subject_company(question)
        subj = entity.get("subject_company")
        if subj and subj not in joined:
            return {
                "sufficient": False,
                "reason": f"검색 문맥에 지정 기업({subj}) 근거가 부족합니다",
                "rewritten_query": f"{subj} {question}",
            }
        if top_score is not None and top_score < 0.25:
            return {
                "sufficient": False,
                "reason": f"재정렬 신뢰도 점수가 낮습니다 ({top_score:.3f})",
                "rewritten_query": self._heuristic_transform_query(question)["rewritten"],
            }
        q_terms = [t for t in _CORE_TERM_RE.findall(question) if len(t) >= 2]
        if q_terms:
            hit = sum(1 for t in q_terms if t.lower() in joined.lower())
            if hit / len(q_terms) < 0.35:
                return {
                    "sufficient": False,
                    "reason": "질문 핵심 용어의 문맥 내 일치율이 낮습니다",
                    "rewritten_query": self._heuristic_transform_query(question)["rewritten"],
                }
        return {"sufficient": True, "reason": "핵심 기업·키워드 근거 포함", "rewritten_query": ""}

    def grade_and_rewrite(
        self,
        question: str,
        contexts: list[ContextEntry],
        top_score: float | None = None,
    ) -> dict[str, Any]:
        """R5 CRAG: 검색된 문맥의 충분성을 판정하고 부족 시 재검색 쿼리를 생성한다."""
        fallback = self._heuristic_grade_and_rewrite(
            question, contexts, top_score=top_score
        )
        # 지정 기업 자체가 1차 문맥에 없으면 LLM 호출 없이 즉시 재검색으로 넘긴다.
        entity = extract_subject_company(question)
        subj = entity.get("subject_company")
        joined_preview = "\n".join(c.text[:2200] for c in contexts[:2])
        if subj and subj not in joined_preview:
            return fallback

        if self.backend == "heuristic":
            return fallback

        sys_prompt = (
            "당신은 한국어 공시 QA의 근거 검증기(CRAG)입니다. "
            "검색된 공시 문맥이 질문에 정확히 답할 핵심 근거(기업·기간·표/항목 수치)를 담고 있는지 판정하세요. "
            '반드시 JSON 객체 한 개만 출력하세요: {"sufficient": true/false, "reason": "...", "rewritten_query": "..."}'
        )
        user_prompt = (
            f"질문: {question}\n\n"
            f"검색된 문맥 발췌:\n{joined_preview[:3000]}\n\n"
            "판정 지침:\n"
            "- 질문의 회사·기간·핵심 항목에 대한 근거가 문맥에 있으면 sufficient=true\n"
            "- 질문과 다른 회사거나 묻는 항목/연도 표가 빠져 있으면 sufficient=false로 두고 rewritten_query에 보강 검색 질의를 적으세요."
        )
        parsed = self._generate_json(sys_prompt, user_prompt)
        if not parsed or "sufficient" not in parsed:
            return fallback
        sufficient = bool(parsed.get("sufficient"))
        reason = str(parsed.get("reason") or fallback["reason"]).strip()
        rewritten = str(parsed.get("rewritten_query") or "").strip()
        if not sufficient and not rewritten:
            rewritten = fallback["rewritten_query"] or self._heuristic_transform_query(
                question
            )["rewritten"]
        return {
            "sufficient": sufficient,
            "reason": reason,
            "rewritten_query": rewritten,
        }

    def _heuristic_judge_ambiguity(
        self,
        question: str,
        top_candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        entity = extract_subject_company(question)
        if entity["has_exact_company"]:
            return {
                "needs_clarification": False,
                "candidate_companies": [entity["subject_company"]],
                "clarification_question": "",
                "reason": "질문에 단일 기업명이 명시되어 있습니다",
            }
        if entity["ambiguous_group"]:
            cands = entity["subject_candidates"]
            return {
                "needs_clarification": True,
                "candidate_companies": cands,
                "clarification_question": (
                    f"질문하신 '{entity['ambiguous_group']}' 관련 공시는 "
                    f"{', '.join(cands)} 중 어느 회사를 기준으로 확인해 드릴까요?"
                ),
                "reason": f"그룹 약칭({entity['ambiguous_group']}) 모호성 감지",
            }

        # 후보 기업별 최고 점수 집계
        comp_best: dict[str, float] = {}
        for cand in top_candidates:
            comp = str(cand.get("company", ""))
            sc = float(cand.get("score", 0.0))
            if comp and (comp not in comp_best or sc > comp_best[comp]):
                comp_best[comp] = sc

        ordered = sorted(comp_best.items(), key=lambda x: -x[1])
        if len(ordered) >= 2 and (ordered[0][1] - ordered[1][1]) < 0.08:
            cands = [c for c, _ in ordered[:3]]
            return {
                "needs_clarification": True,
                "candidate_companies": cands,
                "clarification_question": (
                    f"질문에 회사명이 없어 여러 기업 공시가 유사하게 검색되었습니다. "
                    f"{', '.join(cands)} 중 어느 회사의 공시를 확인해 드릴까요?"
                ),
                "reason": f"상위 기업 점수 차 미미 ({ordered[0][1]:.3f} vs {ordered[1][1]:.3f})",
            }
        return {
            "needs_clarification": False,
            "candidate_companies": [c for c, _ in ordered[:2]],
            "clarification_question": "",
            "reason": "검색 결과가 단일 기업에 집중되어 있습니다",
        }

    def judge_ambiguity(
        self,
        question: str,
        top_candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """M2: 질문과 상위 후보 분포를 보고 확인 질문 필요 여부와 되묻기 문장을 생성한다."""
        entity = extract_subject_company(question)
        fallback = self._heuristic_judge_ambiguity(question, top_candidates)
        # 질문에 단일 기업명이 정확히 명시된 경우는 오탐 방지를 위해 즉시 확정 처리한다.
        if entity["has_exact_company"]:
            return fallback
        if self.backend == "heuristic":
            return fallback

        cand_lines = []
        seen_cands: list[str] = []
        for idx, cand in enumerate(top_candidates[:5], start=1):
            comp = str(cand.get("company", ""))
            if comp and comp not in seen_cands:
                seen_cands.append(comp)
            cand_lines.append(
                f"{idx}. [{comp} | {cand.get('doc_type', '')} | score={cand.get('score', 0.0):.3f}] "
                f"{str(cand.get('snippet', ''))[:160]}"
            )
        cand_summary = "\n".join(cand_lines)

        sys_prompt = (
            "당신은 한국 기업 공시 QA 시스템의 질문 모호성 판단기입니다. "
            "질문에 회사명이 빠졌더라도 고유 제품·사업·특수 키워드로 1개 회사만 명확히 가리키면 되묻지 마세요(needs_clarification=false). "
            "여러 회사에 공통으로 해당하는 범용 질문이거나 후보 기업 점수가 비슷하게 갈릴 때만 확인 질문을 하세요(needs_clarification=true). "
            '반드시 JSON 객체 한 개만 출력하세요: {"needs_clarification": true/false, "candidate_companies": ["..."], "clarification_question": "...", "reason": "..."}'
        )
        user_prompt = (
            f"질문: {question}\n\n"
            f"1차 검색 상위 후보:\n{cand_summary}\n\n"
            f"가능한 기업 목록 참고: {', '.join(KNOWN_COMPANIES)}"
        )
        parsed = self._generate_json(sys_prompt, user_prompt)
        if not parsed or "needs_clarification" not in parsed:
            return fallback

        needs = bool(parsed.get("needs_clarification"))
        raw_cands = parsed.get("candidate_companies")
        cands = (
            [str(c).strip() for c in raw_cands if str(c).strip()]
            if isinstance(raw_cands, list)
            else seen_cands[:3]
        )
        clar_q = str(parsed.get("clarification_question") or "").strip()
        if needs and not clar_q:
            c_show = cands[:3] or seen_cands[:3] or ["삼성전자", "LG전자", "SK텔레콤"]
            clar_q = f"{', '.join(c_show)} 중 어느 회사의 공시를 기준으로 확인해 드릴까요?"
        return {
            "needs_clarification": needs,
            "candidate_companies": cands[:3],
            "clarification_question": clar_q if needs else "",
            "reason": str(parsed.get("reason") or fallback["reason"]).strip(),
        }

    def unload(self) -> None:
        """로컬 HF 보조 모델을 메모리에서 해제해 GPU VRAM을 비운다."""
        if self.backend == "hf" and (self._model is not None or self._tokenizer is not None):
            del self._model
            del self._tokenizer
            self._model = None
            self._tokenizer = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
