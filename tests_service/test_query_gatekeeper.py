"""US-001: Layer 1 Fast-Path 정규화, pending_question 재개, 전단 Luna Gatekeeper 및 설정 계약 테스트."""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from src.rag.crag.query_gatekeeper import (
    GatekeeperDecision,
    QueryGatekeeperClient,
    enforce_gatekeeper_guardrails,
)
from src.rag.crag.routing_v2 import route_query
from src.rag.crag.structure_db import StructureCatalog
from src.service.config import (
    ConfigValidationError,
    ServiceFileConfig,
    ServiceSettings,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_SERVICE_DIR = REPO_ROOT / "configs" / "service"


def _make_catalog(companies: list[str] | None = None) -> StructureCatalog:
    """테스트용 소형 발행사 카탈로그를 생성한다."""
    target_companies = companies or [
        "삼성전자",
        "SK하이닉스",
        "SK텔레콤",
        "LG전자",
        "현대자동차",
        "기아",
        "한국전력",
        "HMM",
    ]
    code_map = {
        "삼성전자": "005930",
        "SK하이닉스": "000660",
        "SK텔레콤": "017670",
        "LG전자": "066570",
        "현대자동차": "005380",
        "기아": "000270",
        "한국전력": "015760",
        "HMM": "011200",
    }
    docs: list[dict[str, Any]] = []
    for idx, comp in enumerate(target_companies, start=1):
        code = code_map.get(comp, f"{idx:06d}")
        docs.append(
            {
                "document_id": f"doc_{idx}",
                "text": f"# {comp} 사업보고서\n종목코드: {code}\n당기 매출액은 100억원입니다.\n",
                "source_references": [
                    {"source_doc_id": idx, "company": comp, "doc_type": "사업보고서"}
                ],
            }
        )
    return StructureCatalog(docs)


class Layer1FastPathAndResumeTest(unittest.TestCase):
    """Layer 1 공백/대소문자 정규화, pending_question 재개, defer_unresolved 위임 및 batch_eval 격리 검증."""

    def setUp(self) -> None:
        self.catalog = _make_catalog()
        self.cfg: dict[str, Any] = {}

    def test_space_and_case_insensitive_company_fast_path(self) -> None:
        """공백·대소문자 변형 정식 회사명은 Layer 1 Fast-Path에서 즉시 확정되어야 한다."""
        cases = [
            ("SK 하이닉스 매출 알려줘", "SK하이닉스"),
            ("sk  하이닉스 영업이익", "SK하이닉스"),
            ("lg전자 영업이익 알려줘", "LG전자"),
            ("LG 전자 배당금", "LG전자"),
            ("삼성 전자 매출 알려줘", "삼성전자"),
            ("hmm 컨테이너 실적", "HMM"),
        ]
        for question, expected_company in cases:
            plan = route_query(
                question,
                {},
                self.catalog,
                self.cfg,
                mode="service",
                defer_unresolved=True,
            )
            self.assertEqual(plan["action"], "search", f"Fast-Path 실패: {question} -> {plan}")
            self.assertEqual(plan["company"], expected_company, question)
            self.assertTrue(plan["user_confirmed"], question)

        # 2글자 한글 회사명("기아")은 문장 속 우연한 공백("당기 아래")에 오매칭되면 안 된다.
        no_false_positive = route_query(
            "당기 아래 매출 알려줘",
            {},
            self.catalog,
            self.cfg,
            mode="service",
            defer_unresolved=True,
        )
        self.assertEqual(no_false_positive["action"], "needs_gatekeeper")
        self.assertIsNone(no_false_positive.get("company"))

    def test_fast_path_zero_gatekeeper_for_verified_shortcuts(self) -> None:
        """약칭·종목코드·복수 회사·순수 인사·단순 재표시는 defer_unresolved=True여도 Gatekeeper로 가지 않는다."""
        alias_plan = route_query(
            "삼전 배당 알려줘", {}, self.catalog, self.cfg, mode="service", defer_unresolved=True
        )
        self.assertEqual(alias_plan["action"], "search")
        self.assertEqual(alias_plan["company"], "삼성전자")

        code_plan = route_query(
            "005930 매출액 알려줘",
            {},
            self.catalog,
            self.cfg,
            mode="service",
            defer_unresolved=True,
        )
        self.assertEqual(code_plan["action"], "search")
        self.assertEqual(code_plan["company"], "삼성전자")

        multi_plan = route_query(
            "삼성전자와 SK 하이닉스 매출 비교해줘",
            {},
            self.catalog,
            self.cfg,
            mode="service",
            defer_unresolved=True,
        )
        self.assertEqual(multi_plan["action"], "search")
        self.assertIsNone(multi_plan.get("company"))

        greeting_plan = route_query(
            "안녕하세요", {}, self.catalog, self.cfg, mode="service", defer_unresolved=True
        )
        self.assertEqual(greeting_plan["action"], "general")

        redisplay_plan = route_query(
            "방금 답을 표로 다시 보여줘",
            {"last_contexts": ["dummy"], "plan": {"company": "삼성전자"}},
            self.catalog,
            self.cfg,
            mode="service",
            defer_unresolved=True,
        )
        self.assertEqual(redisplay_plan["action"], "redisplay")

    def test_pending_question_resume_vs_standalone_clarify_metric(self) -> None:
        """pending_question이 있으면 회사명/확인 응답 시 즉시 검색 재개, 없으면 clarify_metric 유지."""
        # 1) 처음부터 회사명 단독 입력 -> clarify_metric 유지
        for solo, expected_company in (("삼성전자", "삼성전자"), ("SK 하이닉스", "SK하이닉스")):
            solo_plan = route_query(
                solo, {}, self.catalog, self.cfg, mode="service", defer_unresolved=True
            )
            self.assertEqual(solo_plan["action"], "clarify_metric", solo)
            self.assertEqual(solo_plan["company"], expected_company, solo)

        # 2) 직전 턴이 되묻기/미보유 안내(pending_question 존재) -> 회사명 입력 시 즉시 search 재개
        resumed = route_query(
            "삼성전자",
            {
                "pending_question": "2024년 매출 알려줘",
                "pending_candidates": ["삼성전자", "SK하이닉스"],
            },
            self.catalog,
            self.cfg,
            mode="service",
            defer_unresolved=True,
        )
        self.assertEqual(resumed["action"], "search")
        self.assertEqual(resumed["company"], "삼성전자")
        self.assertTrue(resumed.get("resumed_from_pending"))
        self.assertEqual(resumed.get("normalized_query"), "삼성전자 2024년 매출 알려줘")

        # 공백 변형·대소문자·종목코드·약칭 단독 입력(remainder == "")은 0ms Fast-Path 재개
        for solo_reply, expected_comp in (
            ("SK 하이닉스", "SK하이닉스"),
            ("lg전자", "LG전자"),
            ("005930", "삼성전자"),
            ("삼전", "삼성전자"),
        ):
            resumed_solo = route_query(
                solo_reply,
                {"pending_question": "영업이익 알려줘"},
                self.catalog,
                self.cfg,
                mode="service",
                defer_unresolved=True,
            )
            self.assertEqual(resumed_solo["action"], "search", solo_reply)
            self.assertEqual(resumed_solo["company"], expected_comp, solo_reply)
            self.assertTrue(resumed_solo.get("resumed_from_pending"), solo_reply)
            self.assertEqual(
                resumed_solo.get("normalized_query"),
                f"{expected_comp} 영업이익 알려줘",
                solo_reply,
            )

        # 3) defer_unresolved=True에서는 자연어 확인·어미 포함 응답을 Layer 1이 처리하지 않고 Gatekeeper로 위임
        natural_confirm_cases = [
            ("응", {"pending_confirmation": "삼성전자", "pending_question": "매출 알려줘"}),
            ("네", {"pending_confirmation": "삼성전자", "pending_question": "매출 알려줘"}),
            ("어 맞아", {"pending_confirmation": "삼성전자", "pending_question": "매출 알려줘"}),
            ("맞아요", {"pending_confirmation": "삼성전자", "pending_question": "매출 알려줘"}),
            ("삼성전자요", {"pending_question": "매출 알려줘"}),
            ("SK 하이닉스요", {"pending_question": "영업이익 알려줘"}),
            ("005930이요", {"pending_question": "매출 알려줘"}),
            ("삼전이요", {"pending_question": "매출 알려줘"}),
            ("첫 번째 걸로", {"pending_question": "매출 알려줘"}),
            ("네", {"pending_confirmation": "HMM"}),
            ("네", {"last_clarify_message": "삼성전자 공시를 말씀하신 건가요?"}),
        ]
        for utterance, pending_state in natural_confirm_cases:
            delegated = route_query(
                utterance,
                pending_state,
                self.catalog,
                self.cfg,
                mode="service",
                defer_unresolved=True,
            )
            self.assertEqual(
                delegated["action"],
                "needs_gatekeeper",
                f"자연어 응답 위임 실패: {utterance} ({pending_state}) -> {delegated}",
            )

        # 4) defer_unresolved=False(비-Luna/폴백)는 기존 규칙 확인 동작을 100% 보존한다.
        legacy_space = route_query(
            "SK 하이닉스요",
            {"pending_question": "영업이익 알려줘"},
            self.catalog,
            self.cfg,
            mode="service",
            defer_unresolved=False,
        )
        self.assertEqual(legacy_space["action"], "search")
        self.assertEqual(legacy_space["company"], "SK하이닉스")
        self.assertTrue(legacy_space.get("resumed_from_pending"))
        self.assertEqual(legacy_space.get("normalized_query"), "SK하이닉스 영업이익 알려줘")

        legacy_yes = route_query(
            "맞아요",
            {"pending_confirmation": "삼성전자", "pending_question": "매출 알려줘"},
            self.catalog,
            self.cfg,
            mode="service",
            defer_unresolved=False,
        )
        self.assertEqual(legacy_yes["action"], "search")
        self.assertEqual(legacy_yes["company"], "삼성전자")
        self.assertEqual(legacy_yes.get("normalized_query"), "삼성전자 매출 알려줘")

        legacy_confirm = route_query(
            "네",
            {"pending_confirmation": "HMM"},
            self.catalog,
            self.cfg,
            mode="service",
            defer_unresolved=False,
        )
        self.assertEqual(legacy_confirm["action"], "confirm")
        self.assertEqual(legacy_confirm["company"], "HMM")

    def test_pending_context_negation_correction_delegates_but_fresh_query_fast_paths(self) -> None:
        """보류 문맥에서 부정·정정·제외 표현은 Gatekeeper로 위임하고, 부정 없는 새 질문은 0ms 통과한다."""
        pending_states = [
            {"pending_confirmation": "삼성전자", "pending_question": "매출 알려줘"},
            {"pending_question": "매출 알려줘"},
            {"last_clarify_message": "삼성전자 매출을 조회할까요?"},
        ]
        negation_queries = [
            "아니 삼성전자 말고 하이닉스로",
            "아니 삼성전자 말고 SK하이닉스로",
            "삼성전자 아니야",
            "아니 LG전자로",
            "삼성전자 빼고 기아로",
            "삼성전자 제외하고 알려줘",
            "아니 다른 회사로",
            "아니 005930 말고 000660으로",
            "아니 삼전 말고 현대자동차로",
        ]
        for state in pending_states:
            for q in negation_queries:
                plan = route_query(
                    q,
                    state,
                    self.catalog,
                    self.cfg,
                    mode="service",
                    defer_unresolved=True,
                )
                self.assertEqual(
                    plan["action"],
                    "needs_gatekeeper",
                    f"보류 문맥 부정·정정 오확정: {q} ({state}) -> {plan}",
                )

            # 부정·제외 표현 없는 새 완전한 질문은 보류 문맥이 있어도 0ms Fast-Path 통과
            fresh = route_query(
                "현대자동차 배당 알려줘",
                state,
                self.catalog,
                self.cfg,
                mode="service",
                defer_unresolved=True,
            )
            self.assertEqual(fresh["action"], "search", state)
            self.assertEqual(fresh["company"], "현대자동차", state)
            self.assertTrue(fresh["user_confirmed"], state)

    def test_defer_unresolved_and_batch_eval_isolation(self) -> None:
        """defer_unresolved=True(service)는 미확정 질의를 Gatekeeper에 위임하고 batch_eval/기본값은 격리된다."""
        unresolved_queries = [
            "SK 히히닉스 매출 알려줘",
            "심숭전자 매출 알려줘",
            "SK 매출 알려줘",
            "매출 알려줘",
            "영업이익은?",
            "네이버 매출 알려줘",
            "HBM3E 양산 현황 알려줘",
        ]
        for q in unresolved_queries:
            svc_plan = route_query(
                q, {}, self.catalog, self.cfg, mode="service", defer_unresolved=True
            )
            self.assertEqual(svc_plan["action"], "needs_gatekeeper", q)

            # batch_eval은 defer_unresolved=True가 넘어와도 절대 needs_gatekeeper를 반환하지 않는다.
            batch_plan = route_query(
                q, {}, self.catalog, self.cfg, mode="batch_eval", defer_unresolved=True
            )
            self.assertNotEqual(batch_plan["action"], "needs_gatekeeper", q)

        # 기본 호출(defer_unresolved=False)은 기존 접두어 경합 clarify 동작을 유지한다.
        legacy_sk = route_query("SK 매출 알려줘", {}, self.catalog, self.cfg, mode="service")
        self.assertEqual(legacy_sk["action"], "clarify")
        self.assertEqual(sorted(legacy_sk.get("candidates") or []), ["SK텔레콤", "SK하이닉스"])

    def test_short_company_switch_delegates_to_gatekeeper_with_prior_context(self) -> None:
        """직전 대화 문맥이 있을 때 짧은 회사 전환 발화는 Gatekeeper로 위임하고, 새 지표·첫 턴·batch_eval은 보호한다."""
        prior_states = [
            {"plan": {"action": "search", "company": "삼성전자"}},
            {
                "plan": {"action": "search", "company": None},
                "last_query": "HBM3E 매출은?",
                "last_contexts": [{"document_id": "doc_1"}],
            },
        ]
        short_switch_queries = [
            "SK하이닉스는?",
            "그럼 SK하이닉스도?",
            "SK하이닉스",
            "SK 하이닉스는?",
            "SK하이닉스는 어때?",
            "그럼 SK하이닉스 쪽은?",
            "000660은?",
            "그럼 000660도?",
            "000660",
            "삼전은?",
            "현대차는?",
            "그럼 하닉도?",
            "현차는?",
        ]
        for state in prior_states:
            for q in short_switch_queries:
                plan = route_query(
                    q,
                    state,
                    self.catalog,
                    self.cfg,
                    mode="service",
                    defer_unresolved=True,
                )
                self.assertEqual(
                    plan["action"],
                    "needs_gatekeeper",
                    f"짧은 회사 전환 위임 실패: {q} ({state}) -> {plan}",
                )

        # 새 구체 지표·기간·공시유형이 명시된 질의는 직전 문맥이 있어도 0ms Layer 1 Fast-Path 유지
        fast_path_cases = [
            ("SK하이닉스 영업이익은?", "SK하이닉스"),
            ("SK하이닉스 2023년 매출은?", "SK하이닉스"),
            ("그럼 SK하이닉스 영업이익은?", "SK하이닉스"),
            ("000660 매출 알려줘", "SK하이닉스"),
            ("현대차 배당 알려줘", "현대자동차"),
            ("SK하이닉스 사업보고서", "SK하이닉스"),
            ("삼성전자 어음 현황은?", "삼성전자"),
        ]
        active_state = {"plan": {"action": "search", "company": "삼성전자"}}
        for q, expected_comp in fast_path_cases:
            plan = route_query(
                q,
                active_state,
                self.catalog,
                self.cfg,
                mode="service",
                defer_unresolved=True,
            )
            self.assertEqual(plan["action"], "search", f"0ms Fast-Path 깨짐: {q} -> {plan}")
            self.assertEqual(plan["company"], expected_comp, q)

        # 직전 대화 문맥이 없는 첫 턴의 회사 단독 입력은 clarify_metric 유지
        for solo, expected_comp in (("SK하이닉스", "SK하이닉스"), ("삼성전자", "삼성전자")):
            first_turn = route_query(
                solo,
                {},
                self.catalog,
                self.cfg,
                mode="service",
                defer_unresolved=True,
            )
            self.assertEqual(first_turn["action"], "clarify_metric", solo)
            self.assertEqual(first_turn["company"], expected_comp, solo)

        # batch_eval 및 defer_unresolved=False 경로는 짧은 전환 발화에도 절대 needs_gatekeeper를 반환하지 않는다.
        for q in ("SK하이닉스는?", "그럼 SK하이닉스도?", "SK하이닉스", "000660은?", "현대차는?"):
            batch_plan = route_query(
                q,
                active_state,
                self.catalog,
                self.cfg,
                mode="batch_eval",
                defer_unresolved=True,
            )
            self.assertNotEqual(batch_plan["action"], "needs_gatekeeper", q)

            legacy_plan = route_query(
                q,
                active_state,
                self.catalog,
                self.cfg,
                mode="service",
                defer_unresolved=False,
            )
            self.assertNotEqual(legacy_plan["action"], "needs_gatekeeper", q)
        self.assertEqual(
            route_query(
                "SK하이닉스",
                active_state,
                self.catalog,
                self.cfg,
                mode="service",
                defer_unresolved=False,
            )["action"],
            "clarify_metric",
        )


class QueryGatekeeperClientTest(unittest.TestCase):
    """전단 Luna Gatekeeper 6종 판정, 결정론적 안전장치, 캐시 무효화 및 루프백 위생 검증."""

    def setUp(self) -> None:
        self.companies = [
            "삼성전자",
            "SK하이닉스",
            "SK텔레콤",
            "LG전자",
            "현대자동차",
            "기아",
            "한국전력",
            "HMM",
        ]

    @staticmethod
    def _mock_transport(response_map: dict[str, dict[str, Any]], call_counter: dict[str, int]):
        def _transport(
            *,
            model: str,
            reasoning_effort: str,
            instructions: str,
            input_text: str,
            schema_name: str,
            schema: dict[str, Any],
        ) -> tuple[str, dict[str, int]]:
            call_counter["n"] += 1
            payload = json.loads(input_text)
            q = payload["question"]
            resp = response_map[q]
            return (
                json.dumps(resp, ensure_ascii=False),
                {"input_tokens": 120, "output_tokens": 45, "reasoning_tokens": 0},
            )

        return _transport

    def test_six_decisions_via_structured_output(self) -> None:
        """6종 판정(resolve, inherit_active, search_all, clarify, unsupported_company, out_of_scope) 검증."""
        responses: dict[str, dict[str, Any]] = {
            "SK 히히닉스 매출 알려줘": {
                "decision": "resolve",
                "confidence": "high",
                "company": "SK하이닉스",
                "candidates": ["SK하이닉스"],
                "matched_span": "SK 히히닉스",
                "unsupported_company_name": None,
                "normalized_query": "SK하이닉스 매출 알려줘",
                "pending_question": None,
                "user_message": None,
                "reason": "SK하이닉스 명백한 오타 교정",
            },
            "심숭전자 매출 알려줘": {
                "decision": "resolve",
                "confidence": "high",
                "company": "삼성전자",
                "candidates": ["삼성전자"],
                "matched_span": "심숭전자",
                "unsupported_company_name": None,
                "normalized_query": "삼성전자 매출 알려줘",
                "pending_question": None,
                "user_message": None,
                "reason": "삼성전자 오타 교정",
            },
            "SK 매출 알려줘": {
                "decision": "clarify",
                "confidence": "medium",
                "company": None,
                "candidates": ["SK하이닉스", "SK텔레콤"],
                "matched_span": "SK",
                "unsupported_company_name": None,
                "normalized_query": None,
                "pending_question": "매출 알려줘",
                "user_message": "SK 계열사 중 어느 기업의 매출을 조회할까요?",
                "reason": "복수 SK 계열사 경합",
            },
            "매출 알려줘": {
                "decision": "clarify",
                "confidence": "high",
                "company": None,
                "candidates": [],
                "matched_span": None,
                "unsupported_company_name": None,
                "normalized_query": None,
                "pending_question": "매출 알려줘",
                "user_message": "어느 기업의 매출을 조회할까요?",
                "reason": "첫 턴 기업명 누락",
            },
            "영업이익은?": {
                "decision": "inherit_active",
                "confidence": "high",
                "company": "삼성전자",
                "candidates": [],
                "matched_span": None,
                "unsupported_company_name": None,
                "normalized_query": "삼성전자 영업이익은?",
                "pending_question": None,
                "user_message": None,
                "reason": "직전 활성 회사 삼성전자 상속",
            },
            "HBM3E 양산 현황 알려줘": {
                "decision": "search_all",
                "confidence": "high",
                "company": None,
                "candidates": [],
                "matched_span": None,
                "unsupported_company_name": None,
                "normalized_query": None,
                "pending_question": None,
                "user_message": None,
                "reason": "고유 제품 키워드 전체 검색",
            },
            "네이버 매출 알려줘": {
                "decision": "unsupported_company",
                "confidence": "high",
                "company": None,
                "candidates": [],
                "matched_span": "네이버",
                "unsupported_company_name": "네이버",
                "normalized_query": None,
                "pending_question": "매출 알려줘",
                "user_message": "네이버 공시는 현재 보유하고 있지 않습니다.",
                "reason": "미보유 실존 기업",
            },
            "삼성SDI 영업이익 알려줘": {
                "decision": "unsupported_company",
                "confidence": "high",
                "company": None,
                "candidates": [],
                "matched_span": "삼성SDI",
                "unsupported_company_name": "삼성SDI",
                "normalized_query": None,
                # LLM이 미보유 기업명을 남겼더라도 안전장치가 정제해야 한다.
                "pending_question": "삼성SDI 영업이익 알려줘",
                "user_message": "삼성SDI 공시는 현재 보유하고 있지 않습니다.",
                "reason": "미보유 실존 기업",
            },
            "오늘 서울 날씨 어때?": {
                "decision": "out_of_scope",
                "confidence": "high",
                "company": None,
                "candidates": [],
                "matched_span": None,
                "unsupported_company_name": None,
                "normalized_query": None,
                "pending_question": None,
                "user_message": "기업 공시와 관련된 질문을 입력해 주세요.",
                "reason": "비공시 잡담",
            },
        }
        calls = {"n": 0}
        client = QueryGatekeeperClient(transport=self._mock_transport(responses, calls))

        d_sk, meta_sk = client.evaluate(
            question="SK 히히닉스 매출 알려줘", available_companies=self.companies
        )
        self.assertEqual(d_sk.decision, "resolve")
        self.assertEqual(d_sk.company, "SK하이닉스")
        self.assertEqual(d_sk.normalized_query, "SK하이닉스 매출 알려줘")
        self.assertEqual(meta_sk["input_tokens"], 120)

        d_sec, _ = client.evaluate(
            question="심숭전자 매출 알려줘", available_companies=self.companies
        )
        self.assertEqual(d_sec.decision, "resolve")
        self.assertEqual(d_sec.company, "삼성전자")

        d_ambig, _ = client.evaluate(question="SK 매출 알려줘", available_companies=self.companies)
        self.assertEqual(d_ambig.decision, "clarify")
        self.assertEqual(d_ambig.candidates, ["SK하이닉스", "SK텔레콤"])
        self.assertEqual(d_ambig.pending_question, "매출 알려줘")

        d_missing, _ = client.evaluate(question="매출 알려줘", available_companies=self.companies)
        self.assertEqual(d_missing.decision, "clarify")
        self.assertEqual(d_missing.pending_question, "매출 알려줘")

        d_inherit, _ = client.evaluate(
            question="영업이익은?",
            available_companies=self.companies,
            active_company="삼성전자",
            recent_turn_summaries=[{"turn": 1, "question": "삼성전자 매출은?"}],
        )
        self.assertEqual(d_inherit.decision, "inherit_active")
        self.assertEqual(d_inherit.company, "삼성전자")
        self.assertEqual(d_inherit.normalized_query, "삼성전자 영업이익은?")

        d_all, _ = client.evaluate(
            question="HBM3E 양산 현황 알려줘", available_companies=self.companies
        )
        self.assertEqual(d_all.decision, "search_all")

        d_naver, _ = client.evaluate(
            question="네이버 매출 알려줘", available_companies=self.companies
        )
        self.assertEqual(d_naver.decision, "unsupported_company")
        self.assertEqual(d_naver.unsupported_company_name, "네이버")
        self.assertEqual(d_naver.pending_question, "매출 알려줘")

        d_sdi, _ = client.evaluate(
            question="삼성SDI 영업이익 알려줘", available_companies=self.companies
        )
        self.assertEqual(d_sdi.decision, "unsupported_company")
        self.assertEqual(d_sdi.pending_question, "영업이익 알려줘")

        d_oos, _ = client.evaluate(
            question="오늘 서울 날씨 어때?", available_companies=self.companies
        )
        self.assertEqual(d_oos.decision, "out_of_scope")

    def test_deterministic_guardrails_whitelist_confidence_and_number_preservation(self) -> None:
        """화이트리스트 강등, medium/low 확신도 강등, normalized_query 숫자 보존 폴백을 검증한다."""
        # 1) 카탈로그 화이트리스트에 없는 회사명으로 resolve -> clarify 강등
        raw_unlisted = GatekeeperDecision(
            decision="resolve",
            confidence="high",
            company="네이버",
            candidates=["네이버", "삼성전자"],
            matched_span="네이바",
            normalized_query="네이버 매출",
            reason="오타 교정",
        )
        guarded_unlisted = enforce_gatekeeper_guardrails(
            raw_unlisted,
            question="네이바 매출 알려줘",
            available_companies=self.companies,
            active_company=None,
        )
        self.assertEqual(guarded_unlisted.decision, "clarify")
        self.assertIsNone(guarded_unlisted.company)
        self.assertEqual(guarded_unlisted.candidates, ["삼성전자"])

        # 2) resolve confidence != high -> clarify 강등 및 후보 보존
        raw_medium = GatekeeperDecision(
            decision="resolve",
            confidence="medium",
            company="삼성전자",
            candidates=[],
            matched_span="삼선",
            normalized_query="삼성전자 매출 알려줘",
            reason="약한 유사도",
        )
        guarded_medium = enforce_gatekeeper_guardrails(
            raw_medium,
            question="삼선 매출 알려줘",
            available_companies=self.companies,
            active_company=None,
        )
        self.assertEqual(guarded_medium.decision, "clarify")
        self.assertIsNone(guarded_medium.company)
        self.assertIn("삼성전자", guarded_medium.candidates)
        self.assertEqual(guarded_medium.pending_question, "삼선 매출 알려줘")

        # 3) inherit_active 시 active_company 부재 -> clarify 강등
        raw_bad_inherit = GatekeeperDecision(
            decision="inherit_active",
            confidence="high",
            company="삼성전자",
            normalized_query="삼성전자 영업이익은?",
            reason="상속 시도",
        )
        guarded_inherit = enforce_gatekeeper_guardrails(
            raw_bad_inherit,
            question="영업이익은?",
            available_companies=self.companies,
            active_company=None,
        )
        self.assertEqual(guarded_inherit.decision, "clarify")
        self.assertIsNone(guarded_inherit.company)

        # 4) normalized_query가 숫자·연도·기수 토큰을 유실하면 matched_span 최소 치환으로 폴백
        raw_lost_nums = GatekeeperDecision(
            decision="resolve",
            confidence="high",
            company="삼성전자",
            matched_span="심숭전자",
            normalized_query="삼성전자 매출은?",
            reason="오타 교정",
        )
        guarded_nums = enforce_gatekeeper_guardrails(
            raw_lost_nums,
            question="작년 심숭전자 제56기 2024년 3분기 매출은?",
            available_companies=self.companies,
            active_company=None,
        )
        self.assertEqual(guarded_nums.decision, "resolve")
        self.assertEqual(
            guarded_nums.normalized_query,
            "작년 삼성전자 제56기 2024년 3분기 매출은?",
        )

        # 5) matched_span이 원문에 없으면 {company} {question}으로 안전 폴백
        raw_no_span = GatekeeperDecision(
            decision="resolve",
            confidence="high",
            company="SK하이닉스",
            matched_span="없는문자열",
            normalized_query="SK하이닉스 매출",
            reason="오타 교정",
        )
        guarded_no_span = enforce_gatekeeper_guardrails(
            raw_no_span,
            question="SK 히히닉스 2025년 1분기 매출은?",
            available_companies=self.companies,
            active_company=None,
        )
        self.assertEqual(
            guarded_no_span.normalized_query,
            "SK하이닉스 SK 히히닉스 2025년 1분기 매출은?",
        )

    def test_disk_cache_invalidation_on_corpus_rev_and_companies_change(self) -> None:
        """corpus_rev 또는 available_companies 변경 시 디스크 캐시가 자동 무효화되어야 한다."""
        responses = {
            "심숭전자 매출 알려줘": {
                "decision": "resolve",
                "confidence": "high",
                "company": "삼성전자",
                "candidates": ["삼성전자"],
                "matched_span": "심숭전자",
                "unsupported_company_name": None,
                "normalized_query": "삼성전자 매출 알려줘",
                "pending_question": None,
                "user_message": None,
                "reason": "오타 교정",
            }
        }
        calls = {"n": 0}
        with TemporaryDirectory() as tmp:
            client = QueryGatekeeperClient(
                cache_dir=Path(tmp),
                transport=self._mock_transport(responses, calls),
            )
            _, meta1 = client.evaluate(
                question="심숭전자 매출 알려줘",
                available_companies=self.companies,
                corpus_rev=1,
            )
            self.assertFalse(meta1["cache_hit"])
            self.assertEqual(calls["n"], 1)

            # 동일 corpus_rev + 동일 회사 목록 -> 캐시 히트
            _, meta2 = client.evaluate(
                question="심숭전자 매출 알려줘",
                available_companies=list(reversed(self.companies)),
                corpus_rev=1,
            )
            self.assertTrue(meta2["cache_hit"])
            self.assertEqual(calls["n"], 1)

            # corpus_rev 변경 -> 캐시 무효화
            _, meta3 = client.evaluate(
                question="심숭전자 매출 알려줘",
                available_companies=self.companies,
                corpus_rev=2,
            )
            self.assertFalse(meta3["cache_hit"])
            self.assertEqual(calls["n"], 2)

            # 회사 목록 변경 -> 캐시 무효화
            _, meta4 = client.evaluate(
                question="심숭전자 매출 알려줘",
                available_companies=[*self.companies, "네이버"],
                corpus_rev=2,
            )
            self.assertFalse(meta4["cache_hit"])
            self.assertEqual(calls["n"], 3)

    def test_pending_context_payload_cache_invalidation_and_resume_pending(self) -> None:
        """보류 문맥 4종 payload 전달, 캐시 무효화 및 7종 resume_pending 판정을 검증한다."""
        captured_payloads: list[dict[str, Any]] = []

        def _transport(
            *,
            model: str,
            reasoning_effort: str,
            instructions: str,
            input_text: str,
            schema_name: str,
            schema: dict[str, Any],
        ) -> tuple[str, dict[str, int]]:
            payload = json.loads(input_text)
            captured_payloads.append(payload)
            comp = payload.get("pending_confirmation") or "삼성전자"
            pq = payload.get("pending_question") or "2024년 3분기 매출 알려줘"
            out = {
                "decision": "resume_pending",
                "confidence": "high",
                "company": comp,
                "candidates": [comp],
                "matched_span": None,
                "unsupported_company_name": None,
                "normalized_query": f"{comp} {pq}",
                "pending_question": pq,
                "user_message": None,
                "reason": "사용자 긍정 확인으로 보류 질문 재개",
            }
            return (
                json.dumps(out, ensure_ascii=False),
                {"input_tokens": 140, "output_tokens": 42, "reasoning_tokens": 0},
            )

        with TemporaryDirectory() as tmp:
            client = QueryGatekeeperClient(cache_dir=Path(tmp), transport=_transport)
            d1, meta1 = client.evaluate(
                question="어 맞아",
                available_companies=self.companies,
                pending_confirmation="삼성전자",
                pending_candidates=["삼성전자", "LG전자"],
                pending_question="2024년 3분기 연결 매출액 알려줘",
                last_clarify_message="'삼성전자' 공시를 말씀하신 건가요?",
                corpus_rev=1,
            )
            self.assertEqual(d1.decision, "resume_pending")
            self.assertEqual(d1.company, "삼성전자")
            self.assertEqual(d1.normalized_query, "삼성전자 2024년 3분기 연결 매출액 알려줘")
            self.assertFalse(meta1["cache_hit"])
            self.assertEqual(len(captured_payloads), 1)
            self.assertEqual(captured_payloads[0]["pending_confirmation"], "삼성전자")
            self.assertEqual(captured_payloads[0]["pending_candidates"], ["삼성전자", "LG전자"])
            self.assertEqual(
                captured_payloads[0]["pending_question"], "2024년 3분기 연결 매출액 알려줘"
            )
            self.assertEqual(
                captured_payloads[0]["last_clarify_message"],
                "'삼성전자' 공시를 말씀하신 건가요?",
            )

            # 동일 보류 문맥 재호출 -> 캐시 히트
            _, meta_hit = client.evaluate(
                question="어 맞아",
                available_companies=self.companies,
                pending_confirmation="삼성전자",
                pending_candidates=["삼성전자", "LG전자"],
                pending_question="2024년 3분기 연결 매출액 알려줘",
                last_clarify_message="'삼성전자' 공시를 말씀하신 건가요?",
                corpus_rev=1,
            )
            self.assertTrue(meta_hit["cache_hit"])
            self.assertEqual(len(captured_payloads), 1)

            # 보류 문맥 4종 중 하나라도 바뀌면 캐시 무효화
            _, meta_c1 = client.evaluate(
                question="어 맞아",
                available_companies=self.companies,
                pending_confirmation="LG전자",
                pending_candidates=["삼성전자", "LG전자"],
                pending_question="2024년 3분기 연결 매출액 알려줘",
                last_clarify_message="'삼성전자' 공시를 말씀하신 건가요?",
                corpus_rev=1,
            )
            self.assertFalse(meta_c1["cache_hit"])
            self.assertEqual(len(captured_payloads), 2)

            _, meta_c2 = client.evaluate(
                question="어 맞아",
                available_companies=self.companies,
                pending_confirmation="LG전자",
                pending_candidates=["LG전자", "삼성전자"],
                pending_question="2024년 3분기 연결 매출액 알려줘",
                last_clarify_message="'삼성전자' 공시를 말씀하신 건가요?",
                corpus_rev=1,
            )
            self.assertFalse(meta_c2["cache_hit"])
            self.assertEqual(len(captured_payloads), 3)

            _, meta_c3 = client.evaluate(
                question="어 맞아",
                available_companies=self.companies,
                pending_confirmation="LG전자",
                pending_candidates=["LG전자", "삼성전자"],
                pending_question="2024년 영업이익 알려줘",
                last_clarify_message="'삼성전자' 공시를 말씀하신 건가요?",
                corpus_rev=1,
            )
            self.assertFalse(meta_c3["cache_hit"])
            self.assertEqual(len(captured_payloads), 4)

            _, meta_c4 = client.evaluate(
                question="어 맞아",
                available_companies=self.companies,
                pending_confirmation="LG전자",
                pending_candidates=["LG전자", "삼성전자"],
                pending_question="2024년 영업이익 알려줘",
                last_clarify_message="'LG전자' 영업이익을 조회할까요?",
                corpus_rev=1,
            )
            self.assertFalse(meta_c4["cache_hit"])
            self.assertEqual(len(captured_payloads), 5)

    def test_resume_pending_guardrails_and_chained_clarify_preservation(self) -> None:
        """resume_pending 안전장치(긴 숫자 보존·정정·화이트리스트·확신도·빈 질의 강등)와 연쇄 clarify 보존을 검증한다."""
        long_pq = "제56기 2024년 3분기 연결 기준 반도체 부문 매출액과 영업이익률 상세 내역 알려줘"

        # 1) 짧은 확인("어 맞아") + 긴 숫자 pending_question -> 오폴백 없이 원문 보존
        raw_long = GatekeeperDecision(
            decision="resume_pending",
            confidence="high",
            company="삼성전자",
            normalized_query=f"삼성전자 {long_pq}",
            reason="확인 재개",
        )
        guarded_long = enforce_gatekeeper_guardrails(
            raw_long,
            question="어 맞아",
            available_companies=self.companies,
            pending_question=long_pq,
            pending_candidates=["삼성전자", "SK하이닉스"],
        )
        self.assertEqual(guarded_long.decision, "resume_pending")
        self.assertEqual(guarded_long.company, "삼성전자")
        self.assertEqual(guarded_long.normalized_query, f"삼성전자 {long_pq}")

        # 2) LLM이 보류 질문의 숫자·기수를 누락한 경우 {company} {pending_question}으로 안전 폴백
        raw_dropped_nums = GatekeeperDecision(
            decision="resume_pending",
            confidence="high",
            company="삼성전자",
            normalized_query="삼성전자 연결 기준 매출액 알려줘",
            reason="확인 재개",
        )
        guarded_dropped = enforce_gatekeeper_guardrails(
            raw_dropped_nums,
            question="1번으로 해줘",
            available_companies=self.companies,
            pending_question=long_pq,
            pending_candidates=["삼성전자", "SK하이닉스"],
        )
        self.assertEqual(guarded_dropped.decision, "resume_pending")
        self.assertEqual(guarded_dropped.normalized_query, f"삼성전자 {long_pq}")

        # 3) 순번 선택("1번으로 해줘")의 "1"을 기간 정정으로 오인하지 않고 보류 질문을 그대로 통과
        guarded_ordinal = enforce_gatekeeper_guardrails(
            raw_long,
            question="1번으로 해줘",
            available_companies=self.companies,
            pending_question=long_pq,
            pending_candidates=["삼성전자", "SK하이닉스"],
        )
        self.assertEqual(guarded_ordinal.decision, "resume_pending")
        self.assertEqual(guarded_ordinal.normalized_query, f"삼성전자 {long_pq}")

        # 4) 현재 턴에서 기간·수치를 명시 정정한 경우 현재 턴 숫자 토큰 우선 검증
        raw_period_fix = GatekeeperDecision(
            decision="resume_pending",
            confidence="high",
            company="삼성전자",
            normalized_query="삼성전자 2023년 매출 알려줘",
            reason="기간 정정 재개",
        )
        guarded_period = enforce_gatekeeper_guardrails(
            raw_period_fix,
            question="아니 2023년으로 바꿔줘",
            available_companies=self.companies,
            pending_question="2024년 3분기 매출 알려줘",
            pending_candidates=["삼성전자"],
        )
        self.assertEqual(guarded_period.decision, "resume_pending")
        self.assertEqual(guarded_period.normalized_query, "삼성전자 2023년 매출 알려줘")

        # 5) 현재 턴에서 지표를 정정한 경우 보류 기간을 유지하며 정정된 지표 보존
        raw_metric_fix = GatekeeperDecision(
            decision="resume_pending",
            confidence="high",
            company="LG전자",
            normalized_query="LG전자 2024년 영업이익 알려줘",
            reason="회사 및 지표 정정 재개",
        )
        guarded_metric = enforce_gatekeeper_guardrails(
            raw_metric_fix,
            question="아니 LG전자 영업이익으로 알려줘",
            available_companies=self.companies,
            pending_question="2024년 매출 알려줘",
            pending_candidates=["삼성전자", "LG전자"],
        )
        self.assertEqual(guarded_metric.decision, "resume_pending")
        self.assertEqual(guarded_metric.company, "LG전자")
        self.assertEqual(guarded_metric.normalized_query, "LG전자 2024년 영업이익 알려줘")

        # 6) 화이트리스트 외 회사 -> clarify 강등 + 기존 pending_question·유효 후보 보존
        raw_unlisted = GatekeeperDecision(
            decision="resume_pending",
            confidence="high",
            company="네이버",
            candidates=["네이버"],
            normalized_query="네이버 2024년 매출 알려줘",
            reason="잘못된 회사",
        )
        guarded_unlisted = enforce_gatekeeper_guardrails(
            raw_unlisted,
            question="어 맞아",
            available_companies=self.companies,
            pending_question="2024년 매출 알려줘",
            pending_candidates=["삼성전자", "LG전자"],
        )
        self.assertEqual(guarded_unlisted.decision, "clarify")
        self.assertIsNone(guarded_unlisted.company)
        self.assertEqual(guarded_unlisted.pending_question, "2024년 매출 알려줘")
        self.assertEqual(guarded_unlisted.candidates, ["삼성전자", "LG전자"])

        # 7) confidence != high -> clarify 강등 + 기존 pending_question·후보 보존
        raw_med = GatekeeperDecision(
            decision="resume_pending",
            confidence="medium",
            company="삼성전자",
            normalized_query="삼성전자 2024년 매출 알려줘",
            reason="약한 확신",
        )
        guarded_med = enforce_gatekeeper_guardrails(
            raw_med,
            question="음 그런가",
            available_companies=self.companies,
            pending_question="2024년 매출 알려줘",
            pending_candidates=["삼성전자", "SK하이닉스"],
        )
        self.assertEqual(guarded_med.decision, "clarify")
        self.assertIsNone(guarded_med.company)
        self.assertEqual(guarded_med.pending_question, "2024년 매출 알려줘")
        self.assertEqual(guarded_med.candidates, ["삼성전자", "SK하이닉스"])

        # 8) 보류 질문과 현재 턴 모두 구체 질의 내용이 없으면 clarify 강등
        raw_empty_query = GatekeeperDecision(
            decision="resume_pending",
            confidence="high",
            company="삼성전자",
            normalized_query="삼성전자 어 맞아",
            reason="보류 질문 부재",
        )
        guarded_empty = enforce_gatekeeper_guardrails(
            raw_empty_query,
            question="어 맞아",
            available_companies=self.companies,
            pending_question=None,
            pending_candidates=["삼성전자"],
        )
        self.assertEqual(guarded_empty.decision, "clarify")
        self.assertIsNone(guarded_empty.company)

        # 9) 연쇄 clarify 시 LLM이 pending_question을 비워 반환해도 기존 pending_question 보존
        raw_chain_clarify = GatekeeperDecision(
            decision="clarify",
            confidence="high",
            company=None,
            candidates=["SK하이닉스", "LG전자"],
            pending_question=None,
            user_message="어느 기업의 공시를 조회할까요?",
            reason="부정 응답 재확인",
        )
        guarded_chain = enforce_gatekeeper_guardrails(
            raw_chain_clarify,
            question="삼성전자 아니야",
            available_companies=self.companies,
            pending_question="2024년 3분기 매출 알려줘",
            pending_candidates=["삼성전자", "SK하이닉스", "LG전자"],
        )
        self.assertEqual(guarded_chain.decision, "clarify")
        self.assertEqual(guarded_chain.pending_question, "2024년 3분기 매출 알려줘")
        self.assertEqual(guarded_chain.candidates, ["SK하이닉스", "LG전자"])

    def test_loopback_base_url_uses_trust_env_false(self) -> None:
        """루프백 base_url 사용 시 httpx.Client(trust_env=False)가 적용되어야 한다."""
        captured_kwargs: dict[str, Any] = {}

        class _FakeOpenAI:
            def __init__(self, **kwargs: Any) -> None:
                captured_kwargs.update(kwargs)

        client = QueryGatekeeperClient(
            api_key="sk-test-key",
            base_url="http://127.0.0.1:18080/v1",
        )
        with patch("openai.OpenAI", _FakeOpenAI):
            client._get_client()

        http_client = captured_kwargs.get("http_client")
        self.assertIsNotNone(http_client)
        self.assertFalse(getattr(http_client, "_trust_env", True))

    def test_inherit_active_contextual_rewrite_same_company_switch_and_no_contamination(
        self,
    ) -> None:
        """inherit_active가 동일 회사 후속 복원, 타사 전환 상속, 새 지표 비오염을 구분 처리함을 검증한다."""
        captured_payloads: list[dict[str, Any]] = []
        responses: dict[str, dict[str, Any]] = {
            "전년도는?": {
                "decision": "inherit_active",
                "confidence": "high",
                "company": "삼성전자",
                "candidates": [],
                "matched_span": None,
                "unsupported_company_name": None,
                "normalized_query": "삼성전자 전년도(2023년) 매출은?",
                "pending_question": None,
                "user_message": None,
                "reason": "직전 매출 주제와 기준 연도(2024년)를 반영해 전년도(2023년) 매출로 복원",
            },
            "그럼 SK하이닉스는?": {
                "decision": "inherit_active",
                "confidence": "high",
                "company": "SK하이닉스",
                "candidates": [],
                "matched_span": "SK하이닉스",
                "unsupported_company_name": None,
                "normalized_query": "SK하이닉스 매출은?",
                "pending_question": None,
                "user_message": None,
                "reason": "타사 전환 발화에 직전 매출 주제를 결합",
            },
            "영업이익은?": {
                "decision": "inherit_active",
                "confidence": "high",
                "company": "삼성전자",
                "candidates": [],
                "matched_span": None,
                "unsupported_company_name": None,
                "normalized_query": "삼성전자 영업이익은?",
                "pending_question": None,
                "user_message": None,
                "reason": "새 지표 명시 후속이므로 회사명만 상속",
            },
        }

        def _capturing_transport(
            *,
            model: str,
            reasoning_effort: str,
            instructions: str,
            input_text: str,
            schema_name: str,
            schema: dict[str, Any],
        ) -> tuple[str, dict[str, int]]:
            payload = json.loads(input_text)
            captured_payloads.append(payload)
            return (
                json.dumps(responses[payload["question"]], ensure_ascii=False),
                {"input_tokens": 140, "output_tokens": 50, "reasoning_tokens": 0},
            )

        client = QueryGatekeeperClient(transport=_capturing_transport)
        turn_summaries = [
            {
                "turn": 1,
                "question": "삼성전자 매출은?",
                "standalone_query": "삼성전자 매출은?",
                "company": "삼성전자",
                "action": "search",
                "doc_ids": ["doc_1"],
                "answer_preview": "삼성전자 2024년 매출은 300조 8,709억원입니다.",
            }
        ]

        # 1) 동일 회사 지표 생략 후속: 주제(매출) + 확인된 기준 연도(2023년) 복원
        d_prev, _ = client.evaluate(
            question="전년도는?",
            available_companies=self.companies,
            active_company="삼성전자",
            recent_turn_summaries=turn_summaries,
        )
        self.assertEqual(d_prev.decision, "inherit_active")
        self.assertEqual(d_prev.company, "삼성전자")
        self.assertEqual(d_prev.normalized_query, "삼성전자 전년도(2023년) 매출은?")
        self.assertEqual(
            captured_payloads[0]["recent_turn_summaries"][0]["answer_preview"],
            "삼성전자 2024년 매출은 300조 8,709억원입니다.",
        )

        # 2) 타사 전환 지표 생략 후속: 새 회사(SK하이닉스) + 직전 주제(매출) 결합
        d_switch, _ = client.evaluate(
            question="그럼 SK하이닉스는?",
            available_companies=self.companies,
            active_company="삼성전자",
            recent_turn_summaries=turn_summaries,
        )
        self.assertEqual(d_switch.decision, "inherit_active")
        self.assertEqual(d_switch.company, "SK하이닉스")
        self.assertEqual(d_switch.normalized_query, "SK하이닉스 매출은?")

        # 3) 새 지표 명시 후속: 회사명만 상속하고 직전 지표("매출") 비혼합
        d_new_metric, _ = client.evaluate(
            question="영업이익은?",
            available_companies=self.companies,
            active_company="삼성전자",
            recent_turn_summaries=turn_summaries,
        )
        self.assertEqual(d_new_metric.decision, "inherit_active")
        self.assertEqual(d_new_metric.company, "삼성전자")
        self.assertEqual(d_new_metric.normalized_query, "삼성전자 영업이익은?")
        self.assertNotIn("매출", d_new_metric.normalized_query or "")

    def test_inherit_active_guardrails_switch_expansion_numbers_and_hallucination(self) -> None:
        """inherit_active 가드레일의 타사 전환·문맥 확장·숫자 보존·장문/오염 차단 안전장치를 검증한다."""
        prior_summaries = [
            {
                "turn": 1,
                "question": "삼성전자 2024년 3분기 연결 기준 DS부문 매출액과 영업이익은?",
                "standalone_query": "삼성전자 2024년 3분기 연결 기준 DS부문 매출액과 영업이익은?",
                "company": "삼성전자",
                "action": "search",
                "doc_ids": ["doc_1"],
            }
        ]

        # 1) 종목코드 기반 타사 전환("000660은?")은 6자리 코드를 기간 숫자로 오인하지 않고 통과
        guarded_code_switch = enforce_gatekeeper_guardrails(
            GatekeeperDecision(
                decision="inherit_active",
                confidence="high",
                company="SK하이닉스",
                normalized_query="SK하이닉스 매출은?",
                reason="종목코드 타사 전환 상속",
            ),
            question="000660은?",
            available_companies=self.companies,
            active_company="삼성전자",
            recent_turn_summaries=prior_summaries,
        )
        self.assertEqual(guarded_code_switch.decision, "inherit_active")
        self.assertEqual(guarded_code_switch.company, "SK하이닉스")
        self.assertEqual(guarded_code_switch.normalized_query, "SK하이닉스 매출은?")

        # 2) 긴 자연어 전환 발화("그러면 이번에는 SK하이닉스 쪽은 어때요?")도 핵심 재작성 길이로 통과
        guarded_long_switch = enforce_gatekeeper_guardrails(
            GatekeeperDecision(
                decision="inherit_active",
                confidence="high",
                company="SK하이닉스",
                normalized_query="SK하이닉스 매출은?",
                reason="자연어 타사 전환 상속",
            ),
            question="그러면 이번에는 SK하이닉스 쪽은 어때요?",
            available_companies=self.companies,
            active_company="삼성전자",
            recent_turn_summaries=prior_summaries,
        )
        self.assertEqual(guarded_long_switch.normalized_query, "SK하이닉스 매출은?")

        # 3) 직전 긴 주제를 복원한 문맥 확장 길이 허용
        expanded_q = "삼성전자 전년도(2023년) 3분기 연결 기준 DS부문 매출액과 영업이익은?"
        guarded_expanded = enforce_gatekeeper_guardrails(
            GatekeeperDecision(
                decision="inherit_active",
                confidence="high",
                company="삼성전자",
                normalized_query=expanded_q,
                reason="문맥 주제 복원",
            ),
            question="전년도는?",
            available_companies=self.companies,
            active_company="삼성전자",
            recent_turn_summaries=prior_summaries,
        )
        self.assertEqual(guarded_expanded.normalized_query, expanded_q)

        # 4) 원문 숫자·기간 토큰 유실 시 결정론적 폴백
        guarded_num_loss = enforce_gatekeeper_guardrails(
            GatekeeperDecision(
                decision="inherit_active",
                confidence="high",
                company="삼성전자",
                normalized_query="삼성전자 매출은?",
                reason="숫자 누락 오류",
            ),
            question="2023년 3분기는?",
            available_companies=self.companies,
            active_company="삼성전자",
            recent_turn_summaries=prior_summaries,
        )
        self.assertEqual(guarded_num_loss.normalized_query, "삼성전자 2023년 3분기는?")

        # 5) 과도한 장문/개행 환각 차단 -> 폴백
        guarded_long_hallucination = enforce_gatekeeper_guardrails(
            GatekeeperDecision(
                decision="inherit_active",
                confidence="high",
                company="삼성전자",
                normalized_query="삼성전자 전년도는? " + ("설명문장 " * 50),
                reason="장문 환각",
            ),
            question="전년도는?",
            available_companies=self.companies,
            active_company="삼성전자",
            recent_turn_summaries=prior_summaries,
        )
        self.assertEqual(guarded_long_hallucination.normalized_query, "삼성전자 전년도는?")

        guarded_multiline = enforce_gatekeeper_guardrails(
            GatekeeperDecision(
                decision="inherit_active",
                confidence="high",
                company="삼성전자",
                normalized_query="삼성전자 전년도 매출은?\n참고: 2023년 실적입니다.",
                reason="개행 환각",
            ),
            question="전년도는?",
            available_companies=self.companies,
            active_company="삼성전자",
            recent_turn_summaries=prior_summaries,
        )
        self.assertEqual(guarded_multiline.normalized_query, "삼성전자 전년도는?")

        # 6) 타사 전환 시 카탈로그 미보유 기업 -> clarify 강등
        guarded_unlisted_switch = enforce_gatekeeper_guardrails(
            GatekeeperDecision(
                decision="inherit_active",
                confidence="high",
                company="네이버",
                normalized_query="네이버 매출은?",
                reason="미보유 기업 전환 오판",
            ),
            question="그럼 네이버는?",
            available_companies=self.companies,
            active_company="삼성전자",
            recent_turn_summaries=prior_summaries,
        )
        self.assertEqual(guarded_unlisted_switch.decision, "clarify")
        self.assertIsNone(guarded_unlisted_switch.company)

        # 7) 타사 전환 시 직전 회사명이 환각으로 잔존하면 폴백, 회사명 단독 반환도 폴백
        guarded_prev_comp_leak = enforce_gatekeeper_guardrails(
            GatekeeperDecision(
                decision="inherit_active",
                confidence="high",
                company="SK하이닉스",
                normalized_query="SK하이닉스 삼성전자 매출은?",
                reason="직전 회사 잔존 오류",
            ),
            question="그럼 SK하이닉스는?",
            available_companies=self.companies,
            active_company="삼성전자",
            recent_turn_summaries=prior_summaries,
        )
        self.assertEqual(guarded_prev_comp_leak.normalized_query, "그럼 SK하이닉스는?")

        guarded_empty_metric = enforce_gatekeeper_guardrails(
            GatekeeperDecision(
                decision="inherit_active",
                confidence="high",
                company="SK하이닉스",
                normalized_query="SK하이닉스",
                reason="지표 누락",
            ),
            question="그럼 SK하이닉스는?",
            available_companies=self.companies,
            active_company="삼성전자",
            recent_turn_summaries=prior_summaries,
        )
        self.assertEqual(guarded_empty_metric.normalized_query, "그럼 SK하이닉스는?")

        # 8) active_company=None이어도 직전 검색 이력(search_all 등)이 있으면 타사 전환 허용, general뿐이면 강등
        guarded_after_search_all = enforce_gatekeeper_guardrails(
            GatekeeperDecision(
                decision="inherit_active",
                confidence="high",
                company="SK하이닉스",
                normalized_query="SK하이닉스 HBM3E 양산 현황은?",
                reason="직전 전체검색 주제 상속",
            ),
            question="그럼 SK하이닉스는?",
            available_companies=self.companies,
            active_company=None,
            recent_turn_summaries=[
                {"turn": 1, "question": "HBM3E 양산 현황은?", "action": "search", "company": None}
            ],
        )
        self.assertEqual(guarded_after_search_all.decision, "inherit_active")
        self.assertEqual(guarded_after_search_all.company, "SK하이닉스")

        guarded_after_general_only = enforce_gatekeeper_guardrails(
            GatekeeperDecision(
                decision="inherit_active",
                confidence="high",
                company="SK하이닉스",
                normalized_query="SK하이닉스 매출은?",
                reason="일상 발화 후 잘못된 상속",
            ),
            question="SK하이닉스는?",
            available_companies=self.companies,
            active_company=None,
            recent_turn_summaries=[
                {"turn": 1, "question": "안녕하세요", "action": "general", "company": None}
            ],
        )
        self.assertEqual(guarded_after_general_only.decision, "clarify")
        self.assertIsNone(guarded_after_general_only.company)

    def test_short_company_switch_clears_stale_doc_type_and_skips_empty_awaiting_metric(
        self,
    ) -> None:
        """타사 전환 위임 시 직전 회사의 doc_type 필터를 상속하지 않고, 빈 awaiting_metric 직후 단독 입력은 0ms clarify_metric을 유지한다."""
        from src.service.chat.retrieval import _apply_gatekeeper_decision

        catalog = self._catalog_with_doc_types()
        prior_samsung_gov = {
            "plan": {
                "action": "search",
                "company": "삼성전자",
                "doc_type": "기업지배구조보고서공시",
            },
            "last_query": "삼성전자 기업지배구조보고서공시에서 배당 정책 알려줘",
            "last_contexts": [{"document_id": "doc-sec-gov"}],
        }

        # 정식명·종목코드·약칭 타사 전환 모두 직전 회사의 doc_type을 상속하지 않아야 한다.
        for switch_q in ("그럼 SK하이닉스는?", "000660은?", "현대차는?"):
            plan = route_query(
                switch_q,
                prior_samsung_gov,
                catalog,
                {},
                mode="service",
                defer_unresolved=True,
            )
            self.assertEqual(plan["action"], "needs_gatekeeper", f"switch_q={switch_q}")
            self.assertIsNone(plan.get("doc_type"), f"stale doc_type leaked for {switch_q}")

        # 동일 회사 후속 발화("그럼 삼성전자는?")는 기존 doc_type을 유지한다.
        same_plan = route_query(
            "그럼 삼성전자는?",
            prior_samsung_gov,
            catalog,
            {},
            mode="service",
            defer_unresolved=True,
        )
        self.assertEqual(same_plan["action"], "needs_gatekeeper")
        self.assertEqual(same_plan.get("doc_type"), "기업지배구조보고서공시")

        # _apply_gatekeeper_decision 방어선: l1_plan에 stale doc_type이 남아 있더라도 타사 전환이면 해제한다.
        applied_plan, _, _, _, _ = _apply_gatekeeper_decision(
            question="그럼 SK하이닉스는?",
            decision=GatekeeperDecision(
                decision="inherit_active",
                confidence="high",
                company="SK하이닉스",
                normalized_query="SK하이닉스 배당 정책은?",
                reason="타사 전환 주제 상속",
            ),
            l1_plan={"action": "needs_gatekeeper", "doc_type": "기업지배구조보고서공시"},
            catalog=catalog,
            active_company="삼성전자",
        )
        self.assertIsNone(applied_plan.get("doc_type"))

        # 빈 awaiting_metric 상태 직후 타사 단독 입력은 불필요한 Gatekeeper 호출 없이 0ms clarify_metric 반환
        awaiting_only = {
            "plan": {"action": "clarify_metric", "company": "삼성전자"},
            "awaiting_metric": True,
            "last_query": "삼성전자",
        }
        plan_after_awaiting = route_query(
            "SK하이닉스",
            awaiting_only,
            catalog,
            {},
            mode="service",
            defer_unresolved=True,
        )
        self.assertEqual(plan_after_awaiting["action"], "clarify_metric")
        self.assertEqual(plan_after_awaiting.get("company"), "SK하이닉스")

    @staticmethod
    def _catalog_with_doc_types() -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(
            companies=["삼성전자", "SK하이닉스", "현대자동차"],
            doc_types=["사업보고서", "기업지배구조보고서공시"],
            codes={"005930": ("삼성전자",), "000660": ("SK하이닉스",), "005380": ("현대자동차",)},
            count_scope=lambda comp, dt: (
                1
                if (comp == "삼성전자" and dt == "기업지배구조보고서공시") or dt == "사업보고서"
                else 0
            ),
        )


class GatekeeperConfigContractTest(unittest.TestCase):
    """configs/service/base.yaml 및 RAGFileConfig의 gatekeeper 설정 계약 검증."""

    def test_base_yaml_and_service_settings_gatekeeper_defaults(self) -> None:
        """base.yaml 및 ServiceSettings에 gatekeeper_enabled=True, gatekeeper_effort='none'이 바인딩된다."""
        base_cfg = ServiceFileConfig.load_base()
        self.assertTrue(base_cfg.rag.gatekeeper_enabled)
        self.assertEqual(base_cfg.rag.gatekeeper_effort, "none")

        test_settings = ServiceSettings.load("test", env={})
        self.assertTrue(test_settings.rag_gatekeeper_enabled)
        self.assertEqual(test_settings.rag_gatekeeper_effort, "none")

    def test_gatekeeper_config_overlay_and_invalid_effort_rejected(self) -> None:
        """YAML 오버레이 병합과 잘못된 gatekeeper_effort 거부를 검증한다."""
        with TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "service"
            shutil.copytree(CONFIGS_SERVICE_DIR, cfg_dir)
            (cfg_dir / "test.yaml").write_text(
                "llm:\n  provider: mock\n  model: mock-grounded-v1\n"
                "rag:\n  default_profile: bm25_top3\n  dense_backend: none\n"
                "  gatekeeper_enabled: false\n  gatekeeper_effort: low\n"
                "observability:\n  langfuse_enabled: false\n"
                "security:\n  require_debug_pin: false\n",
                encoding="utf-8",
            )
            settings = ServiceSettings.load("test", config_dir=cfg_dir, env={})
            self.assertFalse(settings.rag_gatekeeper_enabled)
            self.assertEqual(settings.rag_gatekeeper_effort, "low")

            for invalid_effort in ("invalid_level", "tiered"):
                (cfg_dir / "test.yaml").write_text(
                    "llm:\n  provider: mock\n  model: mock-grounded-v1\n"
                    "rag:\n  default_profile: bm25_top3\n  dense_backend: none\n"
                    f"  gatekeeper_effort: {invalid_effort}\n"
                    "observability:\n  langfuse_enabled: false\n"
                    "security:\n  require_debug_pin: false\n",
                    encoding="utf-8",
                )
                with self.assertRaises(ConfigValidationError) as ctx:
                    ServiceSettings.load("test", config_dir=cfg_dir, env={})
                self.assertIn("gatekeeper_effort", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
