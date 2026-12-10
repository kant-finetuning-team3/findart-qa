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

        # 공백 변형 회사명 확인 재개
        resumed_space = route_query(
            "SK 하이닉스요",
            {"pending_question": "영업이익 알려줘"},
            self.catalog,
            self.cfg,
            mode="service",
            defer_unresolved=True,
        )
        self.assertEqual(resumed_space["action"], "search")
        self.assertEqual(resumed_space["company"], "SK하이닉스")
        self.assertEqual(resumed_space.get("normalized_query"), "SK하이닉스 영업이익 알려줘")

        # 단일 제안(pending_confirmation) + pending_question 상태에서 "응"/"맞아요" 확인 재개
        resumed_yes = route_query(
            "맞아요",
            {"pending_confirmation": "삼성전자", "pending_question": "매출 알려줘"},
            self.catalog,
            self.cfg,
            mode="service",
            defer_unresolved=True,
        )
        self.assertEqual(resumed_yes["action"], "search")
        self.assertEqual(resumed_yes["company"], "삼성전자")
        self.assertEqual(resumed_yes.get("normalized_query"), "삼성전자 매출 알려줘")

        # 기존 호환: pending_confirmation만 있고 pending_question이 없으면 confirm 유지
        legacy_confirm = route_query(
            "네",
            {"pending_confirmation": "HMM"},
            self.catalog,
            self.cfg,
            mode="service",
            defer_unresolved=True,
        )
        self.assertEqual(legacy_confirm["action"], "confirm")
        self.assertEqual(legacy_confirm["company"], "HMM")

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
