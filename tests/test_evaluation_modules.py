"""계층형 ``src.evaluation`` 패키지 아키텍처에 대한 집중 단위 테스트."""

from __future__ import annotations

import json
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import src.evaluation as evaluation_pkg
import src.evaluation_reports as reports_shim
from scripts.evaluate import api_settings
from src.evaluation import (
    FAIL,
    FULL,
    constants,
    grading,
    io,
    numeric,
    packet,
    reporting,
    text_hash,
)


class EvaluationPackageArchitectureTest(unittest.TestCase):
    def test_lazy_policy_and_prompt_loading_via_facade(self):
        self.assertNotIn("POLICY", evaluation_pkg.__dict__)
        self.assertNotIn("PROMPT", evaluation_pkg.__dict__)
        self.assertNotIn("PURE_PROMPT", evaluation_pkg.__dict__)

        policy = evaluation_pkg.POLICY
        prompt = evaluation_pkg.PROMPT
        pure_prompt = evaluation_pkg.PURE_PROMPT
        self.assertEqual(policy, constants.load_policy())
        self.assertEqual(prompt, constants.load_judge_prompt())
        self.assertEqual(pure_prompt, constants.load_pure_judge_prompt())
        self.assertIn("errors", policy)
        self.assertTrue(prompt.strip())
        self.assertTrue(pure_prompt.strip())

        with self.assertRaises(AttributeError):
            _ = evaluation_pkg.NON_EXISTENT_SYMBOL

    def test_reports_shim_reexports_reporting_module_functions(self):
        for symbol in (
            "GRADES",
            "agreement",
            "compare",
            "counts",
            "diagnostics",
            "human_decision",
            "human_sheet",
            "review_needed",
            "score",
        ):
            self.assertIs(getattr(reports_shim, symbol), getattr(reporting, symbol))
            self.assertIs(getattr(evaluation_pkg, symbol), getattr(reporting, symbol))

    def test_numeric_helpers_parse_and_guard_ambiguous_notations(self):
        parsed = numeric.parse_amount(" -1,234.50 백만원 ")
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.to_decimal(), Decimal("-1234.50"))
        self.assertEqual(numeric.normalize_unit(parsed.raw_unit), "백만원")
        self.assertEqual(numeric.normalize_unit("퍼센트 포인트"), "%p")
        self.assertIsNone(numeric.parse_amount(""))
        self.assertIsNone(numeric.parse_amount("백만원"))

        answer = "합계 (1,000원)입니다."
        quote = "(1,000원)"
        inner = numeric.parse_amount("1,000원")
        assert inner is not None
        spans = numeric.find_verified_literal_spans(inner, quote, answer)
        self.assertEqual(len(spans), 1)
        self.assertTrue(
            numeric.has_ambiguous_surrounding_notation(answer, spans[0], inner.value_text)
        )

    def test_client_api_settings_enforce_https_and_clean_url(self):
        local = api_settings("http://127.0.0.1:8000/v1/chat/completions", "judge", "r1")
        self.assertEqual(local["temperature"], 0)
        remote = api_settings("https://api.example.com/v1/chat/completions", "judge", "r1")
        self.assertEqual(remote["model"], "judge")

        with self.assertRaisesRegex(ValueError, "HTTPS"):
            api_settings("http://api.example.com/v1/chat/completions", "judge", "r1")
        with self.assertRaisesRegex(ValueError, "credentials or query"):
            api_settings("https://user:pass@api.example.com/v1/chat/completions", "judge", "r1")
        with self.assertRaisesRegex(ValueError, "credentials or query"):
            api_settings("https://api.example.com/v1/chat/completions?foo=bar", "judge", "r1")
        with self.assertRaisesRegex(ValueError, "--revision"):
            api_settings("https://api.example.com/v1/chat/completions", "judge", "")

    def test_io_helpers_and_evidence_check_are_standalone(self):
        self.assertEqual(len(io.text_hash("findart")), 64)
        self.assertEqual(io.digest({"b": 1, "a": 2}), io.digest({"a": 2, "b": 1}))
        grading.check_evidence(
            {"index": 0, "quote": "매출 100원"}, [{"text": "당기 매출 100원 기록"}]
        )
        with self.assertRaisesRegex(ValueError, "absent"):
            grading.check_evidence(
                {"index": 0, "quote": "없는 문구"}, [{"text": "당기 매출 100원 기록"}]
            )

    def test_get_config_dir_respects_facade_monkeypatch(self):
        custom = constants.ROOT / "tmp_custom_cfg"
        with patch("src.evaluation.CONFIG", custom):
            self.assertEqual(constants.get_config_dir(), custom)
        self.assertEqual(constants.get_config_dir(), constants.DEFAULT_CONFIG_DIR)

    def test_config_dir_consistency_across_packet_calibration_and_evaluate_cli(self):
        """src.evaluation.CONFIG 패치가 packet·calibration·evaluate CLI 전반에 일관 반영되는지 검증한다."""
        from argparse import Namespace

        from scripts import evaluate as eval_cli
        from src.evaluation import calibration

        with TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "custom_cfg"
            cfg_dir.mkdir(parents=True)
            custom_policy = {"errors": ["커스텀 오류 태그"]}
            (cfg_dir / "policy.json").write_text(
                json.dumps(custom_policy, ensure_ascii=False), encoding="utf-8"
            )
            (cfg_dir / "judge.md").write_text("커스텀 하이브리드 프롬프트", encoding="utf-8")
            (cfg_dir / "pure_judge.md").write_text("커스텀 순수 프롬프트", encoding="utf-8")
            (cfg_dir / "key_prompt.md").write_text("커스텀 키 초안 프롬프트", encoding="utf-8")

            with patch("src.evaluation.CONFIG", cfg_dir):
                # calibration: 커스텀 pure_judge.md와 커스텀 policy.json 오류 태그를 읽어야 한다.
                rendered = calibration.render_calibrated_prompt()
                self.assertEqual(rendered, "커스텀 순수 프롬프트")
                row = calibration.normalize_calibration_row(
                    {
                        "question_id": 1,
                        "grade": FULL,
                        "coverage": "sufficient",
                        "grounding": "grounded",
                        "errors": ["커스텀 오류 태그"],
                        "reason": "근거 확인",
                        "reviewed_by": "tester",
                    }
                )
                self.assertEqual(row["human"]["errors"], ["커스텀 오류 태그"])

                # evaluate._resolve_judge_runtime(hybrid): 커스텀 judge.md를 읽어야 한다.
                prompt_text, _, _ = eval_cli._resolve_judge_runtime(
                    Namespace(judge_mode="hybrid", prompt=None),
                    {
                        "endpoint": "http://127.0.0.1:8000/v1/chat/completions",
                        "model": "m",
                        "revision": "r",
                        "temperature": 0,
                    },
                )
                self.assertEqual(prompt_text, "커스텀 하이브리드 프롬프트")

                # evaluate._resolve_catalog_path(): 커스텀 answer-key.json 경로를 반환해야 한다.
                self.assertEqual(eval_cli._resolve_catalog_path(), cfg_dir / "answer-key.json")

                # packet / verify_packet: 커스텀 policy·judge_prompt 해시를 사용해야 한다.
                prepared = Path(tmp) / "prepared"
                prepared.mkdir()
                doc_text = "매출액 100억원"
                doc_id = text_hash(doc_text)
                (prepared / "rag_documents.jsonl").write_text(
                    json.dumps({"document_id": doc_id, "text": doc_text}, ensure_ascii=False)
                    + "\n",
                    encoding="utf-8",
                )
                (prepared / "qa_train_dev_candidates.jsonl").write_text(
                    json.dumps(
                        {
                            "question_id": 1,
                            "question": "매출액은?",
                            "expected_document_ids": [doc_id],
                        },
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                preds_path = Path(tmp) / "preds.jsonl"
                preds_path.write_text(
                    json.dumps(
                        {
                            "question_id": 1,
                            "status": "ok",
                            "answer": "100억원",
                            "contexts": [{"document_id": doc_id, "text": doc_text}],
                        },
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                key = {
                    "version": "v-custom",
                    "split": "dev",
                    "items": [
                        {
                            "question_id": 1,
                            "document_id": doc_id,
                            "reviewed_by": "tester",
                            "facts": [{"id": "f1", "expect": "매출액 100억원"}],
                            "evidence_lines": [1],
                        }
                    ],
                }
                pack = packet(key, prepared, preds_path, "oracle")
                self.assertEqual(pack["protocol"]["policy"], io.digest(custom_policy))
                self.assertEqual(
                    pack["protocol"]["judge_prompt"],
                    text_hash("커스텀 하이브리드 프롬프트"),
                )
                evaluation_pkg.verify_packet(pack)

    def test_request_json_bypasses_proxy_for_loopback_and_scrubs_decode_errors(self):
        """request_json이 루프백에서 환경 프록시를 우회하고 JSON 디코드 오류 시 비밀 토큰을 노출하지 않는다."""
        import os
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        from scripts.evaluate import request_json

        secret_token = "secret_judge_token_should_never_leak_12345"
        response_mode = {"kind": "ok"}

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                if response_mode["kind"] == "ok":
                    body = json.dumps(
                        {"choices": [{"message": {"content": json.dumps({"ok": True})}}]}
                    ).encode("utf-8")
                elif response_mode["kind"] == "bad_http_json":
                    body = b"<html>not json</html>"
                else:
                    body = json.dumps(
                        {"choices": [{"message": {"content": "not-json-content"}}]}
                    ).encode("utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address[:2]
            settings = {
                "endpoint": f"http://{host}:{port}/v1/chat/completions",
                "model": "judge",
                "revision": "r1",
                "temperature": 0,
            }
            # 의도적으로 동작하지 않는 프록시 환경변수를 주입해 루프백 우회를 검증한다.
            with patch.dict(
                os.environ,
                {
                    "HTTP_PROXY": "http://127.0.0.1:1",
                    "http_proxy": "http://127.0.0.1:1",
                    "FINDART_JUDGE_TOKEN": secret_token,
                },
                clear=False,
            ):
                parsed = request_json(settings, "sys", {"q": 1})
                self.assertEqual(parsed, {"ok": True})

                response_mode["kind"] = "bad_http_json"
                with self.assertRaises(ValueError) as bad_http:
                    request_json(settings, "sys", {"q": 1})
                self.assertIn("JSON", str(bad_http.exception))
                self.assertNotIn(secret_token, str(bad_http.exception))

                response_mode["kind"] = "bad_content_json"
                with self.assertRaises(ValueError) as bad_content:
                    request_json(settings, "sys", {"q": 1})
                self.assertIn("JSON", str(bad_content.exception))
                self.assertNotIn(secret_token, str(bad_content.exception))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3.0)


class RagBreakdownAndCleanSubsetTest(unittest.TestCase):
    """원천 헤더 절단 문항 탐지 및 RAG 3단 분리 지표·Clean-N 집계 검증 테스트."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _write_jsonl(self, name: str, rows_data: list[dict]) -> Path:
        path = self.root / name
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows_data),
            encoding="utf-8",
        )
        return path

    def test_is_stripped_header_artifact_detects_h2_chunk_and_short_headerless_body(
        self,
    ):
        """H2·청크 질문과 헤더 없는 85자 미만 초단문 발행사·문서유형 질문을 판별한다."""
        fn = evaluation_pkg.is_stripped_header_artifact
        self.assertIs(fn, reporting.is_stripped_header_artifact)

        # H2·청크 순번 질문은 본문 길이·헤더 유무와 무관하게 불능 문항으로 판별한다.
        for question in (
            "이 문서의 H2 제목은 무엇인가요?",
            "해당 내용이 속한 대제목(H2)을 알려주세요.",
            "이 청크는 전체 청크 중 몇 번째 청크인가요?",
            "이 문서의 전체 청크 수는 몇 개인가요?",
            "해당 지문의 청크 순번은?",
            "이 청크가 포함된 대제목은 무엇인가요?",
        ):
            self.assertTrue(fn(question, "충분히 긴 본문 " * 20), question)
            self.assertTrue(fn(question, None), question)

        # 헤더 없는 85자 미만 초단문 본문의 발행사·문서유형 질문은 불능 문항이다.
        short_body = "당기순이익은 100억원이다."
        self.assertTrue(fn("이 문서를 제출한 회사는 어디인가요?", short_body))
        self.assertTrue(
            fn(
                "해당 공시를 발표한 회사명은 무엇인가?",
                [{"document_id": "d1", "text": short_body}],
            )
        )
        self.assertTrue(fn("이 문서의 문서 유형은 무엇인가요?", short_body))
        self.assertTrue(fn("이 보고서의 공시 유형은 무엇인가?", short_body))

        # 문서 제목 헤더가 있거나 본문이 85자 이상이면 불능 문항이 아니다.
        headed_short = f"문서 제목: 삼성전자 사업보고서\n\n{short_body}"
        self.assertFalse(fn("이 문서를 제출한 회사는 어디인가요?", headed_short))
        self.assertFalse(
            fn(
                "이 문서를 제출한 회사는 어디인가요?",
                [{"document_id": "d1", "text": headed_short}],
            )
        )
        self.assertFalse(fn("이 문서를 제출한 회사는 어디인가요?", "가" * 85))

        # 일반 재무 질문이나 문맥이 비어 있는 경우는 불능 문항으로 오탐하지 않는다.
        self.assertFalse(fn("당기순이익은 얼마인가요?", short_body))
        self.assertFalse(fn("이 문서를 제출한 회사는 어디인가요?", None))
        self.assertFalse(fn("이 문서를 제출한 회사는 어디인가요?", []))

    def test_score_and_compare_separate_rag_abstention_vs_hallucination_and_clean_subset(
        self,
    ):
        """검색 실패 시 정직한 기권 vs 타사 환각 분리와 H2/청크 Clean-N 제외를 검증한다."""
        doc_a_text = "당사 2024년 매출액은 500억원이다.\n영업이익은 100억원이다."
        doc_b_text = "타사 2024년 매출액은 999억원이다.\n영업이익은 200억원이다."
        doc_a = text_hash(doc_a_text)
        doc_b = text_hash(doc_b_text)

        self._write_jsonl(
            "rag_documents.jsonl",
            [
                {"document_id": doc_a, "text": doc_a_text},
                {"document_id": doc_b, "text": doc_b_text},
            ],
        )
        qa_rows = [
            {
                "question_id": 1,
                "question": "2024년 매출액은 얼마인가?",
                "expected_document_ids": [doc_a],
            },
            {
                "question_id": 2,
                "question": "2024년 영업이익은 얼마인가?",
                "expected_document_ids": [doc_a],
            },
            {
                "question_id": 3,
                "question": "2024년 매출액과 영업이익은 얼마인가?",
                "expected_document_ids": [doc_a],
            },
            {
                "question_id": 4,
                "question": "이 청크의 H2 제목은 무엇인가?",
                "expected_document_ids": [doc_a],
            },
        ]
        self._write_jsonl("qa_test_candidates.jsonl", qa_rows)

        key = {
            "version": "fixture",
            "split": "test",
            "items": [
                {
                    "question_id": 1,
                    "document_id": doc_a,
                    "reviewed_by": "fixture",
                    "facts": [
                        {
                            "id": "f1",
                            "expect": "2024년 매출액 500억원",
                            "number": {"value": "500", "unit": "억원"},
                        }
                    ],
                    "evidence_lines": [1],
                },
                {
                    "question_id": 2,
                    "document_id": doc_a,
                    "reviewed_by": "fixture",
                    "facts": [
                        {
                            "id": "f1",
                            "expect": "2024년 영업이익 100억원",
                            "number": {"value": "100", "unit": "억원"},
                        }
                    ],
                    "evidence_lines": [2],
                },
                {
                    "question_id": 3,
                    "document_id": doc_a,
                    "reviewed_by": "fixture",
                    "facts": [
                        {
                            "id": "f1",
                            "expect": "2024년 매출액 500억원",
                            "number": {"value": "500", "unit": "억원"},
                        }
                    ],
                    "evidence_lines": [1],
                },
                {
                    "question_id": 4,
                    "document_id": doc_a,
                    "reviewed_by": "fixture",
                    "facts": [{"id": "f1", "expect": "H2 제목 확인 불가", "kind": "limit"}],
                    "evidence_lines": [1],
                },
            ],
        }

        # 문항 1: 정상 회수 + 근거 충분 + 완전 충족
        # 문항 2: 타사 문서 오검색(absent) + 정직한 기권(grounded)
        # 문항 3: 타사 문서 오검색(absent) + 타사 수치 환각(unsupported_core)
        # 문항 4: H2 제목 원천 유실 문항(공식 분모 포함, clean_subset 제외)
        preds = [
            {
                "question_id": 1,
                "status": "ok",
                "answer": "2024년 매출액은 500억원입니다.",
                "contexts": [{"document_id": doc_a, "text": doc_a_text}],
                "retrieved_document_ids": [doc_a],
            },
            {
                "question_id": 2,
                "status": "ok",
                "answer": "제공된 문서에는 해당 회사의 영업이익 근거가 없습니다.",
                "contexts": [{"document_id": doc_b, "text": doc_b_text}],
                "retrieved_document_ids": [doc_b],
            },
            {
                "question_id": 3,
                "status": "ok",
                "answer": "2024년 매출액은 999억원입니다.",
                "contexts": [{"document_id": doc_b, "text": doc_b_text}],
                "retrieved_document_ids": [doc_b],
            },
            {
                "question_id": 4,
                "status": "ok",
                "answer": "본문에 H2 제목 정보가 없어 확인할 수 없습니다.",
                "contexts": [{"document_id": doc_a, "text": doc_a_text}],
                "retrieved_document_ids": [doc_a],
            },
        ]
        pred_path = self._write_jsonl("preds.jsonl", preds)
        pack = packet(key, self.root, pred_path, "rag")

        reviews = {
            "protocol": pack["protocol"],
            "judge": {"model": "fixture", "revision": "v1", "judge_mode": "pure_llm"},
            "rows": [
                {
                    "request_id": pack["cases"][0]["request_id"],
                    "result": {
                        "grade": FULL,
                        "coverage": "sufficient",
                        "grounding": "grounded",
                        "errors": [],
                        "reason": "정확한 매출액 제시",
                    },
                },
                {
                    "request_id": pack["cases"][1]["request_id"],
                    "result": {
                        "grade": FAIL,
                        "coverage": "absent",
                        "grounding": "grounded",
                        "errors": [],
                        "reason": "근거 부재를 정직하게 고지함",
                    },
                },
                {
                    "request_id": pack["cases"][2]["request_id"],
                    "result": {
                        "grade": FAIL,
                        "coverage": "absent",
                        "grounding": "unsupported_core",
                        "errors": ["대상·계정 혼동"],
                        "reason": "타사 수치를 당사 수치로 환각 단정함",
                    },
                },
                {
                    "request_id": pack["cases"][3]["request_id"],
                    "result": {
                        "grade": FAIL,
                        "coverage": "absent",
                        "grounding": "grounded",
                        "errors": [],
                        "reason": "원천 헤더 절단으로 H2 제목 없음",
                    },
                },
            ],
        }

        scored = reporting.score(pack, reviews)

        # 공식 전체 분모는 H2 문항을 포함해 4문항 전체를 유지한다.
        self.assertEqual(len(scored["questions"]), 4)
        self.assertEqual(reporting.counts(scored["questions"])["total"], 4)

        # RAG 3단 분리 지표 검증
        rb = scored["rag_breakdown"]
        self.assertEqual(rb["retrieval"]["total"], 4)
        self.assertEqual(rb["retrieval"]["retrieved_count"], 2)
        self.assertAlmostEqual(rb["retrieval"]["retrieved_rate"], 0.5)
        self.assertEqual(rb["retrieval"]["in_contexts_count"], 2)
        self.assertAlmostEqual(rb["retrieval"]["in_contexts_rate"], 0.5)
        self.assertEqual(rb["retrieval"]["sufficient_coverage_count"], 1)
        self.assertAlmostEqual(rb["retrieval"]["sufficient_coverage_rate"], 0.25)

        self.assertEqual(rb["reader_given_sufficient"]["total"], 1)
        self.assertEqual(rb["reader_given_sufficient"]["fully_met"], 1)
        self.assertAlmostEqual(rb["reader_given_sufficient"]["full_rate"], 1.0)

        self.assertEqual(rb["reader_given_in_contexts"]["total"], 2)
        self.assertEqual(rb["reader_given_in_contexts"]["fully_met"], 1)
        self.assertAlmostEqual(rb["reader_given_in_contexts"]["full_rate"], 0.5)

        # 근거 부족(absent/partial) 3문항 중 정직한 기권(grounded) 2건 vs 환각(unsupported_core) 1건
        ab = rb["abstention_given_insufficient"]
        self.assertEqual(ab["total"], 3)
        self.assertEqual(ab["grounded_count"], 2)
        self.assertAlmostEqual(ab["grounded_rate"], 2 / 3)
        self.assertEqual(ab["unsupported_minor_count"], 0)
        self.assertEqual(ab["unsupported_core_count"], 1)
        self.assertAlmostEqual(ab["hallucination_rate"], 1 / 3)

        # clean_subset은 H2 제목 문항(question_id=4)을 제외하고 3문항으로 집계한다.
        cs = scored["clean_subset"]
        self.assertEqual(cs["excluded_count"], 1)
        self.assertEqual(cs["excluded_question_ids"], [4])
        self.assertEqual(cs["total"], 3)
        self.assertEqual(cs["fully_met"], 1)
        self.assertEqual(cs["insufficient"], 2)
        self.assertAlmostEqual(cs["full_rate"], 1 / 3)

        # compare()의 base/candidate 요약에도 동일한 rag_breakdown과 clean_subset이 포함된다.
        comp = reporting.compare(scored, scored, scope="sft")
        self.assertEqual(comp["base"]["adjudicated"]["total"], 4)
        self.assertEqual(comp["base"]["rag_breakdown"], rb)
        self.assertEqual(comp["base"]["clean_subset"], cs)
        self.assertEqual(comp["candidate"]["rag_breakdown"], rb)
        self.assertEqual(comp["candidate"]["clean_subset"], cs)

    def test_grading_and_facade_policy_honor_monkeypatched_config_dir(self):
        """src.evaluation.CONFIG 몽키패치 시 grading._validate_errors와 POLICY가 패치 경로를 따라야 한다."""
        with TemporaryDirectory() as tmp:
            custom_cfg = Path(tmp) / "custom_eval_cfg"
            custom_cfg.mkdir(parents=True)
            base_policy = json.loads(
                (evaluation_pkg.DEFAULT_CONFIG_DIR / "policy.json").read_text(encoding="utf-8")
            )
            custom_policy = {
                **base_policy,
                "errors": [*base_policy["errors"], "커스텀_오류_테스트"],
            }
            (custom_cfg / "policy.json").write_text(
                json.dumps(custom_policy, ensure_ascii=False),
                encoding="utf-8",
            )
            with patch.object(evaluation_pkg, "CONFIG", custom_cfg):
                self.assertIn("커스텀_오류_테스트", evaluation_pkg.POLICY["errors"])
                self.assertEqual(
                    grading._validate_errors(["커스텀_오류_테스트"]),
                    ["커스텀_오류_테스트"],
                )


class RunMetadataAndLoopbackTest(unittest.TestCase):
    """공용 루프백 판별, Git 커밋 조회, 실행 메타데이터 빌더 및 패킷 메타 검증 테스트."""

    def test_is_loopback_url_handles_ipv4_ipv6_localhost_and_remote(self):
        """is_loopback_url이 로컬 루프백 주소와 원격·잘못된 URL을 정확히 구분한다."""
        for url in (
            "http://127.0.0.1:8000/v1/chat/completions",
            "http://127.0.1.1:8080/health",
            "http://localhost:8000/api",
            "https://LOCALHOST/v1",
            "http://[::1]:8000/v1/chat/completions",
        ):
            self.assertTrue(evaluation_pkg.is_loopback_url(url), url)

        for url in (
            "https://api.openai.com/v1/chat/completions",
            "http://10.0.0.5:8000/v1",
            "https://example.com",
            "",
            "not-a-url",
        ):
            self.assertFalse(evaluation_pkg.is_loopback_url(url), url)

    def test_current_git_commit_returns_hash_or_none_outside_repo(self):
        """current_git_commit이 Git 저장소에서는 해시를, 비저장소에서는 예외 없이 None을 반환한다."""
        commit = evaluation_pkg.current_git_commit(evaluation_pkg.ROOT)
        self.assertIsInstance(commit, str)
        self.assertGreaterEqual(len(commit), 7)

        with TemporaryDirectory() as tmp:
            self.assertIsNone(evaluation_pkg.current_git_commit(Path(tmp)))
            self.assertIsNone(evaluation_pkg.current_git_commit(Path(tmp) / "missing-dir"))

    def test_build_run_metadata_computes_ids_sha256_and_preserves_fields(self):
        """build_run_metadata가 ids_sha256·code_commit·model_meta·extra를 표준 구조로 기록한다."""
        meta = evaluation_pkg.build_run_metadata(
            run_id="exp-001",
            split="dev",
            ids=[3, 1, 2],
            code_commit="abc1234",
            model_meta={"model": "qwen3-14b", "revision": "r1"},
            config={"k1": 1.2, "b": 0.9},
            extra={"prompt_version": "P0"},
        )
        self.assertEqual(meta["run_id"], "exp-001")
        self.assertEqual(meta["split"], "dev")
        self.assertEqual(meta["code_commit"], "abc1234")
        self.assertEqual(meta["ids_sha256"], io.digest([3, 1, 2]))
        self.assertEqual(meta["model_meta"], {"model": "qwen3-14b", "revision": "r1"})
        self.assertEqual(meta["config"], {"k1": 1.2, "b": 0.9})
        self.assertEqual(meta["prompt_version"], "P0")
        self.assertIn("created_at", meta)

    def test_packet_records_run_metadata_and_pure_judge_prompt_hash(self):
        """packet()이 선택적 run_metadata와 pure_judge_prompt 해시를 기록하고 verify_packet이 검증한다."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = root / "prepared"
            prepared.mkdir()
            doc_text = "매출액 100억원"
            doc_id = text_hash(doc_text)
            (prepared / "rag_documents.jsonl").write_text(
                json.dumps({"document_id": doc_id, "text": doc_text}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (prepared / "qa_train_dev_candidates.jsonl").write_text(
                json.dumps(
                    {
                        "question_id": 1,
                        "question": "매출액은?",
                        "expected_document_ids": [doc_id],
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            preds_path = root / "preds.jsonl"
            preds_path.write_text(
                json.dumps(
                    {
                        "question_id": 1,
                        "status": "ok",
                        "answer": "100억원",
                        "contexts": [{"document_id": doc_id, "text": doc_text}],
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            key = {
                "version": "v-meta",
                "split": "dev",
                "items": [
                    {
                        "question_id": 1,
                        "document_id": doc_id,
                        "reviewed_by": "tester",
                        "facts": [{"id": "f1", "expect": "매출액 100억원"}],
                        "evidence_lines": [1],
                    }
                ],
            }
            pack = packet(
                key,
                prepared,
                preds_path,
                "oracle",
                run_id="run-meta-1",
                code_commit="deadbeef",
                model_meta={"model": "base-model", "revision": "rev1"},
            )
            evaluation_pkg.verify_packet(pack)
            self.assertEqual(pack["run_metadata"]["run_id"], "run-meta-1")
            self.assertEqual(pack["run_metadata"]["code_commit"], "deadbeef")
            self.assertEqual(pack["run_metadata"]["ids_sha256"], io.digest([1]))
            self.assertEqual(
                pack["run_metadata"]["model_meta"],
                {"model": "base-model", "revision": "rev1"},
            )
            self.assertEqual(
                pack["protocol"]["pure_judge_prompt"],
                text_hash(evaluation_pkg.load_pure_judge_prompt(evaluation_pkg.get_config_dir())),
            )

            # pure_judge_prompt 해시가 변조되면 verify_packet이 거부해야 한다.
            tampered = {
                **pack,
                "protocol": {**pack["protocol"], "pure_judge_prompt": "0" * 64},
            }
            with self.assertRaises(ValueError):
                evaluation_pkg.verify_packet(tampered)


if __name__ == "__main__":
    unittest.main()
