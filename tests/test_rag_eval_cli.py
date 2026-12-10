"""고정 RAG 평가 세트 추출 및 입력 조립 CLI(scripts/prepare_rag_eval.py) 회귀 테스트."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts import prepare_rag_eval
from src.corpus import load_train_dev_corpus
from src.evaluation.catalog import checked_ids
from src.evaluation.constants import ROOT
from src.evaluation.io import load, text_hash
from src.evaluation.packet import packet, verify_packet


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    """딕셔너리 목록을 UTF-8 JSONL 파일로 저장한다."""
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _make_synthetic_prepared(root: Path) -> Path:
    """테스트용 합성 준비 코퍼스(Train/Dev + Test + RAG 문서)를 생성한다."""
    prepared = root / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)

    docs = []
    train_qa = []
    test_qa = []

    # 정상 공시 그룹 6개(각 그룹당 문항 4개: 회사명 포함 2개, 미포함 2개)
    qid = 100
    for idx in range(6):
        company = f"가상전자{idx}"
        source_doc_id = 1000 + idx
        body = (
            f"{company} 2024년 사업보고서 주요 재무현황입니다.\n"
            "(단위: 억원)\n"
            "| 구분 | 매출액 | 영업이익 |\n"
            "| --- | --- | --- |\n"
            f"| 2024년 | {100 + idx * 10} | {20 + idx} |\n"
            "※ 연결 재무제표 기준"
        )
        doc_id = text_hash(body)
        docs.append(
            {
                "document_id": doc_id,
                "text": body,
                "source_references": [
                    {
                        "source_doc_id": source_doc_id,
                        "company": company,
                        "doc_type": "사업보고서",
                    }
                ],
            }
        )
        questions = [
            f"{company}의 2024년 매출액은 얼마인가요?",
            f"{company}의 2024년 영업이익은 얼마인가요?",
            f"2024년 매출액은 얼마인가요? ({idx}번 표 기준)",
            f"2024년 영업이익은 얼마인가요? ({idx}번 표 기준)",
        ]
        for question in questions:
            train_qa.append(
                {
                    "question_id": qid,
                    "question": question,
                    "reference_answers": [],
                    "expected_document_ids": [doc_id],
                    "source_doc_id": source_doc_id,
                    "company": company,
                    "doc_type": "사업보고서",
                }
            )
            qid += 1

    # 헤더 절단 아티팩트 문항 2건(H2 질문 + 초단문 헤더 미포함 회사명 질문)
    short_body = "매출액 50억원"
    short_doc_id = text_hash(short_body)
    docs.append(
        {
            "document_id": short_doc_id,
            "text": short_body,
            "source_references": [
                {
                    "source_doc_id": 2001,
                    "company": "단문회사",
                    "doc_type": "분기보고서",
                }
            ],
        }
    )
    train_qa.append(
        {
            "question_id": 901,
            "question": "이 청크가 포함된 대제목(H2) 제목은 무엇인가요?",
            "reference_answers": [],
            "expected_document_ids": [short_doc_id],
            "source_doc_id": 2001,
            "company": "단문회사",
            "doc_type": "분기보고서",
        }
    )
    train_qa.append(
        {
            "question_id": 902,
            "question": "이 보고서를 제출한 회사명은 무엇인가요?",
            "reference_answers": [],
            "expected_document_ids": [short_doc_id],
            "source_doc_id": 2001,
            "company": "단문회사",
            "doc_type": "분기보고서",
        }
    )

    # Test 풀과 공시 그룹이 연결된 문서(전이적 격리 검증용)
    test_body = (
        "격리기업 2024년 감사보고서 본문으로 Test 풀에 배정된 공시 지문입니다. "
        "매출액은 999억원이며 영업이익은 111억원입니다."
    )
    test_doc_id = text_hash(test_body)
    docs.append(
        {
            "document_id": test_doc_id,
            "text": test_body,
            "source_references": [
                {
                    "source_doc_id": 3001,
                    "company": "격리기업",
                    "doc_type": "감사보고서",
                },
                {
                    "source_doc_id": 3002,
                    "company": "격리기업",
                    "doc_type": "사업보고서",
                },
            ],
        }
    )
    test_qa.append(
        {
            "question_id": 8001,
            "question": "격리기업의 2024년 매출액은?",
            "reference_answers": [],
            "expected_document_ids": [test_doc_id],
            "source_doc_id": 3001,
            "company": "격리기업",
            "doc_type": "감사보고서",
        }
    )
    # Train/Dev 풀에 동일 공시 그룹(3002)으로 연결된 문항 추가
    train_qa.append(
        {
            "question_id": 903,
            "question": "격리기업의 영업이익은?",
            "reference_answers": [],
            "expected_document_ids": [test_doc_id],
            "source_doc_id": 3002,
            "company": "격리기업",
            "doc_type": "사업보고서",
        }
    )

    _write_jsonl(prepared / "rag_documents.jsonl", docs)
    _write_jsonl(prepared / "qa_train_dev_candidates.jsonl", train_qa)
    _write_jsonl(prepared / "qa_test_candidates.jsonl", test_qa)
    return prepared


class RagEvalCliTests(unittest.TestCase):
    """Test·Calibration 고정 및 Dev 자유 분할 원칙과 prepare_rag_eval CLI 동작을 검증한다."""

    def test_no_fixed_rag_dev_set_and_default_ids_contract(self) -> None:
        """공용 고정 Dev 파일이 없으며 build-inputs 기본 ID 해석 규약이 맞는지 확인한다."""
        fixed_dev_path = ROOT / "configs/evaluation/v1/sets/rag-dev-120.json"
        self.assertFalse(
            fixed_dev_path.exists(),
            "공식 고정 Dev 세트(rag-dev-120.json)는 두지 않고 개인 자유 분할 원칙을 따라야 합니다.",
        )

        # --split dev는 --ids 생략 시 전체 12,016건 빌드 사고를 막기 위해 오류를 발생시켜야 한다.
        with self.assertRaisesRegex(ValueError, "--ids"):
            prepare_rag_eval.resolve_build_ids("dev", None)

        # --split test 기본값은 test-200.json(200문항), calibration 기본값은 calibration.json(57문항)
        test_ids, test_stem, test_path = prepare_rag_eval.resolve_build_ids("test", None)
        self.assertEqual(test_stem, "test-200")
        self.assertEqual(test_path, ROOT / "configs/evaluation/v1/sets/test-200.json")
        self.assertEqual(len(test_ids), 200)

        cal_ids, cal_stem, cal_path = prepare_rag_eval.resolve_build_ids("calibration", None)
        self.assertEqual(cal_stem, "calibration")
        self.assertEqual(cal_path, ROOT / "configs/evaluation/v1/sets/calibration.json")
        self.assertEqual(len(cal_ids), 57)

    def test_build_inputs_dev_requires_ids_flag(self) -> None:
        """합성 코퍼스에서 build-inputs --split dev가 --ids 없이 실행되면 실패하는지 검증한다."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = _make_synthetic_prepared(root)
            with self.assertRaisesRegex(ValueError, "--ids"):
                prepare_rag_eval.build_rag_inputs(
                    split="dev",
                    ids_path=None,
                    preset="top1_p0",
                    out_dir=root / "out",
                    prepared=prepared,
                )

    def test_select_dev_ids_cli_synthetic_corpus(self) -> None:
        """합성 코퍼스에서 select-dev-ids가 격리·아티팩트 제외·그룹 상한·층화를 지키는지 검증한다."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = _make_synthetic_prepared(root)

            # 그룹 0(qid=100)과 그룹 1(qid=104)을 각각 리스트·매니페스트 형식으로 제외 지정
            excl_list = root / "excl_list.json"
            excl_list.write_text(json.dumps([100]), encoding="utf-8")
            excl_manifest = root / "excl_manifest.json"
            excl_manifest.write_text(
                json.dumps({"train_ids": [], "dropped": [{"question_id": 104}]}),
                encoding="utf-8",
            )

            out1 = root / "dev1.json"
            out2 = root / "dev2.json"
            argv = [
                "select-dev-ids",
                "--prepared",
                str(prepared),
                "--exclude-ids",
                str(excl_list),
                str(excl_manifest),
                "--count",
                "8",
                "--seed",
                "20261208",
                "--max-per-group",
                "2",
                "--out",
                str(out1),
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(prepare_rag_eval.main(argv), 0)
                argv[-1] = str(out2)
                self.assertEqual(prepare_rag_eval.main(argv), 0)

            ids1 = checked_ids(load(out1))
            ids2 = checked_ids(load(out2))
            self.assertEqual(ids1, ids2)
            self.assertEqual(ids1, sorted(ids1))
            self.assertEqual(len(ids1), 8)

            # 제외된 그룹(100~107), 아티팩트(901, 902), Test 전이 그룹(903)이 모두 빠져야 한다.
            forbidden = set(range(100, 108)) | {901, 902, 903}
            self.assertTrue(set(ids1).isdisjoint(forbidden))

            # 그룹당 최대 2문항 상한 및 회사명 미포함 비율(50%) 층화 확인
            isolated = load_train_dev_corpus(prepared=prepared, include_calibration=False)
            group_counts: dict[int, int] = {}
            omitted = 0
            for qid in ids1:
                grp = isolated.group(qid)
                group_counts[grp] = group_counts.get(grp, 0) + 1
                row = isolated.qa[qid]
                if row["company"] not in row["question"]:
                    omitted += 1
            self.assertTrue(all(cnt <= 2 for cnt in group_counts.values()))
            self.assertEqual(omitted, 4)

    def test_load_excluded_ids_nested_jsonl_and_empty_file_error(self) -> None:
        """중첩 *_ids·JSONL 파일 수집과 ID가 없는 요약 파일에 대한 실패 검증을 확인한다."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested = root / "p0_manifest.json"
            nested.write_text(
                json.dumps(
                    {
                        "purpose": "nested split manifest",
                        "splits": {
                            "pre_train_core_ids": [10, 20],
                            "pre_train_buffer_ids": [30],
                        },
                    }
                ),
                encoding="utf-8",
            )
            jsonl_file = root / "train.jsonl"
            _write_jsonl(jsonl_file, [{"question_id": 40}, {"question_id": 50}])
            summary_only = root / "summary_meta.json"
            summary_only.write_text(
                json.dumps({"total": 267, "error_ratio": 0.67}), encoding="utf-8"
            )

            self.assertEqual(
                prepare_rag_eval.load_excluded_ids([nested, jsonl_file]),
                {10, 20, 30, 40, 50},
            )
            with self.assertRaisesRegex(ValueError, "제외 ID 파일에서 문항 ID를 찾지 못했습니다"):
                prepare_rag_eval.load_excluded_ids([summary_only])

    def test_build_inputs_cli_synthetic_corpus_and_packet_compat(self) -> None:
        """build-inputs가 두 프리셋 JSONL을 생성하고 RAG 패킷 검증까지 통과하는지 확인한다."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = _make_synthetic_prepared(root)
            ids_path = root / "sample-ids.json"
            ids_path.write_text(json.dumps([108, 112]), encoding="utf-8")
            out_dir = root / "out"

            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = prepare_rag_eval.main(
                    [
                        "build-inputs",
                        "--prepared",
                        str(prepared),
                        "--split",
                        "dev",
                        "--ids",
                        str(ids_path),
                        "--preset",
                        "both",
                        "--out-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(exit_code, 0)

            for preset in ("top1_p0", "top3_multidoc"):
                inputs_path = out_dir / f"sample-ids.{preset}.inputs.jsonl"
                manifest_path = out_dir / f"sample-ids.{preset}.manifest.json"
                self.assertTrue(inputs_path.is_file())
                self.assertTrue(manifest_path.is_file())

                manifest = load(manifest_path)
                expected_corpus_sha = (
                    __import__("hashlib")
                    .sha256((prepared / "rag_documents.jsonl").read_bytes())
                    .hexdigest()
                )
                self.assertEqual(manifest["corpus_sha256"], expected_corpus_sha)
                self.assertEqual(manifest["bm25_k1"], 1.2)
                self.assertEqual(manifest["bm25_b"], 0.9)
                self.assertIn("code_commit", manifest)
                self.assertIn("created_at", manifest)
                self.assertIsInstance(manifest["prompt_version"], str)
                self.assertTrue(manifest["prompt_version"])

                records = [
                    json.loads(line)
                    for line in inputs_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual([r["question_id"] for r in records], [108, 112])

                # 조립된 입력을 예측 레코드로 변환해 공용 RAG 패킷 검증 통과 확인
                isolated = load_train_dev_corpus(prepared=prepared, include_calibration=False)
                key_items = []
                preds = []
                for rec in records:
                    self.assertIn("문서 제목:", rec["contexts"][0]["text"])
                    self.assertEqual(len(rec["messages"]), 2)
                    row = isolated.qa[rec["question_id"]]
                    key_items.append(
                        {
                            "question_id": rec["question_id"],
                            "question": row["question"],
                            "document_id": row["expected_document_ids"][0],
                            "facts": [{"id": "f1", "expect": "2024년 매출액"}],
                            "evidence_lines": [5],
                            "notes": "",
                        }
                    )
                    preds.append(
                        {
                            "question_id": rec["question_id"],
                            "status": "ok",
                            "answer": "매출액은 120억원입니다.",
                            "contexts": rec["contexts"],
                            "context_sha256": rec["context_sha256"],
                            "retrieved_document_ids": rec["retrieved_document_ids"],
                        }
                    )

                key_obj = {
                    "version": "test-rag-cli-v1",
                    "split": "dev",
                    "items": key_items,
                }
                preds_path = root / f"{preset}.predictions.jsonl"
                _write_jsonl(preds_path, preds)
                pack = packet(key_obj, prepared, preds_path, mode="rag")
                verify_packet(pack)

    def test_cli_refuses_overwrite_without_force_and_allows_with_force(self) -> None:
        """select-dev-ids와 build-inputs가 --force 없이 기존 출력 덮어쓰기를 거부하고 --force 시 허용하는지 검증한다."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = _make_synthetic_prepared(root)
            dev_out = root / "dev.json"
            select_argv = [
                "select-dev-ids",
                "--prepared",
                str(prepared),
                "--count",
                "4",
                "--seed",
                "42",
                "--max-per-group",
                "2",
                "--out",
                str(dev_out),
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(prepare_rag_eval.main(select_argv), 0)
            original_dev = dev_out.read_text(encoding="utf-8")

            # --force 없이 동일 경로 재실행 시 기존 파일을 보존하고 오류를 발생시켜야 한다.
            with self.assertRaisesRegex(ValueError, "--force"):
                prepare_rag_eval.main(select_argv)
            self.assertEqual(dev_out.read_text(encoding="utf-8"), original_dev)

            # --force 지정 시 덮어쓰기를 허용한다.
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(prepare_rag_eval.main([*select_argv, "--force"]), 0)

            out_dir = root / "out"
            build_argv = [
                "build-inputs",
                "--prepared",
                str(prepared),
                "--split",
                "dev",
                "--ids",
                str(dev_out),
                "--preset",
                "top1_p0",
                "--out-dir",
                str(out_dir),
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(prepare_rag_eval.main(build_argv), 0)

            # --force 없이 build-inputs 재실행 시 덮어쓰기를 차단해야 한다.
            with self.assertRaisesRegex(ValueError, "--force"):
                prepare_rag_eval.main(build_argv)

            # --force 지정 시 build-inputs 덮어쓰기를 허용한다.
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(prepare_rag_eval.main([*build_argv, "--force"]), 0)


if __name__ == "__main__":
    unittest.main()
