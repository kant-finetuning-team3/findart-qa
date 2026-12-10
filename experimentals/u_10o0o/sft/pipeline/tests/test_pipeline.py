"""차기 SFT 데이터셋 빌더 및 설정 Lock 오프라인 테스트."""

import json
from pathlib import Path
import tempfile
import unittest

PIPELINE_DIR = Path(__file__).resolve().parents[1]
ROOT = PIPELINE_DIR.parents[3]
from experimentals.u_10o0o.sft.pipeline.ab_compare import (
    build_ab_scorecard,
    compute_pair_retention_fix,
    evaluate_promotion_gates,
    select_v7_stage1_winner,
)
from experimentals.u_10o0o.sft.pipeline.build_dataset import assemble_sft_records, sample_by_group_cap
from experimentals.u_10o0o.sft.pipeline.build_v5_dpo import _map_to_policy_tag
from experimentals.u_10o0o.sft.pipeline.build_v6_targeted import (
    retag_legacy_other_error,
    sample_by_error_quota,
    validate_teacher_quality,
)
from experimentals.u_10o0o.sft.pipeline.build_v7_rs_sft import (
    assemble_v7_datasets,
    export_surgical_tasks,
    filter_rollouts,
    filter_single_candidate,
    validate_v7_dataset_guardrails,
)
from experimentals.u_10o0o.sft.pipeline.curate_dataset import (
    min_fact_token_recall,
    passes_numeric_contract,
    synthesize_answer_from_facts,
)
from experimentals.u_10o0o.sft.pipeline.eval_adapter import resolve_adapter_path
from experimentals.u_10o0o.sft.pipeline.merge_eval import compute_weighted_delta_pure
from experimentals.u_10o0o.sft.pipeline.rollout_v7 import (
    classify_rollout_stratum,
    sample_stratified_rollout_ids,
)
from src.baseline import load_baseline
from src.corpus import IsolatedCorpus, disclosure_groups, load_train_dev_corpus
from src.evaluation import load, load_policy, text_hash
from experimentals.u_10o0o.sft.pipeline.sweep_eval import compute_gpu_worker_slots
from experimentals.u_10o0o.sft.pipeline.train_dpo_eval import completion_logit_slice_bounds
from experimentals.u_10o0o.sft.pipeline.train_eval import (
    aggregate_token_mean_metrics,
    compute_completion_ce_and_kl_sums,
    extract_completion_span,
    forward_completion_logits,
    probe_logits_strategy,
    resolve_init_adapter_path,
)
from experimentals.u_10o0o.sft.pipeline.train_eval import completion_logit_slice_bounds as train_logit_slice_bounds


class PipelineTests(unittest.TestCase):
    def _toy_corpus(self):
        docs = {}
        qa = {}
        for i in range(1, 8):
            text = f"doc-{i}"
            did = text_hash(text)
            # 1..3 -> 그룹 10, 4 -> 그룹 20, 5..6 -> 그룹 30(dev), 7 -> 보호 대상 test 그룹 99.
            sid = 10 if i <= 3 else (20 if i == 4 else (30 if i <= 6 else 99))
            docs[did] = {
                "document_id": did,
                "text": text,
                "source_references": [{"source_doc_id": sid}],
            }
            qa[i] = {
                "question_id": i,
                "question": f"Q{i}",
                "expected_document_ids": [did],
                "source_doc_id": sid,
                "company": "Co",
                "doc_type": "사업보고서",
            }
        groups = disclosure_groups(docs)
        return IsolatedCorpus(
            qa=qa,
            docs=docs,
            groups=groups,
            test_ids=frozenset({7}),
            protected_groups=frozenset({99}),
        )

    def test_sample_by_group_cap_and_leakage_isolation(self):
        corpus = self._toy_corpus()
        baseline = load_baseline()
        sampled = sample_by_group_cap(
            [1, 2, 3, 4], corpus, limit=4, max_per_group=2, seed=42
        )
        self.assertEqual(sum(1 for q in sampled if corpus.group(q) == 10), 2)

        normal = {
            q: {
                "answer": f"ans-{q}",
                "target_error": "정상 대조",
                "source_kind": "p0_pass",
            }
            for q in (1, 2, 3)
        }
        # 문항 6은 dev_ids=[5]와 공시 그룹 30을 공유하므로 학습 풀에서 자동 제외되어야 한다.
        errors = {
            q: {
                "answer": f"ans-{q}",
                "target_error": "계산·방향 오류",
                "source_kind": "rewritten",
            }
            for q in (4, 6)
        }
        train, dev = assemble_sft_records(
            normal,
            errors,
            dev_ids=[5],
            corpus=corpus,
            baseline=baseline,
            max_per_group=2,
        )
        self.assertEqual(len(dev), 1)
        self.assertEqual(dev[0]["context_sha256"], dev[0]["document_id"])
        train_ids = {r["question_id"] for r in train}
        self.assertIn(4, train_ids)
        self.assertNotIn(6, train_ids)
        self.assertEqual(sum(1 for r in train if r["group_id"] == 10), 2)

        with self.assertRaisesRegex(ValueError, "Test"):
            assemble_sft_records(
                normal, errors, dev_ids=[7], corpus=corpus, baseline=baseline
            )

    def test_v4_config_respects_team_locks(self):
        cfg = load(PIPELINE_DIR / "configs/v4_scaled.json")
        self.assertEqual(cfg["training"]["per_device_train_batch_size"], 1)
        self.assertLessEqual(cfg["lora"]["r"], 16)
        self.assertEqual(cfg["data"]["max_seq_length"], 8192)
        self.assertEqual(cfg["training"]["lr_scheduler_type"], "cosine")

    def test_curate_helpers_and_frozen_dev_isolation(self):
        facts = [
            {
                "id": "f1",
                "expect": "2024년 매출은 44조 6,216억원이다.",
                "number": {"value": "446216", "unit": "억원"},
            },
            {
                "id": "f2",
                "expect": "비중 차이는 75.30%p다.",
                "number": {"value": "75.30", "unit": "%p"},
            },
            {
                "id": "f3",
                "expect": "영업이익률은 약 3.90%다.",
                "number": {"value": "3.898", "unit": "%", "round_places": [2]},
            },
        ]
        synthesized = synthesize_answer_from_facts(facts)
        self.assertTrue(passes_numeric_contract(facts, synthesized))
        self.assertFalse(
            passes_numeric_contract([facts[1]], "비중 차이는 75.30%입니다.")
        )
        self.assertGreaterEqual(min_fact_token_recall(facts, synthesized), 0.9)

        # 고정 Dev ID 120건은 Test·Calibration 보호 그룹과 겹치지 않아야 한다.
        dev_ids = load(PIPELINE_DIR / "configs/dev_ids.json")
        self.assertEqual(len(dev_ids), 120)
        corpus = load_train_dev_corpus()
        corpus.assert_no_leakage([], dev_ids)

    def test_v5_dpo_config_and_helpers(self):
        cfg = load(PIPELINE_DIR / "configs/v5_dpo.json")
        self.assertEqual(cfg["training"]["per_device_train_batch_size"], 1)
        self.assertLessEqual(cfg["lora"]["r"], 16)
        self.assertEqual(cfg["data"]["max_seq_length"], 8192)
        self.assertEqual(cfg["training"]["lr_scheduler_type"], "cosine")
        self.assertEqual(cfg["method"], "dpo_rpo")

        # 시프트 로짓 슬라이싱 경계 및 공식 오류 태그 정규화 검증
        self.assertEqual(completion_logit_slice_bounds(100, 15), (99, 114))
        with self.assertRaises(ValueError):
            completion_logit_slice_bounds(0, 5)
        with self.assertRaises(ValueError):
            completion_logit_slice_bounds(10, 0)

        allowed = set(load_policy()["errors"])
        for raw_tag in (
            "요청 항목 누락",
            "표·명단 집계",
            "행·기간·대상",
            "단위·증감 계산",
            "근거 없는 부연",
            "답변 가능 범위",
            "회계·규정 범위",
            "기타",
        ):
            self.assertIn(_map_to_policy_tag(raw_tag, allowed), allowed)

    def test_v5_clean_sweep_configs_and_worker_slots(self):
        cfg_paths = sorted((PIPELINE_DIR / "configs").glob("v5_sft_c*.json"))
        self.assertEqual(len(cfg_paths), 5)
        run_ids = set()
        for cp in cfg_paths:
            cfg = load(cp)
            run_ids.add(cfg["run_id"])
            self.assertEqual(cfg["training"]["per_device_train_batch_size"], 1)
            self.assertLessEqual(cfg["lora"]["r"], 16)
            self.assertEqual(cfg["data"]["max_seq_length"], 8192)
            self.assertEqual(cfg["training"]["lr_scheduler_type"], "cosine")
        self.assertEqual(len(run_ids), 5)

        # 단일 L4(22GB), 80GB 대형 GPU 1장, 멀티 GPU 슬롯 배분 검증
        self.assertEqual(compute_gpu_worker_slots([22.0]), [0])
        self.assertEqual(compute_gpu_worker_slots([79.2]), [0, 0, 0])
        self.assertEqual(compute_gpu_worker_slots([22.0, 22.0]), [0, 1])
        self.assertEqual(
            compute_gpu_worker_slots([79.2, 79.2], max_workers=4), [0, 1, 0, 1]
        )
        self.assertEqual(compute_gpu_worker_slots([]), [0])

    def test_v6_configs_and_dev2_isolation(self):
        inc = load(PIPELINE_DIR / "configs/incumbent_baseline.json")
        self.assertEqual(inc["incumbent_id"], "v5_sft_c5_core150_a16_acc4")

        v6_cfgs = sorted((PIPELINE_DIR / "configs").glob("v6_*.json"))
        self.assertEqual(len(v6_cfgs), 4)
        for cp in v6_cfgs:
            cfg = load(cp)
            self.assertEqual(cfg["training"]["per_device_train_batch_size"], 1)
            self.assertLessEqual(cfg["lora"]["r"], 16)
            self.assertEqual(cfg["data"]["max_seq_length"], 8192)
            self.assertEqual(cfg["training"]["lr_scheduler_type"], "cosine")

        # Arm B1의 init_adapter 경로 해석이 정상 동작해야 한다.
        b1_cfg = load(PIPELINE_DIR / "configs/v6_sft_b1_from_c5_delta80_lr5e6.json")
        resolved = resolve_init_adapter_path(b1_cfg)
        self.assertIsNotNone(resolved)
        self.assertTrue(str(resolved).endswith("v5_sft_c5_core150_a16_acc4/adapter"))

        # Dev-1(120)과 Dev-2(60)는 공시 그룹 및 보호 그룹과 완전히 분리되어야 한다.
        dev1_ids = load(PIPELINE_DIR / "configs/dev_ids.json")
        dev2_ids = load(PIPELINE_DIR / "configs/dev2_holdout60_ids.json")
        self.assertEqual(len(dev2_ids), 60)
        corpus = load_train_dev_corpus()
        corpus.assert_no_leakage(dev2_ids, dev1_ids)
        corpus.assert_no_leakage([], dev1_ids + dev2_ids)

    def test_v6_error_quota_sampling_and_quality_checks(self):
        corpus = self._toy_corpus()
        err_teachers = {
            1: {
                "answer": "답변 10백만원",
                "target_error": "기타",
                "source_kind": "v5_legacy",
            },
            2: {
                "answer": "답변 20백만원",
                "target_error": "기타",
                "source_kind": "v5_legacy",
            },
            3: {
                "answer": "답변 30백만원",
                "target_error": "대상·계정 혼동",
                "source_kind": "v6_targeted_deficit",
            },
            4: {
                "answer": "답변 5.0%p",
                "target_error": "단위·환산 오류",
                "source_kind": "v6_targeted_deficit",
            },
        }
        # 쿼터 우선 배정 + '기타' 상한 1건 + 그룹 10 최대 2건 상한을 동시에 검증한다.
        picked = sample_by_error_quota(
            err_teachers,
            corpus,
            limit=4,
            quotas={"대상·계정 혼동": 1, "단위·환산 오류": 1},
            max_other=1,
            max_per_group=2,
            seed=42,
        )
        self.assertIn(3, picked)
        self.assertIn(4, picked)
        self.assertLessEqual(
            sum(1 for q in picked if err_teachers[q]["target_error"] == "기타"), 1
        )
        self.assertLessEqual(sum(1 for q in picked if corpus.group(q) == 10), 2)

        # 구조 신호 기반 '기타' 재태깅과 단위/%p 품질 검증을 확인한다.
        retagged = retag_legacy_other_error(
            current_tag="기타",
            question="비중 차이는?",
            context="(단위: 백만원)\n| 항목 | 값 |\n| --- | --- |",
            key_item={"facts": [{"id": "f1", "expect": "3.2%p 높다."}]},
        )
        self.assertEqual(retagged, "단위·환산 오류")
        q_bad = validate_teacher_quality(
            [{"question_id": 10, "answer": "차이는 3.2%입니다."}],
            {
                10: {
                    "facts": [
                        {
                            "id": "f1",
                            "expect": "3.2%p",
                            "number": {"value": "3.2", "unit": "%p"},
                        }
                    ]
                }
            },
        )
        self.assertFalse(q_bad["ok"])
        self.assertEqual(q_bad["pp_bad"], [10])

    def test_svd_lora_delta_respects_alpha_scaling(self):
        # alpha=16(scale=1.0)과 alpha=32(scale=2.0) 소스의 유효 델타 가중합을 정확히 검증한다.
        src1 = {
            "weight": 0.6,
            "r": 2,
            "lora_alpha": 2,
            "B": [[1.0, 0.0], [0.0, 2.0]],
            "A": [[3.0, 0.0], [0.0, 1.0]],
        }
        src2 = {
            "weight": 0.4,
            "r": 2,
            "lora_alpha": 4,
            "B": [[2.0, 0.0], [0.0, 1.0]],
            "A": [[1.0, 0.0], [0.0, 5.0]],
        }
        # 기대값: 0.6*1.0*diag(3,2) + 0.4*2.0*diag(2,5) = diag(1.8+1.6, 1.2+4.0) = diag(3.4, 5.2)
        delta = compute_weighted_delta_pure([src1, src2])
        self.assertAlmostEqual(delta[0][0], 3.4, places=6)
        self.assertAlmostEqual(delta[1][1], 5.2, places=6)
        self.assertAlmostEqual(delta[0][1], 0.0, places=6)
        self.assertAlmostEqual(delta[1][0], 0.0, places=6)

    def test_ab_compare_retention_fix_and_gates(self):
        def _mk(rows_spec):
            return {
                "questions": [
                    {
                        "question_id": qid,
                        "grade": grade,
                        "diagnostics": ["실제 지문 밖 주장"]
                        if "지문 밖 주장" in errs
                        else [],
                        "generation": {"finish_reason": "stop"},
                        "auto": {"errors": errs, "detail": {"reason": f"r-{qid}"}},
                    }
                    for qid, grade, errs in rows_spec
                ]
            }

        p0 = _mk(
            [
                (1, "완전 충족", []),
                (2, "부분 충족", ["단위·환산 오류"]),
                (3, "미흡", ["대상·계정 혼동"]),
                (4, "미흡", ["근거 한계 처리 오류"]),
            ]
        )
        c5 = _mk(
            [
                (1, "완전 충족", []),
                (2, "완전 충족", []),
                (3, "미흡", ["대상·계정 혼동"]),
                (4, "미흡", ["근거 한계 처리 오류"]),
            ]
        )
        v6 = _mk(
            [
                (1, "완전 충족", []),
                (2, "완전 충족", []),
                (3, "완전 충족", []),
                (4, "완전 충족", []),
            ]
        )
        pair = compute_pair_retention_fix(
            {q["question_id"]: q for q in c5["questions"]},
            {q["question_id"]: q for q in v6["questions"]},
        )
        self.assertEqual(pair["retention_rate"], 100.0)
        self.assertEqual(pair["fix_rate"], 100.0)
        self.assertEqual(pair["net_full_gain"], 2)

        rep_json, rep_md = build_ab_scorecard(
            p0_score=p0,
            incumbent_score=c5,
            incumbent_samebatch_score=c5,
            candidate_score=v6,
            candidate_name="v6_test",
        )
        self.assertEqual(rep_json["gates"]["verdict"], "PROMOTE")
        self.assertIn("유지율(Retention)", rep_md)
        self.assertIn("`PROMOTE`", rep_md)

        # 순이득이 부족하면 HOLD 판정이 나와야 한다.
        gates_hold = evaluate_promotion_gates(
            p0_summary=rep_json["summaries"]["p0"],
            inc_summary=rep_json["summaries"]["c5"],
            cand_summary=rep_json["summaries"]["c5"],
            vs_incumbent=compute_pair_retention_fix(
                {q["question_id"]: q for q in c5["questions"]},
                {q["question_id"]: q for q in c5["questions"]},
            ),
        )
        self.assertEqual(gates_hold["verdict"], "HOLD")

    def test_v7_configs_and_stratified_rollout_isolation(self):
        rcfg = load(PIPELINE_DIR / "configs/v7_rollout_p0_1200.json")
        self.assertEqual(rcfg["sampling"]["target_total"], 1200)
        self.assertEqual(rcfg["generation"]["k"], 4)

        v7_cfgs = sorted((PIPELINE_DIR / "configs").glob("v7_sft_*.json"))
        self.assertEqual(len(v7_cfgs), 3)
        for cp in v7_cfgs:
            cfg = load(cp)
            self.assertEqual(cfg["training"]["per_device_train_batch_size"], 1)
            self.assertLessEqual(cfg["lora"]["r"], 16)
            self.assertEqual(cfg["lora"]["lora_alpha"], 16)
            self.assertEqual(cfg["data"]["max_seq_length"], 8192)
            self.assertEqual(cfg["training"]["lr_scheduler_type"], "cosine")
            self.assertEqual(cfg["training"]["loss_reduction"], "token_mean")
            self.assertEqual(cfg["training"]["kl_direction"], "forward")

        # Q11032형 희소표 반례, Q10696형 행 단위 예외, 비사고 천장 필터를 검증한다.
        sparse_ctx = (
            "\n| 항목 | 값1 | 값2 |\n| --- | --- | --- |\n"
            + "\n| A | - | - |" * 5
            + "\n| SKB | 100,000 | - |"
        )
        prim_sp, flags_sp, ceil_sp = classify_rollout_stratum(
            "미상환 잔액은?",
            sparse_ctx,
            {
                "facts": [
                    {
                        "id": "f1",
                        "expect": "100,000백만원",
                        "number": {"value": "100000", "unit": "백만원"},
                    }
                ]
            },
        )
        self.assertEqual(prim_sp, "counter_sparse_nonzero")
        self.assertIn("counter_sparse_nonzero", flags_sp)
        self.assertFalse(ceil_sp)

        ex_ctx = (
            "(단위: 백만원)\n| 항목 | 값 |\n| --- | --- |\n| 기본주당이익(원) | 2,356 |"
        )
        prim_ex, _, ceil_ex = classify_rollout_stratum(
            "기본주당이익은 얼마인가?",
            ex_ctx,
            {
                "facts": [
                    {
                        "id": "f1",
                        "expect": "2,356원",
                        "number": {"value": "2356", "unit": "원"},
                    }
                ]
            },
        )
        self.assertEqual(prim_ex, "counter_row_unit_exception")
        self.assertFalse(ceil_ex)

        huge_tbl = "| 열 |\n| --- |" + "\n| 행 |" * 45
        _, _, is_ceil = classify_rollout_stratum(
            "임원 전원 몇 명인지 전체 목록을 나열하시오.",
            huge_tbl,
            {"facts": [{"id": f"f{i}", "expect": f"임원{i}"} for i in range(5)]},
        )
        self.assertTrue(is_ceil)

        # 준비된 1,200문항 프롬프트 파일이 있으면 실제 코퍼스 기준으로 누수 0건까지 재확인한다.
        prompts_path = (
            ROOT
            / "data/experiments/u_10o0o/u_10o0o_sft_v7_rs/rollouts/rollout_prompts_1200.jsonl"
        )
        if prompts_path.is_file():
            corpus = load_train_dev_corpus()
            dev1_ids = load(PIPELINE_DIR / "configs/dev_ids.json")
            dev2_ids = load(PIPELINE_DIR / "configs/dev2_holdout60_ids.json")
            selected = [
                json.loads(ln)["question_id"]
                for ln in prompts_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(selected), 1200)
            corpus.assert_no_leakage(selected, dev1_ids + dev2_ids)

    def test_v7_stage1_filter_and_guardrails(self):
        key_unit = {
            "facts": [
                {
                    "id": "f1",
                    "expect": "2,356원",
                    "number": {"value": "2356", "unit": "원"},
                }
            ]
        }
        ok_wrong_mult, rs_wrong_mult = filter_single_candidate(
            question_id=10696,
            answer="기본주당이익은 2,356백만원입니다.",
            finish_reason="stop",
            key_item=key_unit,
        )
        self.assertFalse(ok_wrong_mult)
        self.assertIn("wrong_money_multiplier_unit", rs_wrong_mult)

        ok_good, rs_good = filter_single_candidate(
            question_id=10696,
            answer="기본주당이익은 2,356원입니다.",
            finish_reason="stop",
            key_item=key_unit,
        )
        self.assertTrue(ok_good, f"정답이 거부되었습니다: {rs_good}")

        ok_rep, rs_rep = filter_single_candidate(
            question_id=1,
            answer="동일한 문장이 반복됩니다. " * 6,
            finish_reason="stop",
            key_item=None,
        )
        self.assertFalse(ok_rep)
        self.assertIn("repetition_collapse", rs_rep)

        corpus = self._toy_corpus()
        key_toy = {
            q: {
                "facts": [
                    {
                        "id": "f1",
                        "expect": f"수치는 {q * 10}원이다.",
                        "number": {"value": str(q * 10), "unit": "원"},
                    }
                ]
            }
            for q in range(1, 5)
        }
        good_pad = (
            " 공시 사업보고서 본문의 연결재무제표 주석 사항과 감사보고서 세부 내역을 대조한 확정 결과입니다. "
            "해당 기간 중 별도의 변동 요인이나 예외 조항은 추가 보고되지 않았으며 표의 합계 및 각 항목별 공시 수치와 정확히 일치합니다."
        )
        good_records = [
            {
                "question_id": 1,
                "tier": "frontier",
                "feature_flags": ["counter_sparse_nonzero"],
                "teacher_answer": "희소 표 확인 결과 수치는 10원입니다." + good_pad,
                "p0_draft_char_len": 160,
            },
            {
                "question_id": 2,
                "tier": "anchor",
                "feature_flags": ["counter_row_unit_exception"],
                "teacher_answer": "행 단위 예외 적용 시 수치는 20원입니다." + good_pad,
                "p0_draft_char_len": 165,
            },
            {
                "question_id": 4,
                "tier": "surgical",
                "feature_flags": [],
                "teacher_answer": "수정된 수치는 40원입니다." + good_pad,
                "p0_draft_char_len": 160,
            },
        ]
        summary = validate_v7_dataset_guardrails(
            records=good_records,
            corpus=corpus,
            blocked_ids={5, 6},
            key_by_qid=key_toy,
            max_per_group=2,
            min_sparse_nonzero=1,
            min_row_unit_exception=1,
        )
        self.assertEqual(summary["counter_sparse_nonzero"], 1)
        self.assertEqual(summary["counter_row_unit_exception"], 1)

        # 볼드 남발(스타일 충돌) 시 가드레일이 즉시 차단해야 한다.
        bloated = [
            {
                **r,
                "teacher_answer": "**항목**:\n- "
                + r["teacher_answer"]
                + " 가나다라" * 80,
            }
            for r in good_records
        ]
        with self.assertRaises(ValueError):
            validate_v7_dataset_guardrails(
                records=bloated,
                corpus=corpus,
                blocked_ids={5, 6},
                key_by_qid=key_toy,
                max_per_group=2,
                min_sparse_nonzero=1,
                min_row_unit_exception=1,
            )

    def test_train_eval_token_mean_and_kl_torch(self):
        # 순수 파이썬 구간에서도 토큰 경계·집계 수식을 항상 검증한다.
        p_len, comp = extract_completion_span([-100, -100, -100, 11, 12, 2])
        self.assertEqual((p_len, comp), (3, [11, 12, 2]))
        self.assertEqual(train_logit_slice_bounds(3, 3), (2, 5))
        with self.assertRaises(ValueError):
            extract_completion_span([-100, 10, -100, 11])

        agg = aggregate_token_mean_metrics([2.0, 10.0], [0.4, 1.6], [2, 8], kl_beta=0.1)
        # 총 토큰=10 -> CE 평균=1.20, KL 평균=0.20, 총합=1.22 (샘플 평균 (1.0+1.25)/2=1.125와 구별)
        self.assertAlmostEqual(agg["ce_loss"], 1.2, places=6)
        self.assertAlmostEqual(agg["kl_loss"], 0.2, places=6)
        self.assertAlmostEqual(agg["total_loss"], 1.22, places=6)
        self.assertEqual(agg["completion_tokens"], 10)

        try:
            import contextlib
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
        except ImportError:
            return

        class _TinyBackbone(nn.Module):
            def __init__(self, vocab: int, dim: int):
                super().__init__()
                self.emb = nn.Embedding(vocab, dim)
                self.base_proj = nn.Linear(dim, dim, bias=False)
                self.lora_delta = nn.Linear(dim, dim, bias=False)
                nn.init.zeros_(self.lora_delta.weight)
                self.adapter_disabled = False

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                h = self.emb(input_ids)
                out = self.base_proj(h)
                if not self.adapter_disabled:
                    out = out + self.lora_delta(h)
                return (out,)

        class _TinyCausalLM(nn.Module):
            def __init__(self, vocab: int = 16, dim: int = 8):
                super().__init__()
                self.model = _TinyBackbone(vocab, dim)
                self.lm_head = nn.Linear(dim, vocab, bias=False)

            @contextlib.contextmanager
            def disable_adapter(self):
                prev = self.model.adapter_disabled
                self.model.adapter_disabled = True
                try:
                    yield
                finally:
                    self.model.adapter_disabled = prev

            def forward(
                self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=0
            ):
                h = self.model(
                    input_ids, attention_mask=attention_mask, use_cache=use_cache
                )[0]
                if isinstance(logits_to_keep, int) and logits_to_keep > 0:
                    h = h[:, -logits_to_keep:, :]
                logits = self.lm_head(h)

                class _Out:
                    pass

                res = _Out()
                res.logits = logits
                return res

        torch.manual_seed(7)
        lm = _TinyCausalLM()
        params = [p for n, p in lm.named_parameters() if "lora_delta" in n]
        for p in lm.parameters():
            if "lora_delta" not in [k for k, v in lm.named_parameters() if v is p][0]:
                p.requires_grad_(False)

        strat = probe_logits_strategy(lm, params, device=torch.device("cpu"))
        self.assertEqual(strat, "logits_to_keep")

        x1 = torch.tensor([[1, 2, 3, 4, 5]])
        x2 = torch.tensor([[2, 3, 4, 6, 7, 8, 9]])
        # 짧은 응답(2토큰)과 긴 응답(4토큰) 간 토큰 평균 그래디언트가 평탄화 CE 합계와 일치해야 한다.
        p1, t1 = 3, [4, 5]
        p2, t2 = 3, [6, 7, 8, 9]
        total_tok = len(t1) + len(t2)

        l_keep = forward_completion_logits(
            lm, x1, torch.ones_like(x1), p1, len(t1), strategy="logits_to_keep"
        )
        l_back = forward_completion_logits(
            lm, x1, torch.ones_like(x1), p1, len(t1), strategy="backbone_slice"
        )
        l_full = forward_completion_logits(
            lm, x1, torch.ones_like(x1), p1, len(t1), strategy="full_slice"
        )
        self.assertTrue(torch.allclose(l_keep, l_full, atol=1e-6))
        self.assertTrue(torch.allclose(l_back, l_full, atol=1e-6))

        ce0, kl0 = compute_completion_ce_and_kl_sums(
            l_keep,
            torch.tensor(t1),
            ref_comp_logits=l_keep.detach(),
            kl_direction="forward",
        )
        # 초기 zero LoRA 상태에서는 pi == ref 이므로 KL이 0이어야 한다.
        self.assertAlmostEqual(float(kl0.item()), 0.0, places=6)

        with torch.no_grad():
            lm.model.lora_delta.weight.fill_(0.15)

        lm.zero_grad()
        with lm.disable_adapter():
            r1 = forward_completion_logits(
                lm, x1, torch.ones_like(x1), p1, len(t1), strategy="backbone_slice"
            ).detach()
            r2 = forward_completion_logits(
                lm, x2, torch.ones_like(x2), p2, len(t2), strategy="backbone_slice"
            ).detach()
        pi1 = forward_completion_logits(
            lm, x1, torch.ones_like(x1), p1, len(t1), strategy="logits_to_keep"
        )
        pi2 = forward_completion_logits(
            lm, x2, torch.ones_like(x2), p2, len(t2), strategy="logits_to_keep"
        )
        ce1, kl1 = compute_completion_ce_and_kl_sums(
            pi1, torch.tensor(t1), ref_comp_logits=r1, chunk_size=1
        )
        ce2, kl2 = compute_completion_ce_and_kl_sums(
            pi2, torch.tensor(t2), ref_comp_logits=r2, chunk_size=2
        )
        self.assertGreater(float(kl1.item()), 0.0)
        ((ce1 + 0.05 * kl1) / total_tok).backward()
        ((ce2 + 0.05 * kl2) / total_tok).backward()
        grad_accum = params[0].grad.clone()

        # 통합 평탄화 손실로 다시 순전파해 누적 그래디언트와 정확히 일치하는지 비교한다.
        lm.zero_grad()
        flat_r = torch.cat([r1.squeeze(0), r2.squeeze(0)], dim=0).float()
        pi1_b = forward_completion_logits(
            lm, x1, torch.ones_like(x1), p1, len(t1), strategy="logits_to_keep"
        )
        pi2_b = forward_completion_logits(
            lm, x2, torch.ones_like(x2), p2, len(t2), strategy="logits_to_keep"
        )
        flat_pi_b = torch.cat([pi1_b.squeeze(0), pi2_b.squeeze(0)], dim=0).float()
        unified_loss = F.nll_loss(
            F.log_softmax(flat_pi_b, dim=-1), torch.tensor(t1 + t2), reduction="mean"
        ) + 0.05 * F.kl_div(
            F.log_softmax(flat_pi_b, dim=-1),
            F.log_softmax(flat_r, dim=-1),
            reduction="batchmean",
            log_target=True,
        )
        unified_loss.backward()
        self.assertTrue(torch.allclose(grad_accum, params[0].grad, atol=1e-5))

    def test_v7_ab_select_winner_and_eval_adapter_resolve(self):
        def _mk(rows_spec):
            return {
                "questions": [
                    {
                        "question_id": qid,
                        "grade": grade,
                        "diagnostics": [],
                        "generation": {"finish_reason": "stop"},
                        "auto": {"errors": errs, "detail": {"reason": f"r-{qid}"}},
                    }
                    for qid, grade, errs in rows_spec
                ]
            }

        p0 = _mk(
            [
                (1, "완전 충족", []),
                (2, "부분 충족", []),
                (3, "미흡", []),
                (11032, "완전 충족", []),
                (10696, "미흡", []),
            ]
        )
        c5 = _mk(
            [
                (1, "완전 충족", []),
                (2, "완전 충족", []),
                (3, "미흡", []),
                (11032, "미흡", []),
                (10696, "완전 충족", []),
            ]
        )
        # A1: net=+1 이므로 v7 기준(+3) 미달, A2: net=+2(전체 비율상 100% 유지, 임계치 테스트용 min_net_gain=2)
        cand_drop = _mk(
            [
                (1, "미흡", []),
                (2, "완전 충족", []),
                (3, "완전 충족", []),
                (11032, "완전 충족", []),
                (10696, "완전 충족", []),
            ]
        )
        cand_win = _mk(
            [
                (1, "완전 충족", []),
                (2, "완전 충족", []),
                (3, "완전 충족", []),
                (11032, "완전 충족", []),
                (10696, "완전 충족", []),
            ]
        )

        sc_drop, _ = build_ab_scorecard(
            p0_score=p0,
            incumbent_score=c5,
            incumbent_samebatch_score=c5,
            candidate_score=cand_drop,
            candidate_name="v7_drop",
            min_retention_rate=95.0,
        )
        sc_win, md_win = build_ab_scorecard(
            p0_score=p0,
            incumbent_score=c5,
            incumbent_samebatch_score=c5,
            candidate_score=cand_win,
            candidate_name="v7_win",
            min_net_gain=2,
            min_retention_rate=95.0,
            require_targeted_reduction=False,
        )
        self.assertIn("Q11032", md_win)
        self.assertEqual(sc_win["watch_qids"]["net_delta"], 1)

        sel = select_v7_stage1_winner(
            [sc_drop, sc_win], min_net_gain=2, min_retention_rate=95.0
        )
        self.assertTrue(sel["unlock_dev2"])
        self.assertEqual(sel["selected_candidate"], "v7_win")

        with tempfile.TemporaryDirectory() as tmp:
            adp = Path(tmp) / "adapter"
            adp.mkdir()
            (adp / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adp / "adapter_model.safetensors").write_bytes(b"ok")
            self.assertEqual(resolve_adapter_path(adp), adp)

    def test_v7_end_to_end_filter_surgical_assemble(self):
        from unittest.mock import patch
        import zipfile
        from experimentals.u_10o0o.sft.pipeline import build_v7_rs_sft as b7

        # 희소표 반례(Q1), 행단위예외 반례(Q2), P0 1/4 프런티어(Q3), 0/4 외과적 수정(Q4), dev1(5), dev2(6)
        docs = {}
        qa = {}
        specs = {
            1: (
                10,
                "(단위: 백만원)\n| 항목 | 값1 | 값2 |\n| --- | --- | --- |\n"
                + "\n| X | - | - |" * 5
                + "\n| Y | 100 | - |",
                "희소표 잔액은?",
            ),
            2: (
                20,
                "(단위: 백만원)\n| 항목 | 값 |\n| --- | --- |\n| 주당이익(원) | 2,356 |",
                "주당이익은?",
            ),
            3: (30, "일반 본문 300자 이상 지문 내용입니다.", "일반 질문 3은?"),
            4: (40, "근거가 명시되지 않은 한계 지문입니다.", "미기재 항목은?"),
            5: (50, "dev1 본문", "dev1 질문"),
            6: (60, "dev2 본문", "dev2 질문"),
        }
        for qid, (sid, txt, qtxt) in specs.items():
            did = text_hash(txt)
            docs[did] = {
                "document_id": did,
                "text": txt,
                "source_references": [{"source_doc_id": sid}],
            }
            qa[qid] = {
                "question_id": qid,
                "question": qtxt,
                "expected_document_ids": [did],
                "source_doc_id": sid,
                "company": "Co",
                "doc_type": "사업보고서",
            }
        toy = IsolatedCorpus(
            qa=qa,
            docs=docs,
            groups=disclosure_groups(docs),
            test_ids=frozenset(),
            protected_groups=frozenset(),
        )
        toy_keys = {
            1: {
                "question_id": 1,
                "facts": [
                    {
                        "id": "f1",
                        "expect": "Y 잔액은 100백만원이다.",
                        "number": {"value": "100", "unit": "백만원"},
                    }
                ],
                "evidence_lines": [1],
            },
            2: {
                "question_id": 2,
                "facts": [
                    {
                        "id": "f1",
                        "expect": "주당이익은 2,356원이다.",
                        "number": {"value": "2356", "unit": "원"},
                    }
                ],
                "evidence_lines": [1],
            },
            3: {
                "question_id": 3,
                "facts": [{"id": "f1", "expect": "일반 정답 300이다."}],
                "evidence_lines": [1],
            },
            4: {
                "question_id": 4,
                "facts": [
                    {
                        "id": "f1",
                        "expect": "근거가 명시되어 있지 않아 확인할 수 없다.",
                        "kind": "limit",
                    }
                ],
                "evidence_lines": [1],
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            rollouts_p = tdir / "rollouts.jsonl"
            # Q1: 4/4 동일 합의(Anchor 분류 검증), Q2: 1/4 Frontier, Q3: 2/4 Frontier, Q4: 0/4 Surgical
            pad = (
                " 관련 상세 수치는 공시 사업보고서 본문 및 재무제표 주석 항목에 명확히 기재되어 있으며 "
                "해당 분기 보고 기준 및 감사보고서 내역과 정확히 일치하는 확정 사실입니다."
            )
            rollout_recs = [
                {
                    "question_id": 1,
                    "group_id": 10,
                    "primary_stratum": "counter_sparse_nonzero",
                    "feature_flags": ["counter_sparse_nonzero"],
                    "candidates": [
                        {
                            "sample_idx": i,
                            "answer": f"Y 잔액은 100백만원이다.{pad}",
                            "finish_reason": "stop",
                        }
                        for i in range(4)
                    ],
                },
                {
                    "question_id": 2,
                    "group_id": 20,
                    "primary_stratum": "counter_row_unit_exception",
                    "feature_flags": ["counter_row_unit_exception"],
                    "candidates": [
                        {
                            "sample_idx": 0,
                            "answer": f"주당이익은 2,356원이다.{pad}",
                            "finish_reason": "stop",
                        },
                        {
                            "sample_idx": 1,
                            "answer": "주당이익은 2,356백만원이다.",
                            "finish_reason": "stop",
                        },
                        {
                            "sample_idx": 2,
                            "answer": "<think>x</think>",
                            "finish_reason": "stop",
                        },
                        {"sample_idx": 3, "answer": "불명", "finish_reason": "stop"},
                    ],
                },
                {
                    "question_id": 3,
                    "group_id": 30,
                    "primary_stratum": "general_diverse",
                    "feature_flags": [],
                    "candidates": [
                        {
                            "sample_idx": 0,
                            "answer": f"일반 정답 300이다.{pad}",
                            "finish_reason": "stop",
                        },
                        {
                            "sample_idx": 1,
                            "answer": f"일반 정답 300이다. (참고){pad}",
                            "finish_reason": "stop",
                        },
                        {"sample_idx": 2, "answer": "모름", "finish_reason": "stop"},
                        {"sample_idx": 3, "answer": "모름", "finish_reason": "stop"},
                    ],
                },
                {
                    "question_id": 4,
                    "group_id": 40,
                    "primary_stratum": "limit_evidence",
                    "feature_flags": ["limit_evidence"],
                    "candidates": [
                        {
                            "sample_idx": i,
                            "answer": f"해당 항목은 존재한다.{pad}",
                            "finish_reason": "stop",
                        }
                        for i in range(4)
                    ],
                },
            ]
            rollouts_p.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rollout_recs)
                + "\n",
                encoding="utf-8",
            )

            dev1_p, dev2_p = tdir / "dev1.json", tdir / "dev2.json"
            dev1_p.write_text("[5]\n", encoding="utf-8")
            dev2_p.write_text("[6]\n", encoding="utf-8")
            cfg_p = tdir / "cfg.json"
            cfg_p.write_text(
                json.dumps(
                    {
                        "run_id": "v7_toy_run",
                        "seed": 42,
                        "data": {
                            "target_total": 4,
                            "max_per_group": 2,
                            "tier_ratios": {
                                "frontier": 0.5,
                                "anchor": 0.25,
                                "surgical": 0.25,
                            },
                            "min_sparse_nonzero": 1,
                            "min_row_unit_exception": 1,
                            "min_median_chars": 100,
                            "max_median_chars": 280,
                            "max_surgical_len_ratio": 1.3,
                            "max_seq_length": 8192,
                        },
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch.object(b7, "load_train_dev_corpus", return_value=toy),
                patch.object(b7, "_load_key_by_qid", return_value=toy_keys),
            ):
                rep = b7.filter_rollouts(
                    rollouts_jsonl=rollouts_p, out_dir=tdir / "verify"
                )
                self.assertEqual(rep["stage1_zero_pass_questions"], 1)

                # Stage 2 블라인드 판정 결과 기록: Q1(1건 중복압축 통과→Anchor!), Q2(1건 통과→Frontier), Q3(1건만 통과→Frontier)
                s2_dir = tdir / "verify/stage2_judge_chunks"
                chunk0 = json.loads(
                    (s2_dir / "chunk_00.json").read_text(encoding="utf-8")
                )
                out_rows = []
                for it in chunk0:
                    q, s = it["question_id"], it["sample_idx"]
                    grade = "부분 충족" if (q == 3 and s == 1) else "완전 충족"
                    out_rows.append(
                        {
                            "question_id": q,
                            "candidate_id": it["candidate_id"],
                            "grade": grade,
                        }
                    )
                (s2_dir / "out_00.json").write_text(
                    json.dumps(out_rows, ensure_ascii=False), encoding="utf-8"
                )

                urg = b7.export_surgical_tasks(
                    rollouts_jsonl=rollouts_p,
                    stage2_judge_dir=s2_dir,
                    out_dir=tdir / "verify/surgical",
                )
                self.assertEqual(urg["zero_pass_surgical_tasks"], 1)
                (tdir / "verify/surgical/out_00.json").write_text(
                    json.dumps(
                        [
                            {
                                "question_id": 4,
                                "answer": f"본문에 근거가 명시되어 있지 않아 확인할 수 없다.{pad}",
                                "target_error": "근거 한계 처리 오류",
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

                asm = b7.assemble_v7_datasets(
                    config_paths=[cfg_p],
                    rollouts_jsonl=rollouts_p,
                    stage2_judge_dir=s2_dir,
                    surgical_dir=tdir / "verify/surgical",
                    dev1_ids_path=dev1_p,
                    dev2_ids_path=dev2_p,
                    out_dir=tdir / "out",
                    pack_bundle=True,
                )
                tiers = asm["configs"][0]["tier_counts"]
                self.assertEqual(tiers, {"anchor": 1, "frontier": 2, "surgical": 1})
                bp = Path(asm["bundle"]["path"])
                with zipfile.ZipFile(bp) as zf:
                    names = set(zf.namelist())
                    self.assertIn(
                        "experimentals/u_10o0o/sft/pipeline/train_eval.py", names
                    )
                    self.assertIn(
                        "experimentals/u_10o0o/sft/pipeline/eval_adapter.py", names
                    )
                    self.assertIn(
                        "experimentals/u_10o0o/sft/pipeline/tests/test_pipeline.py",
                        names,
                    )
                    self.assertTrue(
                        any(
                            n.endswith("datasets/v7_toy_run/train.jsonl") for n in names
                        )
                    )

    def test_v8_configs_and_targeted_rollout_exclusion(self):
        """v8 롤아웃/학습 설정 Lock과 기존 롤아웃 제외·컨텍스트 쿼터 샘플링을 검증한다."""
        from experimentals.u_10o0o.sft.pipeline import rollout_v7 as r7

        r8 = load(PIPELINE_DIR / "configs/v8_rollout_p0_800.json")
        self.assertEqual(r8["sampling"]["target_total"], 800)
        self.assertEqual(sum(r8["sampling"]["ctx_bucket_quotas"].values()), 800)
        self.assertEqual(r8["generation"]["k"], 4)

        b_names = (
            "v8_sft_b1_rs_tok_b010_lr25e6.json",
            "v8_sft_b2_rs_tok_b014_lr3e5.json",
            "v8_sft_b3_rs_tok_b018_lr35e6.json",
        )
        kls = []
        for fn in b_names:
            cfg = load(PIPELINE_DIR / "configs" / fn)
            self.assertEqual(cfg["lora"]["r"], 16)
            self.assertEqual(cfg["lora"]["lora_alpha"], 16)
            self.assertEqual(cfg["training"]["per_device_train_batch_size"], 1)
            self.assertEqual(cfg["training"]["loss_reduction"], "token_mean")
            self.assertEqual(cfg["training"]["kl_direction"], "forward")
            kls.append(cfg["training"]["kl_beta"])
        self.assertEqual(kls, [0.1, 0.14, 0.18])

        corpus = load_train_dev_corpus()
        dev1_ids = {int(x) for x in load(PIPELINE_DIR / "configs/dev_ids.json")}
        dev2_ids = {
            int(x) for x in load(PIPELINE_DIR / "configs/dev2_holdout60_ids.json")
        }
        prior_ids = set(sorted(corpus.qa.keys() - dev1_ids - dev2_ids)[:50])
        meta, summary = r7.sample_stratified_rollout_ids(
            corpus,
            {},
            blocked_ids=dev1_ids | dev2_ids,
            strata_quotas={"calc_and_table": 10, "general_diverse": 10},
            target_total=20,
            max_per_group=2,
            exclude_question_ids=prior_ids,
            ctx_bucket_quotas={"<3k": 4, "3k-6k": 12, "6k+": 4},
            prefer_ctx_buckets=["3k-6k", "6k+", "<3k"],
            seed=77,
        )
        sel_ids = {m["question_id"] for m in meta}
        self.assertEqual(len(sel_ids), 20)
        self.assertTrue(sel_ids.isdisjoint(prior_ids))
        self.assertLessEqual(summary["ctx_bins"].get("<3k", 0), 4)
        corpus.assert_no_leakage(sorted(sel_ids), sorted(dev1_ids | dev2_ids))

    def test_v8_arithmetic_verification_and_merge_assemble(self):
        """v8 수식·반올림 검증, 온폴리시 산식 후보 우선 선별 및 다중 풀 병합 조립을 검증한다."""
        from experimentals.u_10o0o.sft.pipeline import build_v8_rs_sft as b8

        self.assertTrue(
            b8.has_inline_derivation(
                "증가율은 (43,345 - 36,267) / 36,267 × 100 = 19.52%입니다."
            )
        )
        self.assertFalse(b8.has_inline_derivation("2024-2025년 증가율은 19.52%입니다."))
        ok_good, _ = b8.verify_inline_arithmetic(
            "차이는 81,078 - 79,192 = 1,886백만원, 증가율은 ((43,345 - 36,267) / 36,267) × 100 = 19.52%입니다."
        )
        self.assertTrue(ok_good)
        ok_bad, _ = b8.verify_inline_arithmetic(
            "차이는 81,078 - 79,192 = 2,886백만원입니다."
        )
        self.assertFalse(ok_bad)
        ok_bad_round, _ = b8.verify_inline_arithmetic(
            "증가율은 ((43,345 - 36,267) / 36,267) × 100 = 19.53%입니다."
        )
        self.assertFalse(ok_bad_round)

        picked = b8.pick_best_onpolicy_candidate_v8(
            [
                {"sample_idx": 0, "answer": "증가율은 19.52%입니다."},
                {
                    "sample_idx": 1,
                    "answer": "전년 대비 증가는 (43,345 - 36,267) / 36,267 × 100 = 19.52%입니다.",
                },
            ],
            primary_stratum="calc_and_table",
            context_chars=4200,
        )
        self.assertEqual(picked["sample_idx"], 1)

        from unittest.mock import patch

        pad = " 관련 공시 표에서 대상 계정과 단위(백만원) 및 기준 시점을 본문 수치 그대로 대조해 명확히 확인한 결과입니다."
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            specs = {
                1: (
                    101,
                    ("중간 길이 공시 본문 " * 250)
                    + "(단위: 백만원) 매출 1,200 백만원 증가율 20.0%",
                    "비중과 증가율을 계산하라.",
                ),
                2: (
                    102,
                    "| A | - | 10 |\n| B | - | - |\n| C | - | - |\n| D | - | - |\n| E | 100 | 0 |",
                    "미상환 잔액을 쓰라.",
                ),
                3: (
                    103,
                    "(단위: 백만원)\n주당이익(단위: 원) 2,356",
                    "1주당 주당이익과 단위를 쓰라.",
                ),
                4: (
                    104,
                    ("중간 길이 표 본문 " * 250) + "A 100, B 120",
                    "외담대 증가율을 계산하라.",
                ),
                5: (105, "dev1 본문", "dev1 질문"),
                6: (106, "dev2 본문", "dev2 질문"),
            }
            docs = {}
            qa = {}
            for qid, (sid, txt, qtxt) in specs.items():
                did = text_hash(txt)
                docs[did] = {
                    "document_id": did,
                    "text": txt,
                    "source_references": [{"source_doc_id": sid}],
                }
                qa[qid] = {
                    "question_id": qid,
                    "question": qtxt,
                    "expected_document_ids": [did],
                    "source_doc_id": sid,
                    "company": "Co",
                    "doc_type": "사업보고서",
                }
            toy_corpus = IsolatedCorpus(
                qa=qa,
                docs=docs,
                groups=disclosure_groups(docs),
                test_ids=frozenset(),
                protected_groups=frozenset(),
            )
            toy_keys = {
                1: {
                    "question_id": 1,
                    "facts": [
                        {
                            "id": "f1",
                            "kind": "fact",
                            "expect": "증가율 20.0%",
                            "number": {"value": "20.0", "unit": "%"},
                        }
                    ],
                },
                2: {
                    "question_id": 2,
                    "facts": [
                        {
                            "id": "f1",
                            "kind": "fact",
                            "expect": "100백만원",
                            "number": {"value": "100", "unit": "백만원"},
                        }
                    ],
                },
                3: {
                    "question_id": 3,
                    "facts": [
                        {
                            "id": "f1",
                            "kind": "fact",
                            "expect": "2,356원",
                            "number": {"value": "2356", "unit": "원"},
                        }
                    ],
                },
                4: {
                    "question_id": 4,
                    "facts": [
                        {
                            "id": "f1",
                            "kind": "fact",
                            "expect": "20.0%",
                            "number": {"value": "20.0", "unit": "%"},
                        }
                    ],
                },
            }
            r_v7 = tdir / "v7_r.jsonl"
            r_v8 = tdir / "v8_r.jsonl"
            r_v7.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "question_id": 1,
                                "group_id": toy_corpus.group(1),
                                "document_id": qa[1]["expected_document_ids"][0],
                                "primary_stratum": "calc_and_table",
                                "feature_flags": ["calc_and_table"],
                                "candidates": [
                                    {
                                        "sample_idx": 0,
                                        "answer": f"증가율은 (1,200 - 1,000) / 1,000 × 100 = 20.0%이다.{pad}",
                                        "finish_reason": "stop",
                                        "has_think": False,
                                    }
                                ],
                            }
                        ),
                        json.dumps(
                            {
                                "question_id": 2,
                                "group_id": toy_corpus.group(2),
                                "document_id": qa[2]["expected_document_ids"][0],
                                "primary_stratum": "counter_sparse_nonzero",
                                "feature_flags": ["counter_sparse_nonzero"],
                                "candidates": [
                                    {
                                        "sample_idx": 0,
                                        "answer": f"잔액은 100백만원이다.{pad}",
                                        "finish_reason": "stop",
                                        "has_think": False,
                                    }
                                ],
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            r_v8.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "question_id": 3,
                                "group_id": toy_corpus.group(3),
                                "document_id": qa[3]["expected_document_ids"][0],
                                "primary_stratum": "counter_row_unit_exception",
                                "feature_flags": ["counter_row_unit_exception"],
                                "candidates": [
                                    {
                                        "sample_idx": 0,
                                        "answer": f"주당이익은 2,356원이다.{pad}",
                                        "finish_reason": "stop",
                                        "has_think": False,
                                    }
                                ],
                            }
                        ),
                        json.dumps(
                            {
                                "question_id": 4,
                                "group_id": toy_corpus.group(4),
                                "document_id": qa[4]["expected_document_ids"][0],
                                "primary_stratum": "calc_and_table",
                                "feature_flags": ["calc_and_table"],
                                "candidates": [
                                    {
                                        "sample_idx": 0,
                                        "answer": f"외담대 증가율은 25.0%로 추정된다.{pad}",
                                        "finish_reason": "stop",
                                        "has_think": False,
                                    }
                                ],
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            s2_v7, s2_v8 = tdir / "s2_v7", tdir / "s2_v8"
            s2_v7.mkdir()
            s2_v8.mkdir()
            (s2_v7 / "out_00.json").write_text(
                json.dumps(
                    [
                        {"question_id": 1, "sample_idx": 0, "grade": "완전 충족"},
                        {"question_id": 2, "sample_idx": 0, "grade": "완전 충족"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (s2_v8 / "out_00.json").write_text(
                json.dumps(
                    [{"question_id": 3, "sample_idx": 0, "grade": "완전 충족"}],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            surg_dir = tdir / "surg"
            surg_dir.mkdir()
            (surg_dir / "out_00.json").write_text(
                json.dumps(
                    [
                        {
                            "question_id": 4,
                            "answer": f"(120 - 100) / 100 × 100 = 20.0% 증가했다.{pad}",
                            "target_error": "계산·방향 오류",
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            dev1_p, dev2_p = tdir / "dev1.json", tdir / "dev2.json"
            dev1_p.write_text("[5]\n", encoding="utf-8")
            dev2_p.write_text("[6]\n", encoding="utf-8")
            cfg_p = tdir / "v8_toy.json"
            cfg_p.write_text(
                json.dumps(
                    {
                        "run_id": "v8_toy_run",
                        "seed": 42,
                        "data": {
                            "target_total": 4,
                            "max_per_group": 2,
                            "tier_ratios": {
                                "frontier": 0.25,
                                "anchor": 0.50,
                                "surgical": 0.25,
                            },
                            "ctx_bucket_quotas": {"<3k": 2, "3k-6k": 2, "6k+": 2},
                            "min_sparse_nonzero": 1,
                            "min_row_unit_exception": 1,
                            "min_median_chars": 40,
                            "max_median_chars": 300,
                        },
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch.object(b8, "load_train_dev_corpus", return_value=toy_corpus),
                patch.object(b8, "_load_key_by_qid", return_value=toy_keys),
            ):
                asm = b8.assemble_v8_datasets(
                    config_paths=[cfg_p],
                    rollout_files=[r_v7, r_v8],
                    stage2_dirs=[s2_v7, s2_v8],
                    surgical_dirs=[surg_dir],
                    dev1_ids_path=dev1_p,
                    dev2_ids_path=dev2_p,
                    out_dir=tdir / "v8_out",
                    pack_bundle=True,
                )
                self.assertEqual(asm["configs"][0]["total"], 4)
                self.assertGreaterEqual(asm["configs"][0]["inline_derivation_count"], 2)
                self.assertTrue(Path(asm["bundle"]["path"]).is_file())

    def test_v9_parse_thinking_and_selective_router(self):
        """Qwen3 사고 블록 분리 파서와 산술·대형표 조건부 라우터를 검증한다."""
        from experimentals.u_10o0o.sft.pipeline.run_v9_breakthrough import (
            parse_thinking_response,
            should_route_to_thinking,
        )

        think_txt, ans_txt, closed = parse_thinking_response(
            "<think>\n120 - 100 = 20\n</think>\n\n증감액은 20백만원입니다."
        )
        self.assertEqual(think_txt, "120 - 100 = 20")
        self.assertEqual(ans_txt, "증감액은 20백만원입니다.")
        self.assertTrue(closed)

        # 사고 블록 없이 곧바로 출력된 경우에도 최종 답변만 온전히 반환해야 한다.
        t2, a2, c2 = parse_thinking_response("단순 답변입니다.")
        self.assertEqual(t2, "")
        self.assertEqual(a2, "단순 답변입니다.")
        self.assertTrue(c2)

        # 닫힘 태그가 누락된 미완성 사고 문자열은 본답변으로 오염되면 안 된다.
        t3, a3, c3 = parse_thinking_response("<think>\n아직 계산 중인데 토큰 종료")
        self.assertIn("아직 계산 중", t3)
        self.assertEqual(a3, "")
        self.assertFalse(c3)

        routed_calc, reasons_calc = should_route_to_thinking(
            "제56기 대비 제57기 매출액 증감률(%)과 차이는 얼마인가?",
            "매출액: 100 -> 120",
        )
        self.assertTrue(routed_calc)
        self.assertTrue(bool(reasons_calc))

        dense_table = "\n".join(f"| 법인{i} | - | 100 |" for i in range(18))
        routed_tbl, _ = should_route_to_thinking(
            "미상환 잔액이 있는 회사는 어디이며 금액은 얼마인가?",
            dense_table,
        )
        self.assertTrue(routed_tbl)

        routed_plain, reasons_plain = should_route_to_thinking(
            "감사위원회는 어떤 역할을 수행하는가?",
            "감사위원회는 회계와 업무를 감사한다.",
        )
        self.assertFalse(routed_plain)
        self.assertEqual(reasons_plain, [])

    def test_v9_pinned_table_hints_and_ln_dpo_math(self):
        """표 단위·헤더 핀 주입기와 길이 정규화 DPO 수학식을 검증한다."""
        import math
        from experimentals.u_10o0o.sft.pipeline.run_v9_breakthrough import (
            compute_length_normalized_dpo_terms,
            extract_pinned_table_hints,
            inject_pinned_hints_into_messages,
        )

        ctx = (
            "1. 요약 재무정보\n(단위: 백만원)\n"
            "| 구분 | 제57기 | 제56기 |\n| --- | --- | --- |\n"
            "| 매출액 | 200 | 100 |\n| 기본주당이익(원) | 1,500 | 1,200 |\n"
        )
        hints = extract_pinned_table_hints(ctx)
        self.assertIn("단위: 백만원", hints)
        self.assertIn("제57기", hints)
        self.assertIn("기본주당이익(원)", hints)

        msgs = [
            {"role": "system", "content": "시스템 프롬프트"},
            {
                "role": "user",
                "content": f"문서 제목: 테스트 사업보고서\n\n본문:\n{ctx}\n\n질문: 기본주당이익은?",
            },
        ]
        injected = inject_pinned_hints_into_messages(msgs, ctx)
        self.assertEqual(injected[0]["content"], "시스템 프롬프트")
        self.assertIn("[표·단위 점검 메모]", injected[1]["content"])
        self.assertTrue(injected[1]["content"].endswith("질문: 기본주당이익은?"))

        # 표·단위가 없는 일반 지문은 원본 메시지를 그대로 보존해야 한다.
        plain_ctx = "당사는 지속가능경영 위원회를 운영하고 있습니다."
        plain_msgs = [
            {"role": "system", "content": "시스템"},
            {"role": "user", "content": f"본문:\n{plain_ctx}\n\n질문: 위원회 명칭은?"},
        ]
        self.assertEqual(
            inject_pinned_hints_into_messages(plain_msgs, plain_ctx), plain_msgs
        )

        # 초기 상태(pi == ref)에서는 길이 차이(200 vs 20)와 무관하게 마진 0, DPO 손실 log(2)여야 한다.
        terms_init = compute_length_normalized_dpo_terms(
            pi_c_sum=-100.0,
            c_len=200,
            pi_r_sum=-40.0,
            r_len=20,
            ref_c_sum=-100.0,
            ref_r_sum=-40.0,
            beta=0.2,
            nll_alpha=0.1,
        )
        self.assertAlmostEqual(terms_init["margin"], 0.0, places=6)
        self.assertAlmostEqual(terms_init["dpo_loss"], math.log(2.0), places=6)
        self.assertAlmostEqual(terms_init["nll_loss"], 0.5, places=6)

    def test_v9_routed_synthesis_summary_and_suite_isolation(self):
        """조건부 라우팅 합성기·지연시간 집계기 및 v9 전체 설정 무누수를 검증한다."""
        from experimentals.u_10o0o.sft.pipeline.run_v9_breakthrough import (
            prepare_v9_experiment_assets,
            summarize_v9_runs,
            synthesize_routed_predictions,
        )

        dev_rows = [
            {
                "question_id": 10,
                "document_id": "d10",
                "context_sha256": "h10",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {
                        "role": "user",
                        "content": "문서 제목: A 사업보고서\n\n본문:\n단순 텍스트\n\n질문: 위원회 명칭은?",
                    },
                ],
            },
            {
                "question_id": 20,
                "document_id": "d20",
                "context_sha256": "h20",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {
                        "role": "user",
                        "content": "문서 제목: B 사업보고서\n\n본문:\n매출 100 -> 150\n\n질문: 전기 대비 증가율(%)은?",
                    },
                ],
            },
        ]
        fast_preds = [
            {
                "question_id": 10,
                "status": "ok",
                "run": "fast",
                "answer": "빠른답10",
                "document_ids": ["d10"],
                "context_sha256": "h10",
                "generated_tokens": 20,
                "think_tokens": 0,
                "answer_tokens": 20,
                "max_new_tokens": 1024,
                "finish_reason": "stop",
                "elapsed_sec": 1.0,
                "budget_forced": False,
            },
            {
                "question_id": 20,
                "status": "ok",
                "run": "fast",
                "answer": "틀린빠른답20",
                "document_ids": ["d20"],
                "context_sha256": "h20",
                "generated_tokens": 25,
                "think_tokens": 0,
                "answer_tokens": 25,
                "max_new_tokens": 1024,
                "finish_reason": "stop",
                "elapsed_sec": 1.2,
                "budget_forced": False,
            },
        ]
        think_preds = [
            {
                "question_id": 10,
                "status": "ok",
                "run": "think",
                "answer": "느린답10",
                "document_ids": ["d10"],
                "context_sha256": "h10",
                "generated_tokens": 320,
                "think_tokens": 300,
                "answer_tokens": 20,
                "max_new_tokens": 1024,
                "finish_reason": "stop",
                "elapsed_sec": 5.0,
                "budget_forced": False,
            },
            {
                "question_id": 20,
                "status": "ok",
                "run": "think",
                "answer": "정확한사고답20",
                "document_ids": ["d20"],
                "context_sha256": "h20",
                "generated_tokens": 540,
                "think_tokens": 512,
                "answer_tokens": 28,
                "max_new_tokens": 1024,
                "finish_reason": "stop",
                "elapsed_sec": 6.0,
                "budget_forced": True,
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            dev_p = tdir / "dev.jsonl"
            fast_p = tdir / "runs/fast/predictions.jsonl"
            think_p = tdir / "runs/think/predictions.jsonl"
            routed_p = tdir / "runs/routed/predictions.jsonl"
            for p, items in (
                (dev_p, dev_rows),
                (fast_p, fast_preds),
                (think_p, think_preds),
            ):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(
                    "\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n",
                    encoding="utf-8",
                )

            routed_info = synthesize_routed_predictions(
                dev_jsonl=dev_p,
                fast_preds_path=fast_p,
                think_preds_path=think_p,
                out_preds_path=routed_p,
                run_label="routed",
            )
            self.assertEqual(routed_info["routed_think_count"], 1)
            self.assertEqual(routed_info["routed_fast_count"], 1)
            routed_rows = [
                json.loads(line)
                for line in routed_p.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            by_q = {r["question_id"]: r for r in routed_rows}
            self.assertEqual(by_q[10]["answer"], "빠른답10")
            self.assertEqual(by_q[20]["answer"], "정확한사고답20")
            self.assertAlmostEqual(by_q[10]["elapsed_sec"], 1.0)
            self.assertAlmostEqual(by_q[20]["elapsed_sec"], 6.0)

            rep = summarize_v9_runs(tdir / "runs", baseline_run="fast")
            by_run = {r["run_id"]: r for r in rep["runs"]}
            self.assertAlmostEqual(by_run["fast"]["mean_elapsed_sec"], 1.1, places=3)
            self.assertAlmostEqual(by_run["routed"]["mean_elapsed_sec"], 3.5, places=3)
            self.assertGreater(by_run["think"]["budget_forced_rate"], 0.4)

            # 실제 코퍼스 기반 v9 데이터·설정 준비 시 중복 비사고·DPO 제외 및 무누수가 유지되어야 한다.
            suite_cfg = PIPELINE_DIR / "configs/v9_breakthrough_suite.json"
            prep = prepare_v9_experiment_assets(
                suite_config_path=suite_cfg,
                out_dir=tdir / "v9_real_check",
                pack_bundle=False,
            )
            self.assertTrue(prep["leakage_checked"])
            self.assertEqual(prep["dev1_count"], 120)
            self.assertEqual(prep["c5_baseline_count"], 120)
            self.assertFalse(prep["dpo_enabled"])
            self.assertEqual(prep["dpo_pair_count"], 0)

    def test_v10_hybrid_cot_formatting_and_korean_think_guardrails(self):
        """v10 하이브리드 <think> 타깃 조립기와 영문 수다·길이·산식 가드레일을 검증한다."""
        from experimentals.u_10o0o.sft.pipeline.build_v10_hybrid_cot import (
            format_hybrid_target,
            validate_counterfactual_item,
            validate_korean_think_block,
        )

        # 빈 사고 타깃은 정확히 0토큰 직답 형식으로 조립되어야 한다.
        fast_tgt = format_hybrid_target("", "매출액은 100백만원입니다.")
        self.assertEqual(fast_tgt, "<think>\n\n</think>\n\n매출액은 100백만원입니다.")

        # 4줄 한국어 검산 타깃은 <think> 블록과 최종 답변이 깔끔히 분리되어야 한다.
        th = (
            "- 대상·기간: 제57기 매출액 증감률\n"
            "- 표·단위: 상단 단위 백만원, 100→120\n"
            "- 계산·대조: (120 - 100) / 100 × 100 = 20.0%\n"
            "- 한계 점검: 본문 내 요구 항목 모두 존재"
        )
        ok_th, errs_th = validate_korean_think_block(th)
        self.assertTrue(ok_th, errs_th)
        full_tgt = format_hybrid_target(
            th, "제56기 100백만원에서 제57기 120백만원으로 20.0% 증가했습니다."
        )
        self.assertTrue(full_tgt.startswith("<think>\n- 대상·기간:"))
        self.assertIn("\n</think>\n\n제56기", full_tgt)

        # 영문 수다("Okay, let's tackle...")가 섞이면 반드시 차단되어야 한다.
        ok_eng, errs_eng = validate_korean_think_block(
            "Okay, let's tackle this question. The user wants to know the revenue."
        )
        self.assertFalse(ok_eng)
        self.assertIn("english_chatter_in_think", errs_eng)

        # 대칭 반례 검증: pct_vs_pp의 pair_b에 %p가 빠지거나 수식이 틀리면 거절되어야 한다.
        bad_pp = {
            "pair_role": "pair_b",
            "target_error": "단위·환산 오류",
            "question": "두 부문 비중 차이는?",
            "korean_think": th,
            "answer": "80.0% - 20.0% = 60.0% 차이입니다.",
        }
        ok_cf1, errs_cf1 = validate_counterfactual_item(bad_pp, archetype="pct_vs_pp")
        self.assertFalse(ok_cf1)
        self.assertIn("missing_percent_point_unit", errs_cf1)

        good_pp = dict(bad_pp, answer="80.0% - 20.0% = 60.0%p 차이입니다.")
        ok_cf2, errs_cf2 = validate_counterfactual_item(good_pp, archetype="pct_vs_pp")
        self.assertTrue(ok_cf2, errs_cf2)

    def test_v10_configs_lock_and_three_arm_assembly(self):
        """v10 3-arm 설정 파일과 하이브리드·비사고 데이터셋 조립 무결성을 검증한다."""
        from unittest.mock import patch
        from experimentals.u_10o0o.sft.pipeline import build_v10_hybrid_cot as b10

        for name, expect_think in (
            ("v10_a1_hybrid_cot_core200.json", True),
            ("v10_a2_hybrid_cot_cf280.json", True),
            ("v10_a3_nothink_evfirst_cf260.json", False),
        ):
            cfg = load(PIPELINE_DIR / "configs" / name)
            self.assertEqual(cfg["training"]["per_device_train_batch_size"], 1)
            self.assertLessEqual(cfg["lora"]["r"], 16)
            self.assertEqual(bool(cfg["training"]["train_thinking"]), expect_think)
            self.assertEqual(bool(cfg["eval"]["thinking"]), expect_think)

        toy_corpus = self._toy_corpus()
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            gen_in = tdir / "gen_inputs"
            gen_out = tdir / "gen_outputs"
            (gen_in / "think_chunks").mkdir(parents=True)
            (gen_in / "cf_chunks").mkdir(parents=True)
            (gen_out / "think").mkdir(parents=True)
            (gen_out / "cf").mkdir(parents=True)

            # fast 1건(Q1), think 1건(Q2), cf 1공시×2쌍(anchor Q4)
            fast_row = {
                "question_id": 1,
                "group_id": 10,
                "document_id": toy_corpus.qa[1]["expected_document_ids"][0],
                "company": "Co",
                "doc_type": "사업보고서",
                "question": "Q1",
                "context": "doc-1",
                "teacher_answer": "단순 정상 답변 1입니다.",
                "source_kind": "c5",
                "target_error": "정상 대조",
            }
            (gen_in / "fast_pool_85.jsonl").write_text(
                json.dumps(fast_row, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            think_row = {
                "question_id": 2,
                "group_id": 10,
                "document_id": toy_corpus.qa[2]["expected_document_ids"][0],
                "company": "Co",
                "doc_type": "사업보고서",
                "question": "Q2 증감률은?",
                "context": "doc-2 100 120",
                "teacher_answer": "증감률 20.0%입니다.",
                "source_kind": "c5",
                "target_error": "계산·방향 오류",
            }
            (gen_in / "think_chunks/chunk_00.json").write_text(
                json.dumps([think_row], ensure_ascii=False), encoding="utf-8"
            )
            (gen_out / "think/out_00.json").write_text(
                json.dumps(
                    [
                        {
                            "question_id": 2,
                            "korean_think": (
                                "- 대상·기간: 제2기 매출 증감\n"
                                "- 표·단위: 백만원, 100→120\n"
                                "- 계산·대조: (120 - 100) / 100 × 100 = 20.0%\n"
                                "- 한계 점검: 본문 근거 충분"
                            ),
                            "evfirst_answer": "전기 100백만원에서 당기 120백만원으로 20백만원(20.0%) 증가했습니다.",
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            cf_doc = {
                "anchor_question_id": 4,
                "group_id": 20,
                "document_id": toy_corpus.qa[4]["expected_document_ids"][0],
                "company": "Co",
                "doc_type": "사업보고서",
                "archetype": "pct_vs_pp",
                "context": "doc-4 80.0% 20.0%",
            }
            (gen_in / "cf_chunks/cf_00.json").write_text(
                json.dumps([cf_doc], ensure_ascii=False), encoding="utf-8"
            )
            (gen_out / "cf/out_00.json").write_text(
                json.dumps(
                    [
                        {
                            "document_id": cf_doc["document_id"],
                            "anchor_question_id": 4,
                            "archetype": "pct_vs_pp",
                            "pairs": [
                                {
                                    "pair_role": "pair_a",
                                    "target_error": "계산·방향 오류",
                                    "question": "매출 증감률(%)은?",
                                    "korean_think": "- 대상·기간: 매출\n- 표·단위: 백만원\n- 계산·대조: (120 - 100) / 100 × 100 = 20.0%\n- 한계 점검: 충분",
                                    "answer": "100백만원에서 120백만원으로 20.0% 증가했습니다.",
                                },
                                {
                                    "pair_role": "pair_b",
                                    "target_error": "단위·환산 오류",
                                    "question": "두 부문 비중 차이(%p)는?",
                                    "korean_think": "- 대상·기간: 비중 차이\n- 표·단위: %p 주의\n- 계산·대조: 80.0 - 20.0 = 60.0%p\n- 한계 점검: 충분",
                                    "answer": "80.0%와 20.0%의 차이는 60.0%p입니다.",
                                },
                            ],
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            dev1_p, dev2_p = tdir / "dev1.json", tdir / "dev2.json"
            dev1_p.write_text("[5]\n", encoding="utf-8")
            dev2_p.write_text("[6]\n", encoding="utf-8")
            with patch.object(b10, "load_train_dev_corpus", return_value=toy_corpus):
                summary = b10.assemble_v10_datasets(
                    config_paths=[
                        PIPELINE_DIR / "configs/v10_a1_hybrid_cot_core200.json",
                        PIPELINE_DIR / "configs/v10_a2_hybrid_cot_cf280.json",
                        PIPELINE_DIR / "configs/v10_a3_nothink_evfirst_cf260.json",
                    ],
                    gen_inputs_dir=gen_in,
                    gen_outputs_dir=gen_out,
                    dev1_ids_path=dev1_p,
                    dev2_ids_path=dev2_p,
                    out_dir=tdir / "v10_out",
                    pack_bundle=False,
                )
            by_run = {c["run_id"]: c for c in summary["configs"]}
            self.assertEqual(by_run["v10_a1_hybrid_cot_core200"]["total"], 2)
            self.assertEqual(by_run["v10_a2_hybrid_cot_cf280"]["total"], 4)
            self.assertEqual(by_run["v10_a3_nothink_evfirst_cf260"]["total"], 4)
            # Arm C (nothink) 데이터에는 <think> 태그가 전혀 없어야 한다.
            a3_rows = [
                json.loads(line)
                for line in (
                    tdir / "v10_out/datasets/v10_a3_nothink_evfirst_cf260/train.jsonl"
                )
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.assertTrue(all("<think>" not in r["teacher_answer"] for r in a3_rows))

    def test_v11_post_think_masking_and_overflow_guard(self) -> None:
        """v11 Post-Think 인코더의 <think> 구간 -100 마스킹과 초장문 안전 절삭을 검증한다."""
        from experimentals.u_10o0o.sft.pipeline import build_v11_final as b11
        from experimentals.u_10o0o.sft.pipeline.train_eval import extract_completion_span

        class DummyTokenizer:
            """테스트용 경량 문자 단위 토크나이저."""

            eos_token_id = 999

            def apply_chat_template(
                self,
                messages,
                *,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ):
                base = "|".join(f"{m['role']}:{m['content']}" for m in messages)
                if enable_thinking:
                    return f"{base}|assistant\n"
                return f"{base}|assistant\n<think>\n\n</think>\n\n"

            def __call__(self, text, *, add_special_tokens=True):
                return {"input_ids": [ord(ch) % 250 + 1 for ch in text]}

        tok = DummyTokenizer()
        msgs = [{"role": "user", "content": "공시 본문과 질문"}]
        ans = "당기 매출액은 120백만원입니다."

        # 1) 비어 있지 않은 사고 접두사는 전부 -100으로 마스킹되고 정답만 완성부로 남아야 한다.
        ids1, labels1 = b11.encode_post_think_example(
            tok,
            msgs,
            think_prefix="Step 1: check table row 120.",
            answer=ans,
            max_seq_length=512,
        )
        _, comp1 = extract_completion_span(labels1)
        expected_ans_ids = tok(ans, add_special_tokens=False)["input_ids"] + [
            tok.eos_token_id
        ]
        self.assertEqual(comp1, expected_ans_ids)
        self.assertEqual(len(ids1), len(labels1))

        # 2) 빈 사고 접두사는 enable_thinking=False 경로로 전체 프롬프트가 -100 마스킹되어야 한다.
        ids2, labels2 = b11.encode_post_think_example(
            tok,
            msgs,
            think_prefix="",
            answer=ans,
            max_seq_length=512,
        )
        _, comp2 = extract_completion_span(labels2)
        self.assertEqual(comp2, expected_ans_ids)
        self.assertLess(len(ids2), len(ids1))

        # 3) 긴 사고 접두사로 max_seq_length 초과 위기 시 사고 중간부만 절삭하고 정답은 온전히 보존해야 한다.
        huge_think = "A" * 600
        ids3, labels3 = b11.encode_post_think_example(
            tok,
            msgs,
            think_prefix=huge_think,
            answer=ans,
            max_seq_length=160,
        )
        self.assertLessEqual(len(ids3), 160)
        _, comp3 = extract_completion_span(labels3)
        self.assertEqual(comp3, expected_ans_ids)

    def test_v11_suite_isolation_and_proxy_ranker(self) -> None:
        """v11 통합 설정 무결성, Test/Dev 무누수 격리 및 우승 후보 선정기 우선순위를 검증한다."""
        from experimentals.u_10o0o.sft.pipeline import build_v11_final as b11
        from experimentals.u_10o0o.sft.pipeline import run_v11_final_overnight as r11

        suite_path = PIPELINE_DIR / "configs/v11_final_suite.json"
        self.assertTrue(suite_path.is_file())
        suite_cfg = json.loads(suite_path.read_text(encoding="utf-8"))
        self.assertEqual(suite_cfg["eval_common"]["answer_budget"], 1024)
        self.assertEqual(suite_cfg["eval_common"]["think_budget"], 512)
        for cand in suite_cfg["sft_candidates"]:
            if cand["kind"] != "merge":
                self.assertEqual(cand["training"]["per_device_train_batch_size"], 1)
                self.assertLessEqual(cand["lora"]["r"], 16)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            key_items = [
                {
                    "question_id": 101,
                    "facts": [
                        {
                            "id": "f1",
                            "kind": "fact",
                            "expect": "매출액 1,200백만원",
                            "number": {
                                "value": "1200",
                                "unit": "백만원",
                                "tolerance": "0",
                            },
                        }
                    ],
                },
                {
                    "question_id": 102,
                    "facts": [
                        {
                            "id": "f1",
                            "kind": "limit",
                            "expect": "문서에 기재되어 있지 않아 알 수 없음",
                        }
                    ],
                },
            ]
            runs_root = tdir / "runs"
            for rid, a1, a2, st2, fin1 in [
                (
                    "cand_good",
                    "매출액은 1,200백만원입니다.",
                    "문서에 기재되어 있지 않아 확인할 수 없습니다.",
                    "ok",
                    "stop",
                ),
                (
                    "cand_weak",
                    "매출액은 900원입니다.",
                    "",
                    "ok",
                    "length",
                ),
            ]:
                rdir = runs_root / rid
                rdir.mkdir(parents=True, exist_ok=True)
                preds = [
                    {
                        "question_id": 101,
                        "status": "ok",
                        "run": rid,
                        "answer": a1,
                        "finish_reason": fin1,
                    },
                    {
                        "question_id": 102,
                        "status": st2,
                        "run": rid,
                        "answer": a2,
                        "finish_reason": "stop",
                    },
                ]
                (rdir / "predictions.jsonl").write_text(
                    "\n".join(json.dumps(x, ensure_ascii=False) for x in preds) + "\n",
                    encoding="utf-8",
                )

            ranked = r11.rank_dev1_candidates_proxy(
                runs_root=runs_root,
                candidate_ids=["cand_weak", "cand_good"],
                key_items=key_items,
            )
            self.assertEqual(ranked[0]["run_id"], "cand_good")
            self.assertGreater(ranked[0]["proxy_score"], ranked[1]["proxy_score"])

            # 외부 공식 블라인드 Lock 파일이 존재하면 프록시 점수보다 최우선으로 선택되어야 한다.
            lock_file = tdir / "v11_winner_lock.json"
            lock_file.write_text(
                json.dumps(
                    {"winner_run_id": "cand_weak", "source": "pure_llm_dev1"},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            chosen = r11.select_dev1_winners(
                runs_root=runs_root,
                candidate_ids=["cand_weak", "cand_good"],
                key_items=key_items,
                winner_lock_paths=[lock_file],
                max_auto_finalists=1,
            )
            self.assertEqual(chosen["winners"], ["cand_weak"])
            self.assertEqual(chosen["selection_source"], "winner_lock_file")
            self.assertTrue(callable(b11.build_v11_datasets_and_bundle))

    def test_v12_config_lock_and_upgrade_guardrails(self) -> None:
        """v12 설정 팀 Lock(P0·greedy·thinking=False·r<=16·batch=1) 및 답변 보강 가드레일을 검증한다."""
        from experimentals.u_10o0o.sft.pipeline import build_v12_p0_final as b12

        suite_path = PIPELINE_DIR / "configs/v12_p0_final_suite.json"
        suite = json.loads(suite_path.read_text(encoding="utf-8"))
        lock = suite["baseline_lock"]
        self.assertEqual(lock["prompt_id"], "P0")
        self.assertFalse(lock["thinking"])
        self.assertFalse(lock["do_sample"])
        self.assertEqual(lock["max_new_tokens"], 1024)
        self.assertEqual(lock["max_seq_length"], 8192)
        self.assertEqual(lock["per_device_train_batch_size"], 1)
        self.assertLessEqual(lock["max_lora_r"], 16)

        for cand in suite["sft_candidates"]:
            self.assertLessEqual(cand["lora"]["r"], 16)
            self.assertEqual(cand["lora"]["lora_alpha"], 32)
            self.assertEqual(cand["training"]["per_device_train_batch_size"], 1)
            self.assertEqual(cand["max_seq_length"], 8192)

        # 정상 보강 답변은 가드레일을 통과해야 한다.
        ok, reason = b12.verify_upgraded_answer(
            original_answer="2024년 점유율은 16.6%로 전년 16.3% 대비 0.3%p 높다.",
            upgraded_answer="2024년 점유율은 16.6%로, 전년(16.3%) 대비 0.3%p 상승했습니다(16.6% - 16.3% = 0.3%p).",
            context="2023년 16.3%, 2024년 16.6%",
        )
        self.assertTrue(ok, reason)

        # <think> 태그 혼입이나 %p 단위 유실, 수치 대량 유실은 차단되어야 한다.
        bad_think, _ = b12.verify_upgraded_answer(
            original_answer="매출액은 1,200백만원이다.",
            upgraded_answer="<think>계산</think>매출액은 1,200백만원입니다.",
            context="매출액 1,200백만원",
        )
        self.assertFalse(bad_think)

        bad_pctp, _ = b12.verify_upgraded_answer(
            original_answer="전년 대비 0.3%p 상승했다.",
            upgraded_answer="전년 대비 0.3% 상승했습니다.",
            context="0.3%p",
        )
        self.assertFalse(bad_pctp)

        bad_drop, _ = b12.verify_upgraded_answer(
            original_answer="자산 1,200백만원, 부채 450백만원, 자본 750백만원이다.",
            upgraded_answer="자산은 1,200백만원입니다.",
            context="자산 1,200 부채 450 자본 750",
        )
        self.assertFalse(bad_drop)

    def test_v12_funnel_ranking_and_distinct_soup_selector(self) -> None:
        """v12 Dev-1/Dev-2 종합 순위·반복 루프 페널티·서로 다른 축 Top-2 Soup 선정을 검증한다."""
        from experimentals.u_10o0o.sft.pipeline import run_v12_p0_final as r12

        self.assertEqual(
            r12.checkpoint_run_id("v12_a2", 2.0, [2.0, 2.5]),
            "v12_a2_ep20",
        )
        self.assertEqual(
            r12.checkpoint_run_id("v12_a1", 2.0, [2.0]),
            "v12_a1",
        )
        self.assertEqual(r12.parent_arm_id("v12_a2_ep25"), "v12_a2")
        self.assertTrue(
            r12.detect_repetition_loop(
                "동일한 긴 문장이 반복해서 출력되고 있습니다.\n" * 3
            )
        )
        self.assertFalse(r12.detect_repetition_loop("매출액은 1,200백만원입니다."))

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            key_d1 = [
                {
                    "question_id": 1,
                    "facts": [
                        {"kind": "fact", "number": {"value": "1200", "unit": "백만원"}}
                    ],
                },
                {
                    "question_id": 2,
                    "facts": [
                        {"kind": "fact", "number": {"value": "0.3", "unit": "%p"}}
                    ],
                },
            ]
            key_d2 = [
                {
                    "question_id": 3,
                    "facts": [{"kind": "limit", "expect": "확인할 수 없음"}],
                },
            ]
            d1_root = tdir / "dev1"
            d2_root = tdir / "dev2"

            # a2_ep20과 a2_ep25가 1·2위여도 Soup은 서로 다른 축(a2_ep20, a1)을 우선 선택해야 한다.
            for rid, ans1, ans2 in [
                ("v12_a2_ep20", "1,200백만원입니다.", "0.3%p 상승했습니다."),
                ("v12_a2_ep25", "1,200백만원입니다.", "0.3%p 상승했습니다."),
                ("v12_a1", "1,200백만원입니다.", "0.3% 상승했습니다."),
                (
                    "v12_bad",
                    "반복되는 매우 긴 오류가 계속 발생하고 있습니다.\n" * 4,
                    "<think>x</think>",
                ),
            ]:
                pdir = d1_root / rid
                pdir.mkdir(parents=True, exist_ok=True)
                preds = [
                    {
                        "question_id": 1,
                        "status": "ok",
                        "answer": ans1,
                        "finish_reason": "stop",
                        "elapsed_sec": 10.0,
                        "generated_tokens": 50,
                    },
                    {
                        "question_id": 2,
                        "status": "ok",
                        "answer": ans2,
                        "finish_reason": "stop",
                        "elapsed_sec": 12.0,
                        "generated_tokens": 60,
                    },
                ]
                (pdir / "predictions.jsonl").write_text(
                    "\n".join(json.dumps(x, ensure_ascii=False) for x in preds) + "\n",
                    encoding="utf-8",
                )

            d1_rank = r12.rank_split_candidates_proxy(
                runs_root=d1_root,
                candidate_ids=["v12_bad", "v12_a1", "v12_a2_ep25", "v12_a2_ep20"],
                key_items=key_d1,
            )
            self.assertEqual(d1_rank[-1]["run_id"], "v12_bad")
            self.assertEqual(d1_rank[-1]["repeat_loop_count"], 1)
            self.assertEqual(d1_rank[-1]["think_leak_count"], 1)

            soup_parents = r12.select_distinct_top_k(d1_rank, 2)
            self.assertEqual(len({r12.parent_arm_id(x) for x in soup_parents}), 2)
            self.assertIn("v12_a1", soup_parents)

            # Dev-2에서는 v12_a1이 더 잘 맞춰 종합 순위를 뒤집는지 검증한다.
            for rid, ans3 in [
                ("v12_a2_ep20", "확정 수치입니다."),
                ("v12_a1", "문서에 기재되어 있지 않아 확인할 수 없습니다."),
            ]:
                pdir = d2_root / rid
                pdir.mkdir(parents=True, exist_ok=True)
                preds = [
                    {
                        "question_id": 3,
                        "status": "ok",
                        "answer": ans3,
                        "finish_reason": "stop",
                        "elapsed_sec": 9.0,
                        "generated_tokens": 40,
                    }
                ]
                (pdir / "predictions.jsonl").write_text(
                    json.dumps(preds[0], ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )

            d2_rank = r12.rank_split_candidates_proxy(
                runs_root=d2_root,
                candidate_ids=["v12_a2_ep20", "v12_a1"],
                key_items=key_d2,
            )
            comp = r12.compute_composite_dev_rankings(
                dev1_rankings=d1_rank,
                dev2_rankings=d2_rank,
                dev1_weight=0.5,
                dev2_weight=0.5,
            )
            self.assertEqual(comp[0]["run_id"], "v12_a1")
            self.assertGreater(comp[0]["composite_score"], comp[1]["composite_score"])

        # RunPod 무인 백그라운드 런처 스크립트 구문 및 자동 정지 안전장치를 검증한다.
        launcher = PIPELINE_DIR / "runpod_v12_launcher.sh"
        self.assertTrue(launcher.is_file())
        sh_text = launcher.read_text(encoding="utf-8")
        self.assertIn("runpodctl stop pod", sh_text)
        self.assertIn("RUNPOD_POD_ID", sh_text)
        self.assertIn("trap 'stop_or_remove_pod $?' EXIT", sh_text)
        self.assertIn("HF_HOME=", sh_text)
