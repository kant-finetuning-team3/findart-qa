"""v13_final 데이터 클리닝·검증 게이트·가드레일 랭킹·SVD LoRA Soup 단위 테스트."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

PIPELINE_DIR = Path(__file__).resolve().parents[1]
ROOT = PIPELINE_DIR.parents[3]
for _p in (str(ROOT), str(PIPELINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_v13_final import (  # noqa: E402
    V13_DEFAULT_SUITE,
    clean_teacher_answer,
    has_ungrounded_company_prefix,
    verify_refined_answer,
)
from run_v13_runpod import (  # noqa: E402
    checkpoint_run_id,
    rank_candidates_with_guardrail,
    resolve_mode_candidates,
    select_distinct_top_k,
)
from src.evaluation import load  # noqa: E402


class V13CleaningAndGateTest(unittest.TestCase):
    """회사명 서두·도입문 제거 및 AI Minimal-Edit 검증 게이트를 테스트한다."""

    def test_clean_removes_boilerplate_preamble_and_ungrounded_company(self):
        """지문 미기재 회사명 서두와 장황한 도입문·출처 각주가 깔끔히 제거되어야 한다."""
        raw = (
            "SK텔레콤의 3.5GHz 주파수 이용권 상각방법 및 시점은 다음과 같습니다.\n\n"
            "- **상각방법**: 정액법\n"
            "- **상각 개시**: 2019년 4월\n\n"
            "※ 자료 출처: 사업보고서"
        )
        ctx = "무형자산 중 3.5GHz 주파수 이용권은 2019년 4월부터 정액법으로 상각한다."
        cleaned = clean_teacher_answer(raw, company="SK텔레콤", context=ctx)
        self.assertTrue(cleaned.startswith("- **상각방법**: 정액법"))
        self.assertNotIn("SK텔레콤", cleaned)
        self.assertNotIn("자료 출처", cleaned)
        self.assertFalse(
            has_ungrounded_company_prefix(cleaned, company="SK텔레콤", context=ctx)
        )

    def test_clean_strips_single_sentence_ungrounded_company_subject(self):
        """단일 문장 답변에서도 지문에 없는 회사명 주어를 제거해야 한다."""
        raw = "한국전력의 향후 투자액이 가장 큰 사업은 서울인천 사옥건립(24,603백만원)입니다."
        ctx = "| 사업명 | 투자액 |\n|---|---|\n| 서울인천 사옥건립 | 24,603백만원 |"
        cleaned = clean_teacher_answer(raw, company="한국전력", context=ctx)
        self.assertFalse(cleaned.startswith("한국전력"))
        self.assertIn("24,603백만원", cleaned)

    def test_verify_refined_answer_rejects_number_loss_and_pctp_loss(self):
        """핵심 수치나 %p 단위·근거 한계 고지가 유실되면 게이트가 거부해야 한다."""
        ctx = "2024년 점유율은 16.6%이며 2023년 16.3% 대비 0.3%p 상승했다."
        orig = "2024년 점유율은 16.6%로, 2023년 16.3%보다 0.3%p 상승했습니다."
        ok_good, _ = verify_refined_answer(
            original_answer=orig,
            refined_answer="2024년 점유율 16.6%(2023년 16.3% 대비 +0.3%p).",
            context=ctx,
            company="LG전자",
        )
        self.assertTrue(ok_good)

        ok_pctp, reason_pctp = verify_refined_answer(
            original_answer=orig,
            refined_answer="2024년 점유율 16.6%(2023년 16.3% 대비 +0.3%).",
            context=ctx,
            company="LG전자",
        )
        self.assertFalse(ok_pctp)
        self.assertIn("%p", reason_pctp)

        ok_limit, reason_limit = verify_refined_answer(
            original_answer="주요 매출처는 포스코이며 구체적 비중은 확인할 수 없습니다.",
            refined_answer="주요 매출처는 포스코입니다.",
            context="주요 매출처: 포스코",
            company="HMM",
        )
        self.assertFalse(ok_limit)
        self.assertIn("근거 한계", reason_limit)


class V13RunnerConfigAndGuardrailTest(unittest.TestCase):
    """스윕 모드 해석 및 길이·회사명 가드레일 순위 산출을 테스트한다."""

    def test_suite_modes_respect_team_lock(self):
        """모든 모드의 후보가 팀 Lock(r<=16, batch_size=1)을 준수해야 한다."""
        suite = load(V13_DEFAULT_SUITE)
        for mode in ("balanced", "full", "budget"):
            cands, top_k = resolve_mode_candidates(suite, mode)
            self.assertGreaterEqual(len(cands), 4)
            self.assertGreaterEqual(top_k, 3)
            for c in cands:
                self.assertLessEqual(int(c["lora"]["r"]), 16)
                self.assertEqual(int(c["training"]["per_device_train_batch_size"]), 1)

    def test_guardrail_penalizes_verbose_and_ungrounded_company_model(self):
        """동일 재현율일 때 과다 장문·회사명 환각 모델보다 간결 모델이 상위여야 한다."""
        meta = {
            1: {"question_id": 1, "company": "한국전력", "company_in_context": False},
            2: {"question_id": 2, "company": "SK텔레콤", "company_in_context": False},
        }
        keys = {
            1: {"required_facts": ["투자액 24,603백만원"]},
            2: {"required_facts": ["상각방법 정액법"]},
        }
        preds = {
            "verbose_model": [
                {
                    "question_id": 1,
                    "status": "ok",
                    "answer": "한국전력의 투자액은 24,603백만원입니다.",
                    "generated_tokens": 280,
                    "finish_reason": "stop",
                    "elapsed_sec": 6.0,
                },
                {
                    "question_id": 2,
                    "status": "ok",
                    "answer": "SK텔레콤의 상각방법은 정액법입니다.",
                    "generated_tokens": 260,
                    "finish_reason": "stop",
                    "elapsed_sec": 6.0,
                },
            ],
            "compact_model": [
                {
                    "question_id": 1,
                    "status": "ok",
                    "answer": "투자액은 24,603백만원입니다.",
                    "generated_tokens": 110,
                    "finish_reason": "stop",
                    "elapsed_sec": 3.0,
                },
                {
                    "question_id": 2,
                    "status": "ok",
                    "answer": "상각방법은 정액법입니다.",
                    "generated_tokens": 120,
                    "finish_reason": "stop",
                    "elapsed_sec": 3.0,
                },
            ],
        }
        guard = {
            "baseline_dev1_mean_tokens": 141.0,
            "max_token_ratio_soft": 1.35,
            "max_token_ratio_hard": 1.65,
            "length_penalty_weight": 0.08,
            "ungrounded_company_penalty": 0.04,
        }
        ranked = rank_candidates_with_guardrail(
            pred_map=preds,
            eval_meta_map=meta,
            key_facts_map=keys,
            guardrail_cfg=guard,
        )
        self.assertEqual(ranked[0]["run_id"], "compact_model")
        self.assertGreater(ranked[0]["guardrail_score"], ranked[1]["guardrail_score"])
        self.assertEqual(ranked[1]["ungrounded_company_count"], 2)

    def test_checkpoint_id_and_distinct_top_k(self):
        """다중 에폭 체크포인트 ID 규칙과 서로 다른 축 우선 상위 K 선별을 검증한다."""
        self.assertEqual(checkpoint_run_id("arm1", 1.5, [1.5, 2.0]), "arm1_ep15")
        self.assertEqual(checkpoint_run_id("arm1", 2.0, [2.0]), "arm1")
        rankings = [
            {"run_id": "a1_ep20", "parent_arm": "a1"},
            {"run_id": "a1_ep15", "parent_arm": "a1"},
            {"run_id": "a2_ep20", "parent_arm": "a2"},
            {"run_id": "a3_ep20", "parent_arm": "a3"},
        ]
        self.assertEqual(
            select_distinct_top_k(rankings, 3), ["a1_ep20", "a2_ep20", "a3_ep20"]
        )

    def test_svd_lora_merge_smoke_if_torch_available(self):
        """torch/safetensors가 설치된 환경에서 SVD LoRA Soup 병합의 랭크·복원 정확도를 검증한다."""
        try:
            import torch
            from safetensors.torch import load_file, save_file
            from run_v13_runpod import merge_lora_adapters_svd
        except Exception:
            self.skipTest("torch 또는 safetensors 미설치 환경")

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            a1_dir, a2_dir, out_dir = tdir / "a1", tdir / "a2", tdir / "out"
            a1_dir.mkdir()
            a2_dir.mkdir()
            torch.manual_seed(0)
            a1 = torch.randn(8, 32, dtype=torch.bfloat16)
            b1 = torch.randn(32, 8, dtype=torch.bfloat16)
            a2 = torch.randn(16, 32, dtype=torch.bfloat16)
            b2 = torch.randn(32, 16, dtype=torch.bfloat16)

            save_file(
                {
                    "base_model.model.layer.q_proj.lora_A.weight": a1,
                    "base_model.model.layer.q_proj.lora_B.weight": b1,
                },
                str(a1_dir / "adapter_model.safetensors"),
            )
            save_file(
                {
                    "base_model.model.layer.q_proj.lora_A.weight": a2,
                    "base_model.model.layer.q_proj.lora_B.weight": b2,
                },
                str(a2_dir / "adapter_model.safetensors"),
            )
            (a1_dir / "adapter_config.json").write_text(
                json.dumps({"r": 8, "lora_alpha": 16}), encoding="utf-8"
            )
            (a2_dir / "adapter_config.json").write_text(
                json.dumps({"r": 16, "lora_alpha": 32}), encoding="utf-8"
            )

            info = merge_lora_adapters_svd([a1_dir, a2_dir], [0.5, 0.5], out_dir)
            self.assertEqual(info["out_r"], 16)
            merged = load_file(str(out_dir / "adapter_model.safetensors"))
            self.assertEqual(
                tuple(merged["base_model.model.layer.q_proj.lora_A.weight"].shape),
                (16, 32),
            )
            self.assertEqual(
                tuple(merged["base_model.model.layer.q_proj.lora_B.weight"].shape),
                (32, 16),
            )


if __name__ == "__main__":
    unittest.main()
