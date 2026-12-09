"""팀 합의 Post-Think(v14) 공용 설정 및 2단계 추론 모듈 단위 테스트."""

from __future__ import annotations

import json
import unittest
from contextlib import contextmanager

from src.baseline import load_baseline, validate_run_manifest
from src.evaluation.constants import ROOT
from src.postthink import (
    MODE_P0_LOCK,
    MODE_POSTTHINK_B512G,
    build_p0lock_prompt,
    build_postthink_run_manifest,
    build_stage2_prompt,
    format_stage2_think_prefix,
    generate_postthink_answer,
    load_postthink_config,
    parse_thinking_response,
    resolve_mode_config,
)


class _FakeTokenizer:
    """실제 LLM 없이 Post-Think 2단계 프롬프트와 토큰 경계를 검증하는 모의 토크나이저."""

    def __init__(self, *, ends_with_think_open: bool = False):
        self.eos_token_id = 99
        self.pad_token_id = 0
        self.unk_token_id = 1
        self._ends_with_think_open = ends_with_think_open
        self._id_to_text: dict[int, str] = {99: ""}
        self._next_id = 10

    def register_response(self, text: str) -> list[int]:
        """모의 생성 문자열을 단일 토큰 ID 목록으로 등록한다."""
        tid = self._next_id
        self._next_id += 1
        self._id_to_text[tid] = text
        return [tid, self.eos_token_id]

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        body = "|".join(f"{m['role']}:{m['content']}" for m in messages)
        suffix = "<|im_start|>assistant\n"
        if enable_thinking and self._ends_with_think_open:
            suffix += "<think>\n"
        return f"[think={enable_thinking}]{body}{suffix}"

    def convert_tokens_to_ids(self, token: str) -> int:
        if token == "</think>":
            return 88
        return self.unk_token_id

    def __call__(self, prompt: str, return_tensors: str | None = None):
        # 프롬프트 길이를 문자 수 기반 고정 길이 토큰 시퀀스로 단순 모사한다.
        tokens = list(range(2, 2 + max(1, len(prompt) // 10)))
        return {"input_ids": [tokens], "prompt_text": prompt}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return "".join(self._id_to_text.get(int(tid), "") for tid in token_ids)


class _FakeDualModel:
    """Stage-1 disable_adapter 호출 여부와 프롬프트 경계를 기록하는 모의 모델."""

    def __init__(self, responses: list[list[int]]):
        self._responses = list(responses)
        self.adapter_enabled = True
        self.calls: list[dict[str, object]] = []

    @contextmanager
    def disable_adapter(self):
        prev = self.adapter_enabled
        self.adapter_enabled = False
        try:
            yield
        finally:
            self.adapter_enabled = prev

    def generate(self, *, input_ids, prompt_text="", **kwargs):
        self.calls.append(
            {
                "adapter_enabled": self.adapter_enabled,
                "prompt_text": prompt_text,
                "max_new_tokens": kwargs.get("max_new_tokens"),
                "do_sample": kwargs.get("do_sample"),
                "eos_token_id": kwargs.get("eos_token_id"),
            }
        )
        gen = self._responses.pop(0)
        return [list(input_ids[0]) + list(gen)]


class PostThinkConfigAndModuleTest(unittest.TestCase):
    def test_v14_config_respects_team_locks_and_preserves_v1_baseline(self):
        """v14 Post-Think 공용 설정이 팀 Lock(r<=16, batch=1, greedy)과 기준선 호환을 준수해야 한다."""
        base_cfg = load_baseline()
        cfg = load_postthink_config()

        self.assertEqual(base_cfg["prompt_id"], "P0")
        self.assertEqual(base_cfg["generation"]["thinking"], False)
        self.assertEqual(cfg["run_id"], "v14_a1_postthink_dual")
        self.assertEqual(cfg["model"], base_cfg["model"])
        self.assertEqual(cfg["revision"], base_cfg["revision"])
        self.assertEqual(cfg["adapter"]["hf_repo_id"], "aicampusLLM/team03")
        self.assertEqual(len(cfg["adapter"]["hf_revision"]), 40)
        self.assertEqual(len(cfg["adapter"]["adapter_sha256"]), 64)
        self.assertLessEqual(cfg["adapter"]["r"], 16)
        self.assertEqual(cfg["training"]["per_device_train_batch_size"], 1)
        self.assertEqual(cfg["training"]["think_mask_label"], -100)
        self.assertTrue(cfg["training"]["dataset"]["leakage_checked"])

        train_ids_path = ROOT / cfg["training"]["dataset"]["train_ids_path"]
        self.assertTrue(train_ids_path.is_file(), "v14 학습 ID 격리 파일이 필요합니다.")
        train_ids = json.loads(train_ids_path.read_text(encoding="utf-8"))
        self.assertEqual(len(train_ids), cfg["training"]["dataset"]["total_examples"])
        self.assertEqual(train_ids, sorted(set(train_ids)))
        test_ids = set(
            json.loads((ROOT / "configs/evaluation/v1/sets/test.json").read_text(encoding="utf-8"))
        )
        cal_ids = set(
            json.loads(
                (ROOT / "configs/evaluation/v1/sets/calibration.json").read_text(encoding="utf-8")
            )
        )
        self.assertTrue(set(train_ids).isdisjoint(test_ids))
        self.assertTrue(set(train_ids).isdisjoint(cal_ids))

        b_mode, b_cfg = resolve_mode_config(cfg, MODE_POSTTHINK_B512G)
        p_mode, p_cfg = resolve_mode_config(cfg, MODE_P0_LOCK)
        self.assertEqual(b_mode, "b512g")
        self.assertTrue(b_cfg["thinking"])
        self.assertTrue(b_cfg["stage1_disable_adapter"])
        self.assertFalse(b_cfg["do_sample"])
        self.assertEqual(b_cfg["think_budget"], 512)
        self.assertEqual(b_cfg["think_close_tag"], "\n</think>\n\n")

        self.assertEqual(p_mode, "p0lock")
        self.assertFalse(p_cfg["thinking"])
        self.assertFalse(p_cfg["do_sample"])
        self.assertEqual(p_cfg["max_new_tokens"], 1024)

    def test_parse_thinking_response_and_stage2_boundary(self):
        """<think> 닫힘/미닫힘 분리와 Stage-2 </think>\\n\\n 경계 주입을 정확히 처리해야 한다."""
        think, ans, has_blk, closed = parse_thinking_response(
            "<think>\n매출 100억, 전년 80억 -> +25%\n</think>\n\n매출은 100억원입니다."
        )
        self.assertEqual(think, "매출 100억, 전년 80억 -> +25%")
        self.assertEqual(ans, "매출은 100억원입니다.")
        self.assertTrue(has_blk)
        self.assertTrue(closed)

        think2, ans2, has_blk2, closed2 = parse_thinking_response("<think>\n토큰 한도로 잘린 사고")
        self.assertEqual(think2, "토큰 한도로 잘린 사고")
        self.assertEqual(ans2, "")
        self.assertTrue(has_blk2)
        self.assertFalse(closed2)

        prefix = format_stage2_think_prefix("핵심 계산 확인")
        self.assertEqual(prefix, "<think>\n핵심 계산 확인\n</think>\n\n")

        # 채팅 템플릿이 이미 <think>\n으로 끝나는 경우 중복 태그가 삽입되지 않아야 한다.
        tok_dup = _FakeTokenizer(ends_with_think_open=True)
        msgs = [{"role": "user", "content": "질문"}]
        s2_prompt = build_stage2_prompt(tok_dup, msgs, "사고 내용")
        self.assertEqual(s2_prompt.count("<think>\n"), 1)
        self.assertTrue(s2_prompt.endswith("<think>\n사고 내용\n</think>\n\n"))

    def test_generate_postthink_b512g_disables_adapter_for_stage1_only(self):
        """b512g 모드는 Stage-1 Base <think>에만 어댑터를 끄고 Stage-2는 어댑터로 답해야 한다."""
        tok = _FakeTokenizer()
        s1_ids = tok.register_response("<think>\n연결 매출 120억원 확인\n</think>")
        s2_ids = tok.register_response("연결 매출액은 120억원입니다.")
        model = _FakeDualModel([s1_ids, s2_ids])
        msgs = [
            {"role": "system", "content": "P0"},
            {"role": "user", "content": "연결 매출액은?"},
        ]

        out = generate_postthink_answer(model, tok, msgs, mode=MODE_POSTTHINK_B512G)
        self.assertEqual(len(model.calls), 2)
        self.assertFalse(model.calls[0]["adapter_enabled"])
        self.assertTrue(model.calls[1]["adapter_enabled"])
        self.assertEqual(model.calls[0]["max_new_tokens"], 512)
        self.assertEqual(model.calls[1]["max_new_tokens"], 768)
        self.assertFalse(model.calls[0]["do_sample"])
        self.assertFalse(model.calls[1]["do_sample"])
        self.assertIn(
            "<think>\n연결 매출 120억원 확인\n</think>\n\n", str(model.calls[1]["prompt_text"])
        )
        self.assertEqual(out["answer"], "연결 매출액은 120억원입니다.")
        self.assertEqual(out["think_text"], "연결 매출 120억원 확인")
        self.assertFalse(out["think_leak"])
        self.assertEqual(out["finish_reason"], "stop")

    def test_generate_p0lock_runs_single_stage_nothink_and_manifest_validates(self):
        """p0lock 모드는 단일 비사고 greedy로 실행되며 생성된 매니페스트는 공식 검증을 통과해야 한다."""
        tok = _FakeTokenizer()
        p0_ids = tok.register_response("당기순이익은 50억원입니다.")
        model = _FakeDualModel([p0_ids])
        msgs = [{"role": "user", "content": "당기순이익은?"}]

        p0_prompt = build_p0lock_prompt(tok, msgs)
        self.assertIn("[think=False]", p0_prompt)

        out = generate_postthink_answer(model, tok, msgs, mode=MODE_P0_LOCK)
        self.assertEqual(len(model.calls), 1)
        self.assertTrue(model.calls[0]["adapter_enabled"])
        self.assertEqual(model.calls[0]["max_new_tokens"], 1024)
        self.assertEqual(out["think_tokens"], 0)
        self.assertEqual(out["answer"], "당기순이익은 50억원입니다.")
        self.assertFalse(out["think_leak"])

        manifest = build_postthink_run_manifest(train_ids=[1, 2, 3], dev_ids=[4, 5])
        validate_run_manifest(manifest)
        self.assertEqual(manifest["run_id"], "v14_a1_postthink_dual")
        self.assertEqual(manifest["adapter_path"], "aicampusLLM/team03")
        self.assertEqual(manifest["generation"]["mode"], MODE_POSTTHINK_B512G)
        self.assertTrue(manifest["generation"]["stage1_disable_adapter"])


if __name__ == "__main__":
    unittest.main()
