"""팀 합의 Post-Think(v14) 설정 로더, 2단계 프롬프트 경계 정합 및 추론 공용 모듈."""

from __future__ import annotations

import re
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from src.baseline import validate_run_manifest
from src.evaluation.constants import ROOT
from src.evaluation.io import load, require

POSTTHINK_CONFIG_PATH = ROOT / "configs/sft-postthink/v14.json"

MODE_POSTTHINK_B512G = "b512g"
MODE_P0_LOCK = "p0lock"
SUPPORTED_MODES = (MODE_POSTTHINK_B512G, MODE_P0_LOCK)

THINK_OPEN_TAG = "<think>\n"
THINK_CLOSE_TAG = "\n</think>\n\n"

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_RESIDUAL_THINK_TAG_RE = re.compile(r"</?think>")


def load_postthink_config(path: str | Path = POSTTHINK_CONFIG_PATH) -> dict[str, Any]:
    """팀 합의 Post-Think 설정 JSON을 읽고 필수 스키마를 검증해 반환한다."""
    cfg = load(Path(path))
    require(isinstance(cfg, dict), "Post-Think 설정은 JSON 객체여야 합니다.")
    for key in ("version", "run_id", "model", "revision", "adapter", "training", "inference"):
        require(key in cfg, f"Post-Think 설정에 필수 키가 없습니다: {key}")
    modes = cfg["inference"].get("modes")
    require(isinstance(modes, dict), "inference.modes는 객체여야 합니다.")
    for mode_name in SUPPORTED_MODES:
        require(mode_name in modes, f"inference.modes에 필수 모드가 없습니다: {mode_name}")
    return cfg


def resolve_mode_config(
    config: dict[str, Any] | None = None,
    mode: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """요청 모드(b512g 또는 p0lock)를 해석하고 해당 추론 설정을 반환한다."""
    cfg = load_postthink_config() if config is None else config
    resolved_mode = mode or str(cfg["inference"].get("default_mode", MODE_POSTTHINK_B512G))
    require(
        resolved_mode in SUPPORTED_MODES,
        f"지원하지 않는 Post-Think 추론 모드입니다: {resolved_mode} (허용: {SUPPORTED_MODES})",
    )
    return resolved_mode, dict(cfg["inference"]["modes"][resolved_mode])


def parse_thinking_response(raw_text: str) -> tuple[str, str, bool, bool]:
    """생성 원문에서 <think> 사고 구간과 최종 답변을 분리한다.

    반환값은 (think_text, answer_text, has_think_block, closed_cleanly) 튜플이다.
    닫힘 태그 없이 토큰 한도로 절단된 경우에는 전체 사고 텍스트를 보존하고
    answer_text는 빈 문자열로 반환한다.
    """
    text = raw_text or ""
    matched = _THINK_BLOCK_RE.search(text)
    if matched is not None:
        think_text = matched.group(1).strip()
        after = text[matched.end() :].strip()
        return think_text, after, True, True

    if "</think>" in text:
        before, after = text.split("</think>", 1)
        think_text = before.replace("<think>", "").strip()
        return think_text, after.strip(), True, True

    if "<think>" in text:
        _, after_open = text.split("<think>", 1)
        return after_open.strip(), "", True, False

    return "", text.strip(), False, False


def strip_think_tags(text: str) -> str:
    """최종 답변 문자열에서 잔여 <think>·</think> 태그와 여백을 제거한다."""
    return _RESIDUAL_THINK_TAG_RE.sub("", text or "").strip()


def has_think_tag_leak(text: str) -> bool:
    """최종 답변에 <think> 또는 </think> 태그가 누출되었는지 검사한다."""
    return bool(_RESIDUAL_THINK_TAG_RE.search(text or ""))


def format_stage2_think_prefix(
    think_text: str,
    *,
    open_tag: str = THINK_OPEN_TAG,
    close_tag: str = THINK_CLOSE_TAG,
) -> str:
    """Post-Think Stage-2 학습 경계(<think>\\n...\\n</think>\\n\\n)를 정확히 조립한다."""
    clean_think = strip_think_tags(think_text)
    if not clean_think:
        return f"{open_tag}{close_tag.lstrip()}"
    return f"{open_tag}{clean_think}{close_tag}"


def build_stage1_prompt(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
) -> str:
    """Base Stage-1 사고 생성을 위한 채팅 프롬프트(enable_thinking=True)를 구성한다."""
    return str(
        tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    )


def build_stage2_prompt(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    think_text: str,
    *,
    open_tag: str = THINK_OPEN_TAG,
    close_tag: str = THINK_CLOSE_TAG,
) -> str:
    """Stage-1 사고 본문을 </think>\\n\\n 경계와 함께 주입한 Stage-2 답변 프롬프트를 구성한다."""
    base_prompt = build_stage1_prompt(tokenizer, messages)
    clean_think = strip_think_tags(think_text)
    # 일부 최신 템플릿이 이미 <think>\n으로 끝나는 경우 중복 태그를 방지한다.
    if base_prompt.endswith(open_tag):
        suffix = f"{clean_think}{close_tag}" if clean_think else close_tag.lstrip()
        return base_prompt + suffix
    return base_prompt + format_stage2_think_prefix(
        clean_think,
        open_tag=open_tag,
        close_tag=close_tag,
    )


def build_p0lock_prompt(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
) -> str:
    """Strict P0 팀 Lock 호환 직답 프롬프트(enable_thinking=False)를 구성한다."""
    return str(
        tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )


def _extract_new_token_ids(
    generated_row: Any,
    prompt_length: int,
    eos_token_id: int | None,
) -> list[int]:
    """생성 시퀀스에서 프롬프트 이후 신규 토큰 ID만 잘라내고 첫 EOS까지 추출한다."""
    seq = generated_row.tolist() if hasattr(generated_row, "tolist") else list(generated_row)
    raw_new = seq[prompt_length:]
    result: list[int] = []
    for token_id in raw_new:
        tid = int(token_id)
        result.append(tid)
        if eos_token_id is not None and tid == eos_token_id:
            break
    return result


def _prepare_model_inputs(tokenizer: Any, prompt: str, device: Any) -> tuple[dict[str, Any], int]:
    """토크나이저 출력을 모델 입력 딕셔너리와 프롬프트 길이로 정리한다."""
    try:
        encoded = tokenizer(prompt, return_tensors="pt")
    except TypeError:
        encoded = tokenizer(prompt)
    if device is not None and hasattr(encoded, "to"):
        encoded = encoded.to(device)
    input_ids = encoded["input_ids"]
    if hasattr(input_ids, "shape"):
        prompt_len = int(input_ids.shape[-1])
    else:
        prompt_len = (
            len(input_ids[0]) if input_ids and isinstance(input_ids[0], list) else len(input_ids)
        )
    return dict(encoded), prompt_len


def _run_greedy_generate(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int,
    repetition_penalty: float,
    device: Any,
    stop_token_ids: Sequence[int] | None = None,
) -> tuple[str, list[int], str]:
    """단일 프롬프트에 대해 결정론적 greedy 생성을 실행하고 원문·토큰 ID·종료 사유를 반환한다."""
    inputs, prompt_len = _prepare_model_inputs(tokenizer, prompt, device)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id

    eos_arg: Any = eos_id
    if stop_token_ids:
        merged = [int(tid) for tid in stop_token_ids if tid is not None]
        if eos_id is not None and int(eos_id) not in merged:
            merged.append(int(eos_id))
        eos_arg = merged if len(merged) > 1 else (merged[0] if merged else eos_id)

    kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "repetition_penalty": float(repetition_penalty),
    }
    if pad_id is not None:
        kwargs["pad_token_id"] = int(pad_id)
    if eos_arg is not None:
        kwargs["eos_token_id"] = eos_arg

    sequences = model.generate(**inputs, **kwargs)
    first_row = sequences[0]
    new_ids = _extract_new_token_ids(
        first_row, prompt_len, int(eos_id) if eos_id is not None else None
    )
    decoded = str(tokenizer.decode(new_ids, skip_special_tokens=True))

    stop_set = {int(tid) for tid in (stop_token_ids or ()) if tid is not None}
    if eos_id is not None:
        stop_set.add(int(eos_id))
    hit_stop = bool(new_ids) and new_ids[-1] in stop_set
    finish_reason = "length" if len(new_ids) >= int(max_new_tokens) and not hit_stop else "stop"
    return decoded, new_ids, finish_reason


def _resolve_think_end_token_id(tokenizer: Any) -> int | None:
    """토크나이저 어휘에 단일 </think> 토큰이 존재하면 그 ID를 반환한다."""
    if not hasattr(tokenizer, "convert_tokens_to_ids"):
        return None
    tid = tokenizer.convert_tokens_to_ids("</think>")
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if isinstance(tid, int) and tid >= 0 and tid != unk_id:
        return tid
    return None


def generate_postthink_answer(
    model: Any,
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    mode: str | None = None,
    config: dict[str, Any] | None = None,
    precomputed_think: str | None = None,
    device: Any = None,
) -> dict[str, Any]:
    """팀 합의 Post-Think(b512g) 또는 Strict P0 Lock(p0lock) 모드로 답변을 생성한다.

    b512g 모드에서는 model.disable_adapter()가 제공될 경우 Stage-1 <think> 생성 동안
    어댑터를 비활성화하여 Base 모델의 안정적인 사고를 추출한 뒤, </think>\\n\\n 경계를
    정확히 맞춰 LoRA 어댑터로 Stage-2 최종 답변만 생성한다.
    """
    resolved_mode, mode_cfg = resolve_mode_config(config=config, mode=mode)
    rep_pen = float(mode_cfg.get("repetition_penalty", 1.0))

    if resolved_mode == MODE_P0_LOCK:
        prompt = build_p0lock_prompt(tokenizer, messages)
        max_new = int(mode_cfg.get("max_new_tokens", 1024))
        raw_out, out_ids, finish = _run_greedy_generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=max_new,
            repetition_penalty=rep_pen,
            device=device,
        )
        leak = has_think_tag_leak(raw_out)
        answer = strip_think_tags(raw_out)
        return {
            "mode": resolved_mode,
            "answer": answer,
            "think_text": "",
            "generated_tokens": len(out_ids),
            "think_tokens": 0,
            "answer_tokens": len(out_ids),
            "max_new_tokens": max_new,
            "finish_reason": finish,
            "budget_forced": False,
            "think_leak": leak,
        }

    # 2단계 Post-Think (b512g): Stage-1 Base <think> 추출 -> Stage-2 어댑터 답변 생성
    open_tag = str(mode_cfg.get("think_open_tag", THINK_OPEN_TAG))
    close_tag = str(mode_cfg.get("think_close_tag", THINK_CLOSE_TAG))
    think_budget = int(mode_cfg.get("think_budget", 512))
    answer_budget = int(mode_cfg.get("max_answer_tokens", 768))
    disable_adapter_for_s1 = bool(mode_cfg.get("stage1_disable_adapter", True))

    think_tokens = 0
    budget_forced = False
    if precomputed_think is not None:
        think_text = strip_think_tags(precomputed_think)
    else:
        s1_prompt = build_stage1_prompt(tokenizer, messages)
        think_end_id = _resolve_think_end_token_id(tokenizer)
        stop_ids = [think_end_id] if think_end_id is not None else None
        s1_ctx = (
            model.disable_adapter()
            if disable_adapter_for_s1 and hasattr(model, "disable_adapter")
            else nullcontext()
        )
        with s1_ctx:
            s1_raw, s1_ids, s1_finish = _run_greedy_generate(
                model,
                tokenizer,
                s1_prompt,
                max_new_tokens=think_budget,
                repetition_penalty=rep_pen,
                device=device,
                stop_token_ids=stop_ids,
            )
        think_tokens = len(s1_ids)
        parsed_think, _, has_block, closed = parse_thinking_response(s1_raw)
        think_text = parsed_think if has_block else strip_think_tags(s1_raw)
        budget_forced = (s1_finish == "length") or (has_block and not closed)

    s2_prompt = build_stage2_prompt(
        tokenizer,
        messages,
        think_text,
        open_tag=open_tag,
        close_tag=close_tag,
    )
    s2_raw, s2_ids, s2_finish = _run_greedy_generate(
        model,
        tokenizer,
        s2_prompt,
        max_new_tokens=answer_budget,
        repetition_penalty=rep_pen,
        device=device,
    )
    leak = has_think_tag_leak(s2_raw)
    answer = strip_think_tags(s2_raw)
    return {
        "mode": resolved_mode,
        "answer": answer,
        "think_text": think_text,
        "generated_tokens": think_tokens + len(s2_ids),
        "think_tokens": think_tokens,
        "answer_tokens": len(s2_ids),
        "max_new_tokens": think_budget + answer_budget,
        "finish_reason": s2_finish,
        "budget_forced": budget_forced,
        "think_leak": leak,
    }


def build_postthink_run_manifest(
    *,
    train_ids: Sequence[int],
    dev_ids: Sequence[int],
    run_id: str | None = None,
    adapter_path: str | None = None,
    mode: str | None = None,
    config: dict[str, Any] | None = None,
    leakage_checked: bool = True,
) -> dict[str, Any]:
    """docs/architecture.md 규약에 부합하는 Post-Think 실행 매니페스트를 생성·검증한다."""
    cfg = load_postthink_config() if config is None else config
    resolved_mode, mode_cfg = resolve_mode_config(config=cfg, mode=mode)
    generation: dict[str, Any] = {
        "mode": resolved_mode,
        "thinking": bool(mode_cfg["thinking"]),
        "do_sample": bool(mode_cfg["do_sample"]),
        "temperature": mode_cfg["temperature"],
        "repetition_penalty": mode_cfg["repetition_penalty"],
    }
    if resolved_mode == MODE_POSTTHINK_B512G:
        generation["stage1_disable_adapter"] = bool(mode_cfg["stage1_disable_adapter"])
        generation["think_budget"] = int(mode_cfg["think_budget"])
        generation["max_answer_tokens"] = int(mode_cfg["max_answer_tokens"])
        generation["max_new_tokens"] = int(mode_cfg["think_budget"]) + int(
            mode_cfg["max_answer_tokens"]
        )
    else:
        generation["max_new_tokens"] = int(mode_cfg["max_new_tokens"])

    resolved_adapter = (
        adapter_path
        or cfg["adapter"].get("hf_repo_id")
        or cfg["adapter"].get("local_path")
        or "adapter/"
    )
    manifest = {
        "run_id": run_id or str(cfg["run_id"]),
        "base_model": str(cfg["model"]),
        "revision": str(cfg["revision"]),
        "adapter_path": str(resolved_adapter),
        "prompt_id": str(cfg["inference"].get("prompt_id", "P0")),
        "generation": generation,
        "train_ids": [int(qid) for qid in train_ids],
        "dev_ids": [int(qid) for qid in dev_ids],
        "leakage_checked": bool(leakage_checked),
    }
    validate_run_manifest(manifest)
    return manifest
