"""복수 LoRA 어댑터를 유효 델타 행렬 기반 QR-SVD로 병합하고 greedy Dev 평가를 수행한다."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT = PIPELINE_DIR.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import load_baseline, validate_run_manifest  # noqa: E402
from src.evaluation import load, require, rows, save_new  # noqa: E402


def compute_weighted_delta_pure(
    sources: list[dict[str, Any]],
) -> list[list[float]]:
    """외부 수치 라이브러리 없이 소형 행렬의 가중 LoRA 유효 델타(Σ w·(α/r)·B@A)를 계산한다."""
    require(bool(sources), "병합할 LoRA 소스가 비어 있습니다.")
    out_dim = len(sources[0]["B"])
    in_dim = len(sources[0]["A"][0])
    delta = [[0.0] * in_dim for _ in range(out_dim)]
    for src in sources:
        weight = float(src["weight"])
        r = int(src["r"])
        alpha = float(src["lora_alpha"])
        require(r > 0, f"유효하지 않은 LoRA r 값입니다: {r}")
        scale = weight * (alpha / r)
        b_mat = src["B"]
        a_mat = src["A"]
        require(
            len(b_mat) == out_dim and len(a_mat) == r and len(a_mat[0]) == in_dim,
            "소스 LoRA 행렬 차원이 일치하지 않습니다.",
        )
        for i in range(out_dim):
            for k in range(r):
                b_ik = b_mat[i][k] * scale
                if b_ik == 0.0:
                    continue
                row_k = a_mat[k]
                row_out = delta[i]
                for j in range(in_dim):
                    row_out[j] += b_ik * row_k[j]
    return delta


def svd_merge_lora_pair_torch(
    sources: list[dict[str, Any]],
    *,
    target_r: int,
    target_alpha: float,
) -> tuple[Any, Any]:
    """QR 가속 저랭크 SVD로 복수 LoRA(A, B)를 정확한 목표 랭크/알파의 단일 (A, B)로 투영한다."""
    import torch

    require(bool(sources), "병합할 LoRA 소스가 비어 있습니다.")
    require(
        target_r > 0 and target_alpha > 0, "target_r과 target_alpha는 양수여야 합니다."
    )

    # ΔW = Σ (w_i * alpha_i / r_i) * B_i @ A_i = B_cat @ A_cat 형태로 결합한다.
    b_parts = []
    a_parts = []
    for src in sources:
        scale = float(src["weight"]) * (float(src["lora_alpha"]) / float(src["r"]))
        b_t = src["B"].to(dtype=torch.float32) * scale
        a_t = src["A"].to(dtype=torch.float32)
        b_parts.append(b_t)
        a_parts.append(a_t)

    b_cat = torch.cat(b_parts, dim=1)
    a_cat = torch.cat(a_parts, dim=0)

    # 대형 행렬 직접 SVD 대신 얇은 QR 분해 후 소형 코어 행렬(k*r × k*r)에만 SVD를 적용한다.
    q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_cat.T, mode="reduced")
    core = r_b @ r_a.T
    u_mat, s_vals, vh_mat = torch.linalg.svd(core, full_matrices=False)

    rank = min(int(target_r), s_vals.shape[0])
    target_scale = float(target_alpha) / float(target_r)
    sqrt_s = torch.sqrt(torch.clamp(s_vals[:rank], min=0.0))

    b_core = (q_b @ u_mat[:, :rank]) * sqrt_s.unsqueeze(0) / target_scale
    a_core = sqrt_s.unsqueeze(1) * (vh_mat[:rank, :] @ q_a.T)

    if rank < target_r:
        pad = target_r - rank
        b_core = torch.cat(
            [
                b_core,
                torch.zeros(
                    (b_core.shape[0], pad), dtype=b_core.dtype, device=b_core.device
                ),
            ],
            dim=1,
        )
        a_core = torch.cat(
            [
                a_core,
                torch.zeros(
                    (pad, a_core.shape[1]), dtype=a_core.dtype, device=a_core.device
                ),
            ],
            dim=0,
        )
    return a_core.contiguous(), b_core.contiguous()


def resolve_source_adapter_dir(
    src: dict[str, Any], *, drive_root: Path | None = None
) -> Path:
    """소스 어댑터 경로를 로컬 우선, 없으면 Google Drive 경로에서 탐색한다."""
    candidates: list[Path] = []
    if src.get("path"):
        p = Path(src["path"])
        candidates.append(p if p.is_absolute() else (ROOT / p))
    if src.get("local_rel"):
        candidates.append(ROOT / src["local_rel"])
    if src.get("drive_rel"):
        d_root = drive_root or Path("/content/drive/MyDrive")
        rel = src["drive_rel"]
        candidates.append(d_root / rel)
        if not rel.startswith("findart-qa/"):
            candidates.append(d_root / "findart-qa/data/experiments/u_10o0o" / rel)
        elif "/u_10o0o/" in rel:
            candidates.append(d_root / rel.split("/u_10o0o/", 1)[1])
    for cand in candidates:
        if (cand / "adapter_model.safetensors").is_file() and (
            cand / "adapter_config.json"
        ).is_file():
            return cand
    raise FileNotFoundError(
        f"어댑터 '{src.get('name')}'를 찾을 수 없습니다. 탐색 경로: {[str(c) for c in candidates]}"
    )


def merge_lora_adapters_on_disk(
    cfg: dict[str, Any],
    out_adapter_dir: Path,
    *,
    drive_root: Path | None = None,
) -> dict[str, Any]:
    """설정된 복수 어댑터를 SVD 병합하여 단일 표준 PEFT 어댑터 디렉터리로 저장한다."""
    import torch
    from safetensors.torch import load_file, save_file

    merge_cfg = cfg["merge"]
    target_r = int(merge_cfg["target_r"])
    target_alpha = int(merge_cfg["target_alpha"])
    require(target_r <= 16, f"팀 락 위반: 병합 결과 r={target_r} > 16")

    resolved_sources: list[dict[str, Any]] = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for src in merge_cfg["sources"]:
        ad_dir = resolve_source_adapter_dir(src, drive_root=drive_root)
        ad_cfg = load(ad_dir / "adapter_config.json")
        state = load_file(str(ad_dir / "adapter_model.safetensors"), device=device)
        resolved_sources.append(
            {
                "name": src["name"],
                "weight": float(src["weight"]),
                "dir": ad_dir,
                "r": int(ad_cfg["r"]),
                "lora_alpha": float(ad_cfg["lora_alpha"]),
                "adapter_cfg": ad_cfg,
                "state": state,
            }
        )

    # 모든 어댑터가 동일한 LoRA 모듈 키 집합을 갖는지 검증한다.
    base_keys = set(resolved_sources[0]["state"].keys())
    for item in resolved_sources[1:]:
        require(
            set(item["state"].keys()) == base_keys,
            f"어댑터 '{item['name']}'의 LoRA 키 집합이 기준 어댑터와 다릅니다.",
        )

    a_keys = sorted(k for k in base_keys if k.endswith(".lora_A.weight"))
    require(bool(a_keys), "병합 대상 .lora_A.weight 키를 찾지 못했습니다.")

    merged_state: dict[str, Any] = {}
    for a_key in a_keys:
        b_key = a_key.replace(".lora_A.weight", ".lora_B.weight")
        require(b_key in base_keys, f"대응되는 lora_B 키가 없습니다: {b_key}")
        layer_sources = [
            {
                "weight": item["weight"],
                "r": item["r"],
                "lora_alpha": item["lora_alpha"],
                "A": item["state"][a_key],
                "B": item["state"][b_key],
            }
            for item in resolved_sources
        ]
        a_new, b_new = svd_merge_lora_pair_torch(
            layer_sources, target_r=target_r, target_alpha=target_alpha
        )
        merged_state[a_key] = a_new.to(device="cpu", dtype=torch.float32)
        merged_state[b_key] = b_new.to(device="cpu", dtype=torch.float32)

    out_adapter_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged_state, str(out_adapter_dir / "adapter_model.safetensors"))

    # 기준 어댑터의 토크나이저 및 설정 파일을 복사하고 r/lora_alpha를 병합 값으로 갱신한다.
    primary_dir = resolved_sources[0]["dir"]
    merged_cfg = dict(resolved_sources[0]["adapter_cfg"])
    merged_cfg["r"] = target_r
    merged_cfg["lora_alpha"] = target_alpha
    (out_adapter_dir / "adapter_config.json").write_text(
        json.dumps(merged_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for aux_name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "README.md",
    ):
        aux_src = primary_dir / aux_name
        if aux_src.is_file():
            shutil.copy2(aux_src, out_adapter_dir / aux_name)

    return {
        "method": merge_cfg.get("method", "svd_delta"),
        "target_r": target_r,
        "target_alpha": target_alpha,
        "layers_merged": len(a_keys),
        "sources": [
            {
                "name": item["name"],
                "weight": item["weight"],
                "r": item["r"],
                "lora_alpha": item["lora_alpha"],
                "dir": str(item["dir"]),
            }
            for item in resolved_sources
        ],
    }


def run_merge_and_eval(
    cfg: dict[str, Any],
    dev_jsonl: Path,
    out_dir: Path,
    *,
    drive_root: Path | None = None,
    drive_backup_dir: Path | None = None,
) -> dict[str, Any]:
    """SVD 병합 어댑터를 생성하고 베이스 모델에 적재해 greedy Dev 평가를 실행한다."""
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from unsloth import FastLanguageModel

    baseline = load_baseline()
    gen = baseline["generation"]
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"

    merge_meta = merge_lora_adapters_on_disk(cfg, adapter_dir, drive_root=drive_root)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"[{cfg['run_id']}] SVD merge complete: {merge_meta['layers_merged']} layers -> {adapter_dir}"
    )

    dev_rows = list(rows(dev_jsonl))
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=baseline["model"],
        revision=baseline["revision"],
        max_seq_length=cfg["data"]["max_seq_length"],
        dtype=torch.bfloat16,
        load_in_4bit=True,
        device_map={"": 0},
    )
    lora_cfg = cfg["lora"]
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=cfg["seed"],
    )
    merged_weights = load_file(str(adapter_dir / "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, merged_weights)
    lora_missing = [k for k in res.missing_keys if "lora_" in k]
    require(
        not res.unexpected_keys and not lora_missing,
        f"병합 어댑터 키 매핑 오류: unexpected={res.unexpected_keys[:5]}, missing_lora={lora_missing[:5]}",
    )

    FastLanguageModel.for_inference(model)
    model.eval()
    preds_path = out_dir / "predictions.jsonl"
    with torch.inference_mode(), preds_path.open("w", encoding="utf-8") as stream:
        for r in dev_rows:
            prompt_text = tokenizer.apply_chat_template(
                r["messages"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=gen["thinking"],
            )
            inp = tokenizer(prompt_text, return_tensors="pt").to("cuda")
            out_ids = model.generate(
                **inp,
                max_new_tokens=gen["max_new_tokens"],
                do_sample=gen["do_sample"],
                repetition_penalty=gen["repetition_penalty"],
                pad_token_id=tokenizer.eos_token_id,
            )[0, inp["input_ids"].shape[1] :].tolist()
            answer = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
            finish = (
                "length"
                if len(out_ids) == gen["max_new_tokens"]
                and out_ids[-1] != tokenizer.eos_token_id
                else "stop"
            )
            pred = {
                "question_id": r["question_id"],
                "status": "ok",
                "run": cfg["run_id"],
                "answer": answer,
                "document_ids": [r["document_id"]],
                "context_sha256": r["context_sha256"],
                "generated_tokens": len(out_ids),
                "max_new_tokens": gen["max_new_tokens"],
                "finish_reason": finish,
            }
            stream.write(json.dumps(pred, ensure_ascii=False) + "\n")

    run_manifest = {
        "run_id": cfg["run_id"],
        "base_model": baseline["model"],
        "revision": baseline["revision"],
        "adapter_path": "adapter/",
        "prompt_id": baseline["prompt_id"],
        "generation": gen,
        "train_ids": [],
        "dev_ids": [int(r["question_id"]) for r in dev_rows],
        "leakage_checked": True,
        "training": cfg["training"],
        "lora": cfg["lora"],
        "merge": merge_meta,
        "step_logs": [],
    }
    validate_run_manifest(run_manifest)
    save_new(out_dir / "run_manifest.json", run_manifest)

    bundle_zip = shutil.make_archive(str(out_dir) + "_bundle", "zip", root_dir=out_dir)
    if drive_backup_dir is not None and Path("/content/drive/MyDrive").exists():
        drive_backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(out_dir, drive_backup_dir, dirs_exist_ok=True)
        shutil.copy2(bundle_zip, drive_backup_dir.parent / Path(bundle_zip).name)
        print(f"Backed up {cfg['run_id']} -> {drive_backup_dir}")

    return {"run_id": cfg["run_id"], "dev_count": len(dev_rows), "merge": merge_meta}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dev-jsonl", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--drive-root", type=Path, default=None)
    parser.add_argument("--drive-backup-dir", type=Path, default=None)
    args = parser.parse_args()
    summary = run_merge_and_eval(
        load(args.config),
        args.dev_jsonl,
        args.out,
        drive_root=args.drive_root,
        drive_backup_dir=args.drive_backup_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
