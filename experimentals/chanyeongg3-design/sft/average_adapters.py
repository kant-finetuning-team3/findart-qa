"""여러 LoRA 어댑터를 실제 변화량(B@A) 기준으로 평균내어 새 어댑터 하나로 만든다.

LoRA는 변화량 `scale * B @ A`로 Base 가중치를 보정한다. A끼리, B끼리 따로 평균내면 곱이 달라지므로
어댑터마다 변화량을 가중 평균한 뒤, 저랭크 분해(QR + 작은 SVD)로 다시 rank r 어댑터로 압축한다.
압축 과정에서 버려지는 에너지 비율은 `averaging_manifest.json`에 기록한다.

사용 예(Colab, 모델 로딩 불필요 · GPU 불필요):
    python average_adapters.py --adapters <어댑터A 폴더> <어댑터B 폴더> --out-dir <출력 폴더>
수학 자체 검증:
    python average_adapters.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np


def lora_scale(alpha: float, rank: int, use_rslora: bool) -> float:
    """LoRA 변화량에 곱해지는 배율을 계산한다(rsLoRA면 alpha/sqrt(r), 아니면 alpha/r)."""
    return alpha / math.sqrt(rank) if use_rslora else alpha / rank


def average_lora_delta(
    pairs: list[tuple[np.ndarray, np.ndarray]],
    weights: list[float],
    scales: list[float],
    out_rank: int,
    out_scale: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """어댑터별 (A, B)의 변화량을 가중 평균해 rank `out_rank` 어댑터의 (A, B)로 압축한다.

    반환: (A_new[out_rank, in], B_new[out, out_rank], 보존된 에너지 비율).
    `out_scale * B_new @ A_new`가 `sum_i weights[i] * scales[i] * B_i @ A_i`를 근사한다.
    """
    coeffs = [w * s / out_scale for w, s in zip(weights, scales)]
    b_cat = np.concatenate([c * b for c, (_, b) in zip(coeffs, pairs)], axis=1)  # out x k
    a_cat = np.concatenate([a for a, _ in pairs], axis=0)  # k x in
    q_b, r_b = np.linalg.qr(b_cat)
    q_a, r_a = np.linalg.qr(a_cat.T)
    small = r_b @ r_a.T
    u, s, vh = np.linalg.svd(small, full_matrices=False)
    keep = min(out_rank, len(s))
    root = np.sqrt(s[:keep])
    b_new = q_b @ (u[:, :keep] * root)
    a_new = (root[:, None] * vh[:keep]) @ q_a.T
    if keep < out_rank:  # 합쳐진 랭크가 목표보다 작으면 0으로 채워 모양을 맞춘다.
        b_new = np.pad(b_new, ((0, 0), (0, out_rank - keep)))
        a_new = np.pad(a_new, ((0, out_rank - keep), (0, 0)))
    total = float((s**2).sum())
    kept = float((s[:keep] ** 2).sum()) / total if total > 0 else 1.0
    return a_new, b_new, kept


def _load_adapter(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """어댑터 폴더에서 설정과 가중치를 float32 numpy로 읽는다."""
    from safetensors.torch import load_file  # Colab 기본 설치 패키지

    config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    tensors = load_file(str(path / "adapter_model.safetensors"))
    return config, {k: v.float().numpy() for k, v in tensors.items()}


def average_adapters(adapter_dirs: list[Path], weights: list[float], out_dir: Path, out_rank: int | None) -> dict:
    """어댑터 폴더들을 평균내어 `out_dir`에 PEFT 형식으로 저장하고 요약을 반환한다."""
    from safetensors.torch import save_file
    import torch

    loaded = [_load_adapter(p) for p in adapter_dirs]
    base_cfg = loaded[0][0]
    rank = out_rank or int(base_cfg["r"])
    out_scale = lora_scale(base_cfg["lora_alpha"], int(base_cfg["r"]), bool(base_cfg.get("use_rslora", False)))
    key_sets = [set(t) for _, t in loaded]
    if any(k != key_sets[0] for k in key_sets):
        raise ValueError("어댑터마다 가중치 키가 달라 평균낼 수 없습니다(대상 모듈이 다름).")
    prefixes = sorted({k.rsplit(".lora_", 1)[0] for k in key_sets[0] if ".lora_" in k})
    stray = [k for k in key_sets[0] if ".lora_" not in k]
    if stray:
        raise ValueError(f"LoRA가 아닌 가중치가 있어 처리하지 않습니다: {stray[:3]}")
    scales = [
        lora_scale(c["lora_alpha"], int(c["r"]), bool(c.get("use_rslora", False))) for c, _ in loaded
    ]
    out_tensors: dict[str, "torch.Tensor"] = {}
    kept_list: list[float] = []
    for prefix in prefixes:
        pairs = [(t[f"{prefix}.lora_A.weight"], t[f"{prefix}.lora_B.weight"]) for _, t in loaded]
        a_new, b_new, kept = average_lora_delta(pairs, weights, scales, rank, out_scale)
        out_tensors[f"{prefix}.lora_A.weight"] = torch.from_numpy(a_new.astype(np.float32)).contiguous()
        out_tensors[f"{prefix}.lora_B.weight"] = torch.from_numpy(b_new.astype(np.float32)).contiguous()
        kept_list.append(kept)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out_tensors, str(out_dir / "adapter_model.safetensors"))
    new_cfg = dict(base_cfg)
    new_cfg["r"] = rank
    (out_dir / "adapter_config.json").write_text(json.dumps(new_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    for extra in ("README.md",):
        src = adapter_dirs[0] / extra
        if src.is_file():
            shutil.copy2(src, out_dir / extra)
    summary = {
        "sources": [str(p) for p in adapter_dirs],
        "weights": weights,
        "out_rank": rank,
        "out_scale": out_scale,
        "module_count": len(prefixes),
        "retained_energy_min": min(kept_list),
        "retained_energy_mean": float(np.mean(kept_list)),
    }
    (out_dir / "averaging_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def self_test() -> None:
    """무작위 LoRA로 평균 변화량이 정확히 재현되는지(랭크 충분) 확인하고 압축 오차를 점검한다."""
    rng = np.random.default_rng(0)
    d_in, d_out, r = 32, 24, 4
    pairs = [(rng.normal(size=(r, d_in)), rng.normal(size=(d_out, r))) for _ in range(2)]
    scales = [32 / math.sqrt(r), 16 / r]  # rsLoRA와 표준 LoRA를 섞어도 맞아야 한다.
    weights = [0.7, 0.3]
    out_scale = 2.0
    target = sum(w * s * b @ a for w, s, (a, b) in zip(weights, scales, pairs))
    a_new, b_new, kept = average_lora_delta(pairs, weights, scales, 2 * r, out_scale)
    exact_err = np.linalg.norm(out_scale * b_new @ a_new - target) / np.linalg.norm(target)
    assert exact_err < 1e-9 and kept > 0.999999, f"랭크가 충분한데 오차가 큽니다: {exact_err}"
    a_new, b_new, kept = average_lora_delta(pairs, weights, scales, r, out_scale)
    trunc_err = np.linalg.norm(out_scale * b_new @ a_new - target) / np.linalg.norm(target)
    assert 0 < kept < 1 and trunc_err < 1.0, "압축 결과가 이상합니다."
    print(f"[자체 검증 통과] 랭크 충분 시 상대오차 {exact_err:.2e}, rank={r}로 압축 시 오차 {trunc_err:.3f}, 보존 에너지 {kept:.3f}")


def main() -> None:
    """명령행 진입점."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapters", nargs="+", type=Path, help="평균낼 어댑터 폴더들(adapter_model.safetensors 포함)")
    ap.add_argument("--weights", nargs="+", type=float, help="어댑터별 가중치(기본: 균등, 합 1로 정규화)")
    ap.add_argument("--out-dir", type=Path, help="결과 어댑터 폴더")
    ap.add_argument("--rank", type=int, default=None, help="결과 rank(기본: 첫 어댑터의 r, 팀 규칙 r<=16)")
    ap.add_argument("--self-test", action="store_true", help="수학 자체 검증만 실행")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.adapters or len(args.adapters) < 2 or not args.out_dir:
        ap.error("--adapters 2개 이상과 --out-dir이 필요합니다.")
    weights = args.weights or [1.0] * len(args.adapters)
    if len(weights) != len(args.adapters):
        ap.error("--weights 개수가 --adapters와 같아야 합니다.")
    total = sum(weights)
    weights = [w / total for w in weights]
    if args.rank and args.rank > 16:
        ap.error("팀 SFT 제약상 rank는 16 이하여야 합니다.")
    summary = average_adapters(args.adapters, weights, args.out_dir, args.rank)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
