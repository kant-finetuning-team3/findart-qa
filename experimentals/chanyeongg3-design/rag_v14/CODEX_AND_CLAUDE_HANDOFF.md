# Codex 추론 & Claude Code 채점 연계 가이드 (`M1_hybrid` Dev 120 + `MT3` 75턴)

안티그래비티에서 1단계 검색 입력(`inputs.jsonl`) 생성 및 `evaluate.py prepare --mode rag` 스키마 검증을 완료했습니다.

---

## 1. 생성된 입력 파일 및 Stage 1 검색 성능

| 실험 | 대상 | `gold_in_contexts` | `gold_in_retrieved` | 평균 문맥 길이 | 입력 파일 |
| --- | --- | --- | --- | --- | --- |
| **싱글턴 `M1_hybrid_struct_topk`** | 무누수 Dev `120건` | **`108/120` (90.0%)** *(기존 `top3` 77.5%)* | **`116/120` (96.7%)** | `2,964.6자` | `data/experiments/chanyeongg3-design/rag_v14/inputs_clean/rag_dev120_clean_ids.m1_hybrid_struct_topk.inputs.jsonl` |
| **멀티턴 `MT3_hybrid_context_p0`** | 30세트 `75턴` *(무누수 69턴)* | **`70/75` (93.3%)** *(clean 64/69 = 92.8%)* | **`72/75` (96.0%)** | `3,407.5자` | `data/experiments/chanyeongg3-design/rag_v14/inputs_clean/mt3_hybrid_context_p0.inputs.jsonl` |

---

## 2. Codex 담당: GPU/Colab L4 순차 추론 (`v14_a1_postthink_dual b512g`)

> `run_v14_rag_eval.py`는 `--arm v14 --tag ...` 옵션을 지원합니다. (모델 1회 로드 후 순차 실행 권장)

```bash
# 1) 싱글턴 M1_hybrid_struct_topk (Dev 120건)
python experimentals/chanyeongg3-design/rag_v14/run_v14_rag_eval.py \
  --inputs data/experiments/chanyeongg3-design/rag_v14/inputs_clean/rag_dev120_clean_ids.m1_hybrid_struct_topk.inputs.jsonl \
  --out-dir data/experiments/chanyeongg3-design/rag_v14/predictions_m1_mt3 \
  --arm v14 --tag m1_hybrid

# 2) 멀티턴 MT3_hybrid_context_p0 (75턴)
python experimentals/chanyeongg3-design/rag_v14/run_v14_rag_eval.py \
  --inputs data/experiments/chanyeongg3-design/rag_v14/inputs_clean/mt3_hybrid_context_p0.inputs.jsonl \
  --out-dir data/experiments/chanyeongg3-design/rag_v14/predictions_m1_mt3 \
  --arm v14 --tag mt3
```

---

## 3. Claude Code 담당: 패킷화 및 `pure_llm` 6-Anchor 채점

Codex 추론이 끝나면 아래 두 명령으로 채점 패킷을 만든 뒤, `system_prompt.md` (`pure_llm` 6-Anchor) 기준으로 채점합니다.

```bash
# 1) 싱글턴 M1_hybrid 패킷화
python scripts/evaluate.py prepare --mode rag \
  --key data/experiments/chanyeongg3-design/rag_v14/dev120_clean_key.json \
  --predictions data/experiments/chanyeongg3-design/rag_v14/predictions_m1_mt3/predictions_v14_m1_hybrid_b512g.jsonl \
  --out data/experiments/chanyeongg3-design/rag_v14/predictions_m1_mt3/packet_v14_m1_hybrid.json

# 2) 멀티턴 MT3 패킷화
python scripts/evaluate.py prepare --mode rag \
  --key data/experiments/chanyeongg3-design/rag/multiturn_key.json \
  --predictions data/experiments/chanyeongg3-design/rag_v14/predictions_m1_mt3/predictions_v14_mt3_b512g.jsonl \
  --out data/experiments/chanyeongg3-design/rag_v14/predictions_m1_mt3/packet_v14_mt3.json
```

채점이 완료되면 결과 JSONL을 안티그래비티에 전달해 주시면 `score` / `compare` (`top3_multidoc + v14` vs `M1_hybrid + v14`, `Exp 2 + MT3` vs `v14 + MT3`) 및 최종 비교 보고서를 정리합니다.
