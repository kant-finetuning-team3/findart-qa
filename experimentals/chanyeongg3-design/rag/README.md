# FinDart 고정 SFT(`Exp 2`) 기반 RAG 6종 · 확인 질문 비교 실험 (`chanyeongg3-design`)

팀 최종 SFT 모델(**김경민 `kokoball-eval` — `Kimkyeongmin/findart-qwen3-14b-sft-exp2-kokoball`, `P0 + greedy + enable_thinking=False`**)을 완전히 고정한 상태에서, 다양한 RAG 아키텍처와 확인 질문(Clarification) ON/OFF 효과를 검증하기 위한 실험 트랙입니다.

---

## 1. 실험 구조 및 2단계 토너먼트

### Track A — RAG 6종 비교
1. **`R0_bm25`**: 원문 고정 청킹(`NaiveChunker`) + Kiwi BM25 기준선
2. **`R1_dense`**: 원문 고정 청킹 + `BAAI/bge-m3` 순수 Dense 검색
3. **`R2_hybrid_rerank`**: 원문 고정 청킹 + BM25/Dense RRF + `BAAI/bge-reranker-v2-m3`
4. **`R3_contextual_parent_child`**: `[회사명 | 공시종류 | 섹션 | 단위 | 기간]` 문맥 헤더 주입 + 마크다운 표 2단 헤더/단위 상속 청킹 + Hybrid RRF + Reranker + Soft Entity Boost + Parent-Child 조립
5. **`R4_query_transform`**: 보조 LLM(`Qwen/Qwen3-1.7B`) 질의 재작성·하위 질의 분해 → Multi-Query Hybrid RRF + Reranker + Parent-Child
6. **`R5_crag_langgraph`**: `LangGraph StateGraph` 기반 근거 충분성 판정 → 부족 시 재작성·재검색 루프 및 근거 부족 분기

### Track B — 모호성 감지 · 확인 질문 ON vs OFF (2턴 시뮬레이션)
- **`M0_single_turn_off`**: 확인 질문 미사용 싱글턴 기준선
- **`M1_clarify_rule`**: 확정 기업명 부재 + 그룹 약칭(`SK`/`현대그룹`) 또는 상위 기업 점수 차 미미 시 확인 질문 발동 → 2턴 기업 필터 재검색
- **`M2_clarify_llm`**: 보조 LLM(`Qwen/Qwen3-1.7B`) 모호성 판단기 기반 확인 질문 발동 → 2턴 기업 필터 재검색

---

## 2. 데이터 격리 및 누수 방지 원칙
- 모든 개발·분석·Stage 1 평가는 [개인 Dev 100 문항](artifacts/dev100_ids.json) (`train-dev.json` 내부, `test.json` 및 `calibration.json` 공시 그룹과 완전 격리)에서만 수행합니다.
- `test-200`, `test`, `sft-test-200` 문항 및 정답은 실험 설계·튜닝 단계에서 일절 열람하지 않습니다.

---

## 3. 실행 방법

### 로컬 1단계 토너먼트 (RTX 5060 8GB GPU)
```powershell
& "C:\Users\chany\.venvs\findart-rag\Scripts\python.exe" experimentals/chanyeongg3-design/rag/run_stage1_tournament.py `
  --dev-ids experimentals/chanyeongg3-design/rag/artifacts/dev100_ids.json `
  --dev-meta experimentals/chanyeongg3-design/rag/artifacts/dev100_meta.json `
  --aux-backend hf --aux-model Qwen/Qwen3-1.7B
```
- 결과 요약 보고서: [STAGE1_TOURNAMENT_REPORT.md](STAGE1_TOURNAMENT_REPORT.md)

### 로컬 단위 테스트 & 규약 검증
```powershell
& "C:\Users\chany\.venvs\findart-rag\Scripts\python.exe" -m pytest experimentals/chanyeongg3-design/rag/tests/test_rag_pipeline.py -v
```

### Colab L4 2단계 SFT 최종 답변 생성 (Dry-run 로컬 검증 포함)
```powershell
# 스키마 드라이런 및 evaluate.py prepare --mode rag 검증
& "C:\Users\chany\.venvs\findart-rag\Scripts\python.exe" experimentals/chanyeongg3-design/rag/run_stage2_sft_eval.py `
  --input-retrieved data/experiments/chanyeongg3-design/rag/stage1/retrieved_R3_contextual_parent_child.jsonl `
  --out-dir data/experiments/chanyeongg3-design/rag/stage2_dryrun --dry-run
```
- Colab L4 실행용 노트북: [colab_stage2_sft_eval.ipynb](colab_stage2_sft_eval.ipynb)
