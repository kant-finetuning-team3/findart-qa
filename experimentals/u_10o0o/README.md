# `u_10o0o` 개인 실험 공간

[팀 협업 규약](../../docs/team-rules.md#개인-실험-폴더와-src-승격-기준)에 따라 활성 트랙, 메모, 완료 아카이브로 정리한 개인 실험 디렉터리입니다.

## 디렉터리 구성

| 경로 | 상태 | 내용 |
| --- | --- | --- |
| [`sft/pipeline/`](sft/pipeline/report.md) | **활성 SFT 파이프라인** | `src.corpus`·`src.baseline` 기반 대량(600~800건) 데이터 조립 · `cosine` 학습 단일 진입점 |
| [`rag/adaptive_crag/`](rag/adaptive_crag/report.md) | **활성 RAG 트랙** | Adaptive CRAG 하이브리드 검색·구조 색인·정밀 발췌(`H5_Balanced_v6`)·SFT 엔드포인트 평가 |
| [`sft_test_selection/`](sft_test_selection/report.md) | **확정 완료** | SFT 공통 Test 200 선정 및 P0 검증 ([`sft-test-200.json`](../../configs/evaluation/v1/sets/sft-test-200.json)) |
| [`notes/`](notes/) | **설계 · 데이터 메모** | [`langfuse-experiments.md`](notes/langfuse-experiments.md) · [`sft_data/`](notes/sft_data/report.md) |
| [`archive/`](archive/) | **완료·이관 아카이브** | [`judge_calibration`](archive/judge_calibration/report.md)(`src/evaluation/` 승격) · [`rag_company_resolution`](archive/rag_company_resolution/report.md) · [`rag_retrieval_design`](archive/rag_retrieval_design/report.md) · [`sft_v2`](archive/sft_v2/report.md) · [`sft_v3`](archive/sft_v3/report.md) · `sft_v1` · `base_sft_cycle` · `dev_tuning` · `dev_decoding` · `baseline_inference` · `base_model_call` |

## 공용 모듈 (`src/`)

반복 사용하던 데이터 격리·기준선 로더는 팀 공통 계층으로 분리했습니다.

- [`src/corpus.py`](../../src/corpus.py): 공시 `source_doc_id` 전이 클러스터링(`disclosure_groups`), Train/Dev/Test 누수 검증(`load_train_dev_corpus`)
- [`src/baseline.py`](../../src/baseline.py): `configs/sft-baseline/v1.json` 기준선 로더, Oracle 채팅 메시지 빌더, `run_manifest` / `preference_pairs` 스키마 검증
- [`src/evaluation/`](../../src/evaluation/__init__.py): 공통 채점표·카탈로그·패킷·결정론적 수치/단위 검증·순수 LLM Judge 보정 패키지 (`io`, `constants`, `catalog`, `packet`, `numeric`, `grading`, `calibration`, `reporting`)
