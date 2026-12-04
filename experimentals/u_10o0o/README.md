# `u_10o0o` 개인 실험 공간

[팀 협업 규약](../../docs/team-rules.md#개인-실험-폴더와-src-승격-기준)에 따라 활성 트랙, 메모, 완료 아카이브로 정리한 개인 실험 디렉터리입니다.

## 디렉터리 구성

| 경로 | 상태 | 내용 |
| --- | --- | --- |
| `sft/v2/` | **실행 중 (별도 PR 예정)** | P0 모범답안 · 오류 교정 SFT 비교 실험 (현재 Colab/WSL 실행 중) |
| [`sft_test_selection/`](sft_test_selection/report.md) | **확정 완료** | SFT 공통 Test 200 선정 및 P0 검증 ([`sft-test-200.json`](../../configs/evaluation/v1/sets/sft-test-200.json)) |
| [`rag/`](rag/) | **활성 RAG 트랙** | [`company_resolution/`](rag/company_resolution/report.md) · [`retrieval_design/`](rag/retrieval_design/report.md) |
| [`notes/`](notes/) | **설계 · 데이터 메모** | [`langfuse-experiments.md`](notes/langfuse-experiments.md) · [`sft_data/`](notes/sft_data/report.md) |
| [`archive/`](archive/) | **아카이브** | 초기 탐색·추론·파일럿 완료 이력 (`base_model_call`, `baseline_inference`, `dev_decoding`, `dev_tuning`, `base_sft_cycle`, `sft_v1`) |

## 공용 모듈 (`src/`)

반복 사용하던 데이터 격리·기준선 로더는 팀 공통 계층으로 분리했습니다.

- [`src/corpus.py`](../../src/corpus.py): 공시 `source_doc_id` 전이 클러스터링(`disclosure_groups`), Train/Dev/Test 누수 검증(`load_train_dev_corpus`)
- [`src/baseline.py`](../../src/baseline.py): `configs/sft-baseline/v1.json` 기준선 로더, Oracle 채팅 메시지 빌더, `run_manifest` / `preference_pairs` 스키마 검증
- [`src/evaluation.py`](../../src/evaluation.py): 공통 채점표·카탈로그·결정론적 수치/단위 검증
