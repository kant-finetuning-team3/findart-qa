# kokoball-eval 실험 모음 (평가·검증)

> 팀 합의 전 제안입니다. 실험 공유용이고, 공통 코드·기준선은 바꾸지 않습니다.
> - **최종 기준선 제안서**: [`baseline-proposal.md`](baseline-proposal.md) (`Qwen3-14B` 단독, 120문항 성적표 · `SFT` 4대 타깃)
> - **공통 채점기(`PR #6`) 호환 실행**: [`run_fw_eval.py`](run_fw_eval.py) · [`requirements.txt`](requirements.txt) (`PR #9` 공통 200문항은 `--ids configs/evaluation/v1/sets/test-200.json` 사용)
> - **SFT 선호쌍 (발제 필수 5쌍, `SFT Train` 전용)**: [`sft-exp1/preference_pairs.md`](sft-exp1/preference_pairs.md) · [`sft-exp1/preference_pairs.jsonl`](sft-exp1/preference_pairs.jsonl) (Test·Dev 겹침 `0`건)

| 폴더 | 알고 싶었던 것 | 결과 |
| --- | --- | --- |
| `retrieval-bm25` | BM25 검색 설정(출처 한 줄, 토큰화) | bigram + 출처 한 줄 채택 |
| `retrieval-dense` | 벡터 검색·결합·재순위 | 채택 기준 미달 |
| `context-assembly`, `context-model-check` | 지문 몇 개·어디까지 넣을지 (자동 지표, 모델 답 확인) | 지문 1개 유지 |
| `tuning` | n-gram·BM25 매개변수·청크 크기 | 조사 떼기+bigram, k1=1.2, b=0.9 |
| `rag-next` | 기본 설정(D0)에서 최종 설정(FW)까지, 새 문항(3세트)·temperature 0.2 확인 | D0 22 → FW 50 / 80, 개발 3세트 D0 9 → FW 13 / 40(유지 확인), T02 미채택(greedy 유지) |
| `prompt-check` | 시스템 지시 문장 추가 | 전부 미채택 |
| `token-budget` | 입력·출력 토큰 배분 | 전부 미채택 |
| `rag-budget` | 서비스 RAG(`fw_top2_off`, `Exp 2`)에서 `FW` 문맥 예산 `3400→6000` (Dev 100, 같은 Judge 블라인드) | `30→38`(+8), 회귀 1 → 사람 판정 11문항 대체 후에도 `+8`·회귀 1로 **`b6000` 확정**(P95 사후 예외 공개) |
| `retrieval-til` | TIL 기반 추가 검색(Parent-Child, b 상한, 공시유형 필터) | 전부 오프라인 진입 기준(+1.0%p) 미달(Parent-Child +0.94%p) |
| `threshold-rewrite` | 점수 격차(`margin_gap`) 분기 및 질의 정제(`QR1`)·RRF 2차 재검색(14B 120문항 확인) | `margin_gap` AUROC 0.8105(분기 제안); 14B 120문항 FW 59 vs `QR1_FW` 61(+2) vs `QR1_QR3_rrf` 58(−1) → 기준(+4) 미달로 FW 유지 |

각 폴더의 `report.md`에 가설, 바꾼 조건, 결과, 한계를 적었고, 설정은 `config.yaml`에 있습니다.

## 재현에 대해 (먼저 읽어 주세요)

- **이 레포에 없는 것**: 모델 호출과 판정에 쓴 개인 도구(`run_dev.py`, 판정 화면·집계 `judge_*.py`), 문항 ID 목록(`docs/개발문항-*-목록.json`), 모델 호출 결과와 판정 전문. 팀 규칙(원본 데이터·실행 결과 전문은 접근 제한 위치)에 따라 올리지 않았습니다.
- **이 레포로 재현되는 것**: 검색·문맥 조립 실험(`retrieval-*`, `context-assembly`, `tuning`)은 `data/prepared`를 읽는 이 폴더의 스크립트로 다시 계산하도록 만들었습니다. 공통 코드 반영 전에 클린 클론에서 다시 돌려 숫자가 같은지 확인해야 하는 항목입니다(아직 확인하지 않았습니다). 모델 호출이 필요한 실험(`rag-next`, `prompt-check`, `token-budget`, `context-model-check`)은 입력 프롬프트를 만드는 `build_prompts*.py`까지가 이 레포에 있고, 호출·판정은 리뷰어와 함께 같은 조건(`config.yaml`)으로 다시 해 보는 방식입니다. 개인 도구가 필요하면 말씀해 주세요.
- **팀 공통 채점기(`PR #6`) 호환 실행 스크립트**: [`run_fw_eval.py`](run_fw_eval.py)는 제안 기준선(`FW + P0 + greedy + 1,792/256`)으로 추론해 `scripts/evaluate.py prepare --mode rag` 표준 JSONL(`contexts`, `context_sha256`, `retrieved_document_ids`, `finish_reason`, `generated_tokens`, `max_new_tokens`)을 바로 생성하는 자립형 스크립트입니다(`--split test|dev|calibration`, `--ids`, `--dry-run`, `--resume` 지원). 필요 패키지는 [`requirements.txt`](requirements.txt)(`pip install -r experimentals/kokoball-eval/requirements.txt`)에 정리했습니다.
- 보고서에 나온 `base-run/...` 경로는 작성자 로컬 작업 폴더입니다.
- 질문·정답 지문·모델 답변 원문은 올리지 않았고, 문항은 ID로만 언급합니다.
- 판정 기준: 초기 실험은 우리 기준(v1, v1.1, v1.2), 12/02 이후 `prompt-check`·`token-budget`·`threshold-rewrite`와 `rag-next`의 개발 3세트·T02 확인은 팀장 기준 `findart_base_v1`입니다. 기준이 다른 점수끼리는 비교하지 않습니다.
