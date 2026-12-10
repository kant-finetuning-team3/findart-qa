# FinDart QA — 발표 자료(PDF) 제작용 종합 자료집 (Research Source Book)

> **작성일**: 2026-12-10 · **기준 커밋**: `main` (`53aa7ec`) · **대상 팀**: KANT LLM 1기 4차 프로젝트 **3팀 삼강오륜** (최재선 · 김경민 · 권오륜 · 김찬영)  
> **수집 원천**: 프로젝트 발제문서·발표회 안내(Notion), 3팀 노션(팀 홈 · 회의록 #1~#7 · 개인 작업 일지 · 튜터 피드백 · API 명세), GitHub PR #1~#48 및 커밋 298건, 저장소 공용 문서(`docs/`, `reports/`, `tasks/`, `configs/`), 팀원 4인 실험 기록(`experimentals/`), 공용 코드(`src/`, `scripts/`, `web/`, `deployment/`)

---

## 1. 핵심 기준 링크 · 발표회 규격 · 발제 10대 요구사항 충족 매트릭스

### 1.1 프로젝트 기준 링크 모음
| 구분 | 문서 / 리소스 | 링크 / 경로 |
| --- | --- | --- |
| **발제 · 발표** | 4차 프로젝트 발제문서 (`[발제] 프로젝트 (4) : 실전 프로젝트 (Fine-tuning)`) | https://app.notion.com/p/teamsparta/4-Fine-tuning-4252dc3ef51480dca55ce271fbc903d8 |
| **발제 · 발표** | 4차 프로젝트 발표회 안내 | https://app.notion.com/p/teamsparta/4-4252dc3ef514807fa940c3418852e007 |
| **발제 · 발표** | 4차 프로젝트 데이터 준비 가이드 | https://app.notion.com/p/4-finance-legal-mrc-KoRAG-FinDart-42316981183880f79e70c50c319c3e90?pvs=24 |
| **발제 · 발표** | 실습 가이드 | https://app.notion.com/p/424169811838801dad56f02e8b5fbbb7?pvs=24 |
| **팀 노션** | 3팀 삼강오륜 팀 홈 (역할·튜터 피드백·API 명세·WBS) | https://app.notion.com/p/teamsparta/KANT-_3-_-4252dc3ef51480458c3ed8c56595061a |
| **팀 노션** | 회의록 DB (#1~#7) | https://app.notion.com/p/teamsparta/9ea2dc3ef514821381040125ed8ae707?pvs=25 |
| **팀 노션** | 개인 작업 일지 (필수!) | https://app.notion.com/p/teamsparta/ffd2dc3ef51483118bfc015d7e807eb8?v=7aa2dc3ef514838f943b886bfeba3d0a&pvs=25 |
| **팀 노션** | Github Rules · 팀 공유 자료 정리 | [Github Rules](https://app.notion.com/p/teamsparta/Github-Rules-5372dc3ef514828fa7c9010de5f2fc0c?pvs=25) · [팀 공유 자료](https://app.notion.com/p/teamsparta/36b2dc3ef5148387807601690b1dad23?pvs=25) |
| **저장소 · 모델** | 팀 GitHub 저장소 | https://github.com/kant-finetuning-team3/findart-qa |
| **저장소 · 모델** | 최종 제출 SFT 모델 (비공개 HF Hub 40자리 SHA) | [`aicampusLLM/team03 @ 622d4cd86939d3f242722c28030d84564f2be809`](https://huggingface.co/aicampusLLM/team03/commit/622d4cd86939d3f242722c28030d84564f2be809) |
| **저장소 · 모델** | 고정 베이스 모델 (`Qwen3-14B` 4-bit) | [`unsloth/Qwen3-14B-unsloth-bnb-4bit @ 46105e245750aad3be7fd1d81c21cb03a0e438ed`](https://huggingface.co/unsloth/Qwen3-14B-unsloth-bnb-4bit/tree/46105e245750aad3be7fd1d81c21cb03a0e438ed) |
| **저장소 · 모델** | 원천 데이터셋 (`CC BY-NC 4.0`) | [`davidkim205/FinDartBench`](https://huggingface.co/datasets/davidkim205/FinDartBench) |
| **저장소 · 모델** | 실배포 HF vLLM 엔드포인트 · 시연 웹 도메인 | `https://6b1793659790a466df7a5b9d.endpoints.huggingface.cloud/v1` · `https://findart.29232923.xyz` |

### 1.2 발표회 규격 및 핵심 심사 원칙
- **발표 일정**: 2026-12-11(금) 11:00 ~ 16:00 (당일 대표 1인 순서 추첨)
- **사전 제출 마감**: **2026-12-11(금) 오전 2시**까지 학습 공간(LMS) 업로드 (PPT/PPTX + PDF + 시연 녹화 영상)
- **시간 배분**: 팀당 **발표 20분(녹화 영상 시연 포함) + Q&A 10분 = 총 30분** (20분 엄수, 1분 전 알림, 초과 시 즉시 종료)
- **발표 4단 구성 요구**:
  1. **프로젝트 소개**: 주제·대상 사용자, 원문 판정 기준 2개 이상, 팀 관리·구성원별 기여
  2. **진행 과정과 고민**: 문서 단위 분할 기준, 제약·트러블슈팅, **실패·미채택 시도와 기각 이유**
  3. **결과물 소개**: 최종 시연 버전 선택 이유, **동일 화면 Base vs 학습 vs 원문 비교**, 최종 평가 전체 분모·호출 실패·개선/유지/악화 건수, **녹화 시연 영상(FastAPI 검색 + 학습 모델 Endpoint + Langfuse Trace)**
  4. **회고와 다음 단계**: 배운 점, **기본 모델이 더 나았던 사례와 원인**, 파인튜닝이 서비스에 유효한 근거, 한계·향후 과제
- **3대 심사 원칙**: ① "무엇을 했다"가 아니라 **"왜 그렇게 결정했는가"** 설명 ② 정성 표현 대신 **비교표·집계·원문 대조·로그·Langfuse** 등 검증 가능한 근거 제시 ③ 시연 녹화 및 LMS 사전 업로드 무결성 확인.

### 1.3 발제문서 10대 요구사항 평가표 × 3팀 충족 증빙 매트릭스
| # | 발제 10대 요구사항 | 3팀 충족 내용 및 발표 증빙 근거 |
| :---: | --- | --- |
| **1** | **문제 정의와 기본 모델** (대상·개발 문항 ID·판정 기준 2+·근거 문장·Base 답변) | 한국어 DART 기업 공시(재무표·연결/별도·단위·각주) QA 서비스 정의. 공통 채점표(`configs/evaluation/v1/answer-key.json`) 13,315문항·22,643 필수 사실 + 3대 등급·9종 공식 오류 태그(`policy.json`) + `init`(1,299전수 59.6% / `test-200` 58.0%)·`P0 + greedy`(Oracle 69.5%, 4대 약점 도출) 기록. |
| **2** | **학습·평가 자료 분리** (문서 단위 분할·사전 확정 평가셋·중복 확인) | `scripts/prepare_findart.py` + `src/corpus.py`로 **지문 SHA-256 + Union-Find 전이 그룹** 단위 분할. 수업 Test 10%(129문서, 시드 0) 재현 과정에서 **서로 다른 `doc_id` 간 동일 본문 70개 발견 → Train/Dev 후보 1,129문항 제거 → 겹침 0건** 검증. `test-200`(200)과 `sft-test-200`(200), `v14_train_ids`(529)까지 완전 격리. |
| **3** | **SFT 수행** (노트북·기본 모델 버전·데이터 분량·학습 설정·로그) | 4인 전원 QLoRA SFT 수행 및 4개 HF 어댑터 산출. 최종 팀 모델 `v14_a1_postthink_dual`: `unsloth/Qwen3-14B-unsloth-bnb-4bit @ 46105e24`, 무누수 **529건**(Oracle 419 + RAG 기업 판별 110), Post-Think QLoRA (`-100` 마스킹, `r=16, α=32, lr=7e-5, batch=1, acc=8, 1.4ep, 134 step`), CE loss `0.9293 → 0.3084`, RunPod A100 80GB (`experimentals/u_10o0o/sft/pipeline/report.md`). |
| **4** | **선호쌍 작성** (팀당 3쌍+·chosen/rejected·원문 근거·선호 이유, DPO 선택) | 4인 전원 `train` 전용 선호쌍 작성(총 11쌍+): [Riddlerio 3쌍 (`v14` Train 출처)](../experimentals/Riddlerio/sft/submission/preference_pairs.md), [u_10o0o 3쌍 (`v14` Train 출처)](../experimentals/u_10o0o/sft/pipeline/preference_pairs.md), [kokoball-eval 5쌍](../experimentals/kokoball-eval/sft-exp1/preference_pairs.md), [chanyeongg3 JSONL](../experimentals/chanyeongg3-design/sft/artifacts/preference_pairs.jsonl). DPO는 소규모 실험 후 미실행, Post-Think QLoRA 단일 채택 사유 명시. |
| **5** | **지정 원문(Oracle) 학습 효과 비교** (동일 조건·개선/유지/악화 집계) | `sft-test-200`(P0 오류 130 + 정상 70, `pure_llm` 6-앵커 4-샤드 블라인드): `P0 Base` 73/200(36.5%) → **`v14 p0lock` 105/200 (+32, p<0.0001)** → **`v14 b512g` 118/200 (+45, 59.0%, Clean-196 60.2%, Err130 51/130 교정, Pass70 67/70=95.7% 유지)**, 계산·방향 오류 `38→23`(-15건). |
| **6** | **제출 모델 복원** (비공개 HF 40자리 SHA·토크나이저·새 Colab 복원 설정·실답변 1건) | [`aicampusLLM/team03 @ 622d4cd86939d3f242722c28030d84564f2be809`](https://huggingface.co/aicampusLLM/team03/commit/622d4cd86939d3f242722c28030d84564f2be809) (`adapter_model.safetensors` SHA-256 `387b5d31...b246` + `tokenizer.json`/`chat_template.jinja`). [실제 실행 Colab L4 복원](https://colab.research.google.com/drive/1yqyKp9XqZYvY7KLNb4LHt4A0--8eEhAX) 및 실답변 1건(SK하이닉스 연구개발 실적 소제목 → "다. 연구개발 실적") [README.md](../README.md)에 박제. |
| **7** | **학습 모델의 서비스 탑재** (RAG+FastAPI+Endpoint+근거+처리시간+Langfuse) | FastAPI(`src/service/`) + H5 Precision-Span RAG(`src/rag/crag/`) + HF Dedicated vLLM(`6b179365...`) + React 19 Document Studio(`web/`) + `my-cloud` ARM64 배포(`findart.29232923.xyz`). Resumable SSE, 계층 근거 트리(`1-1`, `1-2`), 검색/생성(TTFT·Decode) 지연 분해, **Langfuse 6-Span 트레이스 및 UI 딥링크** 구현. |
| **8** | **실제 검색(RAG) 환경 비교** (동일 검색 지문·순서·프롬프트, 오류 원인 구분) | 3단 RAG 분해(`retrieval` / `reader_given_sufficient` / `abstention_given_insufficient`) 도입. ① `kokoball` 동일 `fw_top2_off b6000`에서 `Base 86 → Exp2 86 → v14 p0lock 88 → v14 b512g 95/200`; ② `chanyeongg3` 동일 `M1_wide_top3`에서 `Base 118 → v14 p0lock 107 → v14 b512g 125/200`; ③ `u_10o0o` `H0_top3(84)` → `H5_v6 p0lock(114)` → **`H5_v6 b512g(125/200, 62.5%, 8,192 초과 0건)`**. |
| **9** | **최종 평가와 결과 해석** (확정 전체 문항 실행·20문항+ 원문 대조·호출 실패 명시) | `sft-test-200`(200건 전수, 호출 실패 0) + `test-200`(200건 전수, `H0` 실패 6/초과 66 vs **`H5_v6` 실패 0건**) 실행. 사후 사람 블라인드 검수(`u_10o0o` 173건, `kokoball` 32+25+11건) 및 `gpt-6-luna` vs `gemini-4-neon` 794건 교차검증(3등급 88.4%, 이진 90.4%) 완료. |
| **10** | **발표와 재실행** (README·PPT+PDF·버전 선택 이유·Base 우위 사례·개인 기여) | `make setup` / `make dev` / `make dev-mock` / `make check` / `make verify-hf` 단일 명령 재현 체계. 4인 역할·기여·미채택 사유·Base 우위 사례 본 문서 5·7장에 완전 정리. |

---

## 2. 프로젝트 전체 타임라인 & 의사결정 흐름 (11/27 ~ 12/10)

### 2.1 14일 전체 진화 마스터 플로우
```mermaid
flowchart LR
    P0["Phase 0 (11/27~11/30)\n데이터 포렌식 & 무누수 분할\n70개 중복 지문 제거 · 905공시"]
    P1["Phase 1 (12/02~12/03)\n14B 통일 · 13,315 채점기\n초기 RAG/프롬프트 · SFT Lock(P0)"]
    P2["Phase 2 (12/04~12/08)\nPure Judge 보정(95.8%)\n4인 병렬 SFT → Post-Think v14"]
    P3["Phase 3 (12/08~12/10)\nv14 고정 STEP 5 4인 RAG 비교\nH5 Precision-Span v6+v7 채택"]
    P4["Phase 4 (12/09~12/10)\nFastAPI+Resumable SSE+Studio\nDB SSOT · my-cloud ARM64 실배포"]

    P0 --> P1 --> P2 --> P3 --> P4
```

### 2.2 팀 회의록 #1 ~ #7 핵심 의사결정 일지 (Notion 회의록 DB)
| 회차 | 일자 | 안건 | 핵심 논의 및 확정 결정 |
| :---: | :---: | --- | --- |
| **#1** | 11/27 | 프로젝트 가이드 · 토큰 배포 안내 | 튜터 가이드 정렬: 단순 점수 경쟁보다 도메인 이해·Base vs SFT 비교·서비스 연동 완주 우선. `Qwen3-14B` 4-bit + Unsloth, 서빙 L4 기준(A100 지양), LoRA SFT 필수(0.25/0.5/0.75 체크포인트 비교), DPO 선택. |
| **#2** | 11/27 | RAG · SFT 파인튜닝 프로젝트 논의 | 초기 RAG·프롬프트로 오류 사례를 신속히 파악한 뒤 SFT로 약점 교정하는 단계적 전략 수립. 공시 표 특성상 구조화 RAG 유력 검토(초기 3.5B BF16 대안 검토 후 14B 통일). |
| **#3** | 11/30 | 모델 비교 실험 · 데이터 준비 회의 | 12/2까지 각자 모델 연결·Oracle(지정 원문) 평가 완수. 원천 데이터에서 동일 `doc_id` 다른 본문·메타 충돌·중복 지문(100건 중 고유 47건 사례) 점검 및 무누수 분할 원칙 확립. |
| **#4** | 12/02 | 프롬프트 · 파라미터 튜닝 및 평가 계획 | Base+기본 설정을 베이스라인 고정, Train/Dev에서만 튜닝하고 Test는 최종 1회 비교에만 사용(사후 튜닝 금지). AI 자동 채점 + 사람 보조 검증, 긴 문서 토큰 잘림 주의. |
| **#5** | 12/03 | 베이스라인 평가 및 파인튜닝 계획 | **`P0 + greedy + thinking=false + L4 + batch=1 + r<=16`** 공식 SFT 기준선 Lock(`v1.json`) 확정. `sft-test-200` 별도 동결. DPO 대신 **SFT 우선 집중**, 4인 각자 전략으로 실험 후 최고 후보 선정 합의. |
| **#6** | 12/08 | 모델 선정 및 RAG 평가 계획 | 추론(Thinking) ON 시 응답 지연(10초대→30초대) 트레이드오프 논의. 고정 SFT 모델에 각자 STEP 5 RAG를 붙여 **검색 지표가 아닌 최종 생성 답변** 기준으로 평가(`test-200`). 회사명 누락 질문에 확인 질문(역질문) 적용 vs 미적용 비교 결정. |
| **#7** | 12/10 | 실험 · 코드 리뷰 및 일정 운영 | 최종 **`v14_a1_postthink_dual` (2-Stage Post-Think)** + **`H5_Balanced_v6 (+v7)`** 실서비스 채택 확정. UI 장식보다 서버·서비스·평가·RAG 코드 리뷰 및 A/B 테스트 집중. GPU 동시 요청 제한을 고려한 시연 전략 및 배포 링크·발표 자료 준비 착수. |

### 2.3 GitHub PR #1 ~ #48 및 커밋 활동 타임라인 요약
- **전체 규모**: **PR 48건** (`MERGED` 45건, `CLOSED` 3건 — 초기 Draft 제안 #2/#3 및 브랜치 재정리 #31), **커밋 298건** (`main` 279건).
- **팀원별 PR · 커밋 기여 분포**:
  - **최재선 (`10o0o` / `u_10o0o`)**: PR **29건** (전원 머지) / 커밋 **225건** — 데이터·채점 인프라, `pure_llm` 보정, SFT `v4~v14` & 공용 승격, H5 RAG, 풀스택 서비스·Document Studio·DB SSOT·CI/배포
  - **김경민 (`kokoball-eval` / `kokoball`)**: PR **10건** (머지 8, 초기 Draft 2) / 커밋 **30건** (`23+7`) — 평가 규칙 초안, RAG 기준선(FW), SFT Lock(`v1.json`)·가이드, SFT `Exp 2`, RAG `b6000` & `v14` 비교, 웹 자동 스크롤 수정(#37), 선호쌍 README 정리(#48)
  - **김찬영 (`chanyeongg3-design` / `chanyeong`)**: PR **5건** (머지 4, 재정리 1) / 커밋 **25건** (`24+1`) — V0~V6 프롬프트(#12), SFT `Model E`(#22), STEP 5 `M1_hybrid_wide_top3` Dev(#33) 및 `test-200` 3-Arm(#38)
  - **권오륜 (`Riddlerio` / `errorn` / `권오륜`)**: PR **4건** (전원 머지) + 다수 PR 리뷰·머지 / 커밋 **18건** (`13+5`) — 초기 RAG 기준선(#13), SFT `minedit_think`(#21), STEP 5 `A_wide` 순수 1턴(#41), 웹 지연시간·빈표·근거 카드 UI 개선(#46), 팀 `v14` 제출 기록·선호쌍(#4c8fecd)

| 구간 | 일자 | 주요 PR 번호 및 마일스톤 |
| --- | --- | --- |
| **기반 구축** | 11/27 ~ 11/30 | `#1` 실험 협업 규약 · `#2~#3`(Draft) 평가문항 선정 제안 · `#4` FinDart 다운로드·SHA-256 무누수 분할 자동화 |
| **모델·채점·기준선** | 12/02 ~ 12/04 | `#5` Qwen3-14B 채택 · `#6` 13,315문항 공통 채점기 · `#7` kokoball FW RAG 기준선 · `#8` u_10o0o 구조화 RAG · `#9~#10` `test-200` `init` 공유 · `#11` 채점표 5문항 정정 · `#12` chanyeongg3 V0~V6 · `#13` Riddlerio RAG 14B · `#14~#15` SFT Lock `v1.json` & 가이드 · `#16` `sft-test-200` 동결 · `#17` 규약 체계화 · `#18` `pure_llm` Judge & Calibration 공용 승격 |
| **4인 SFT & v14 승격** | 12/07 ~ 12/09 | `#19` kokoball SFT `Exp 2` · `#20` u_10o0o SFT `v5~v13` 6-way 블라인드 · `#21` Riddlerio SFT `minedit_think` · `#22` chanyeongg3 SFT `Model E` · `#24` 팀 합의 `v14_a1_postthink_dual` 공용 승격 · `#25` `v14_train_ids.json`(529건) 격리 |
| **STEP 5 4인 RAG 비교** | 12/08 ~ 12/10 | `#23` kokoball `b6000` 예산 확대 · `#28` u_10o0o `H5 Precision-Span v6` · `#32` `H5 v6` `test-200` 공식 평가 · `#33` chanyeongg3 `M1` Dev 70.8% · `#35` `H5 v7` 기권 게이트·단위 상속 · `#36` kokoball `v14` 2모드 비교 · `#38` chanyeongg3 `test-200` 3-Arm · `#41` Riddlerio `A_wide` `test-200` · `#42` **STEP 5 4인 정량 비교 및 최종 채택안** |
| **풀스택 서비스 & 하네스** | 12/09 ~ 12/10 | `#26` FinDart 챗봇 시연 1차 구축 · `#27` YAML·`.env` 6키 완전 분리 · `#29` 근거 원문 트리·다중 발췌 · `#30` Resumable SSE Run Protocol · `#34` 공시 마크다운 파서·연속 하이라이트 · `#37` 자동 스크롤 수정(kokoball) · `#39~#40` 규약 정합·문서 위생 · `#43` DB Thread SSOT & HttpOnly 세션 · `#44` 테스트·CI 슬리밍 · `#45` Document Studio(Overlay CRUD) · `#46` Latency/빈표 UI 개선(Riddlerio) · `#47` Document Studio UI 폴리싱 · `#48` 선호쌍 README 정리(kokoball) · `53aa7ec` 수직 모듈 아키텍처 완성 |

---

## 3. 데이터 포렌식 · 코퍼스 격리 · 공통 평가·Judge 인프라 흐름

### 3.1 FinDartBench 원천 데이터 포렌식 4대 발견 (발표 차별화 포인트)
단순히 Hugging Face 데이터셋을 불러 학습하지 않고, 원천 공시 14,444문항과 Hugging Face 커밋 히스토리를 직접 포렌식해 **치명적 데이터 결함 4가지를 발견하고 공학적으로 방어**했습니다.

1. **서로 다른 `doc_id` 간 동일 본문 70건 중복 (`scripts/prepare_findart.py`)**:
   - 수업 기준 Test 10%(숫자형 `doc_id` 정렬 후 `Random(0)` 앞 129개)를 그대로 나누면, 다른 `doc_id`를 가진 **동일 공시 텍스트 70개**가 Train/Dev와 Test에 동시 존재해 심각한 데이터 누수가 발생함.
   - **해결**: 지문 텍스트의 **SHA-256을 `document_id`로 정의**해 고유 지문 **905건**(`rag_documents.jsonl`)으로 통합하고, `src/corpus.py`의 **Union-Find 전이 그룹(`disclosure_groups`)**으로 연결된 Train/Dev 후보 **1,129문항을 완전 제거**해 **겹침 0건** 달성.
2. **숫자 `doc_id` 117개 복수 본문 충돌 및 메타 필터 함정 (`experimentals/u_10o0o/archive/rag_retrieval_design/`)**:
   - `doc_id` 1,291개 조사 결과 117개(QA 17.6%)가 서로 다른 본문과 충돌하며, 단순 공시 유형(`doc_type`) 하드 필터 시 **48.57%의 정답이 탈락**함(예: `kokoball-eval`의 `retrieval-til`에서도 `doc_type` 필터는 R@1 `-0.55%p` 하락으로 기각). 또한 단순 부분 문자열 매칭 시 `HMM`이 `HMMA`/`HMMI`에 오매칭되는 결함 확인.
   - **데이터 구조 통계 (`chanyeongg3-design/rag/`)**: Train/Dev 12,016문항 중 **회사명 완전 누락 65.9%(전체 풀 72.7~74%)**, 공시 본문 내 회사명 부재 54.4%, 공시종류 부재 88.9%, 마크다운 표 포함 **76.8%**(2단 서브헤더 18.3%), `(단위: ...)`가 표 상단에 떨어져 있는 비율 **52.9%**.
3. **HF 원본 커밋 5줄 헤더 절단 포렌식 (`experimentals/u_10o0o/sft/pipeline/report.md`, 12-08)**:
   - Hugging Face `FinDartBench` 초기 커밋(`d3886382`)에는 `[입력 문서] 회사 / 문서유형 / H2 제목 / 청크: k/N` 5줄 헤더가 있었으나, **43분 뒤 커밋(`ec9bbc2d`)에서 질문·답변 재생성 없이 상단 5줄만 절단**됨.
   - 이로 인해 질문+본문 모두에 회사명이 없는 문항이 **40.67%**인데 `reference_answers`의 **21.34%**(`sft-test-200` 24.0%)가 삭제된 회사명을 언급하고, `answer-key.json`에는 유실된 `H2 제목`/`청크 순번`을 묻는 해결 불가 문항 **4건(`Q5835, Q5838, Q5842, Q11904`)**이 잔존함.
   - **해결**: 공식 전체 분모(N=200)는 유지하되 해결 불가 문항을 제외한 **`Clean-N`** (`sft-test-200`: Clean-196, `test-200`: Clean-199) 보조 집계를 `src/evaluation/reporting.py`에 도입하고, `pure_judge.md`에 `문서 제목:` 헤더 인용 무감점 규칙을 명문화함.
4. **공통 채점표 원문 불일치 5문항 직접 정정 (PR #11)**:
   - `kokoball-eval`이 발견하고 `u_10o0o`가 정정한 5문항(`6014, 10830, 12242, 12267, 13594`)의 기대값을 공시 원문과 대조해 교정.

### 3.2 공식 데이터 분할 및 5대 평가 세트 구조 (`configs/evaluation/v1/sets/`)
| 파일 / 세트 | 규모 | 구성 및 용도 | 격리 규칙 |
| --- | ---: | --- | --- |
| `rag_documents.jsonl` | 905건 | SHA-256 중복 제거 고유 DART 공시 지문 (표 포함 702건) | RAG 검색 색인 대상(참고 답변·근거 행은 채점 전용) |
| `train-dev.json` | 12,016문항 | 평가 지문 70건(1,129문항) 제외 후 학습·Dev 후보 풀 | 개인 Train/Dev 자유 분할 (반드시 전이 공시 그룹 단위) |
| `calibration.json` | 57문항 | Judge 보정 및 6-앵커 추출 풀 (`train-dev` 내부) | SFT 학습 제외 |
| `v14_train_ids.json` | 529문항 | 팀 합의 `v14` 모델 학습 ID (337개 공시 그룹) | STEP 5 RAG Dev 추출 시 `--exclude-ids`로 완전 제외 |
| `test.json` | 1,299문항 | 수업 기준 Test 후보 전체 (129개 공시, 시드 0) | 학습·Dev·하이퍼파라미터·Judge 튜닝 **절대 금지** |
| **`test-200.json`** | **200문항** | `test.json` ID 오름차순 `Random(42).sample` 고정 | **프롬프트 · RAG 최종 비교 전용** |
| **`sft-test-200.json`** | **200문항** | `P0` 오류 **130건**(부분 73 + 미흡 57) + 정상 대조 **70건** | **SFT 후보 최종 1회 평가 전용** (`test-200`과 겹침 0건) |

### 3.3 LLM-as-a-Judge 설계 · 보정(Calibration) · 3단 RAG 분해 (`src/evaluation/`, `scripts/evaluate.py`)
- **공통 채점표 (`configs/evaluation/v1/answer-key.json`)**: 고유 문항 **13,315개**, 필수 사실(`facts`) **22,643개**, 1-based `evidence_lines`, 수치 허용 오차(`tolerance`/`round_places`/`allow_unit_omission`). `uv run python scripts/evaluate.py check-key`로 무결성·무누수 0건 자동 검증.
- **3대 등급 & 9종 공식 오류 태그 (`policy.json`, `findart_team_v2`)**:
  - 등급: **완전 충족** / **부분 충족** / **미흡** / **판정 보류(`review`, 사후 `human-sheet` 검수)**
  - 9종 오류 태그: `요구 항목 누락`, `대상 행 누락`, `대상·계정 혼동`, `사건·기간 혼동`, `단위·환산 오류`, `계산·방향 오류`, `지문 밖 주장`, `근거 한계 처리 오류`, `기타`
- **`hybrid` → `pure_llm` 6-앵커 Calibration 승격 (PR #18)**:
  - 초기 `hybrid`(코드 정규식 수치 덮어쓰기)는 한글 분절 금액(`4조 3,766억`)이나 동치 표현에서 과감점 발생 → `pure_judge.md` + 균형 6-앵커(`calibration-anchors.json`: 완전 2 `Q414·Q2601` / 부분 2 `Q2243·Q9656` / 미흡 2 `Q38·Q13714`)로 전환.
  - Hold-out 24문항 Calibration Gate(`findart_calibration_v1`) 통과 실측: **Exact Accuracy 95.8% (23/24)**, **Cohen's κ = 0.920** (기준 ≥0.75), **Weighted κ = 0.867** (기준 ≥0.80), **Critical False Pass = 0** (기준 0).
- **RAG 3단 분리 지표 (`src/evaluation/reporting.py`)**:
  1. **검색 회수율 (`retrieval`)**: `expected_document_ids`가 검색 후보/전달 컨텍스트에 포함된 비율
  2. **근거 충분 시 독해율 (`reader_given_sufficient`)**: Judge `coverage == "sufficient"` 조건부 완전 충족률
  3. **근거 부족 시 무환각 기권율 (`abstention_given_insufficient`)**: `coverage ∈ {"absent", "partial"}`에서 환각(`unsupported_core`) 없이 정직 기권(`grounded`)한 비율
- **Dual-Judge 교차 검증 (`reports/test-results.md`, `N=794`)**:
  - `gpt-6-luna (low)` vs `gemini-4-neon (high)` 20-샤드 통합 블라인드 대조 결과 **4범주 완전 일치 83.8% (κ=0.729)**, **보류 제외 3등급 일치 88.4% (κ=0.796)**, **완전 충족 이진 일치 90.4% (718/794)**.

---

## 4. 단계별 실험 흐름 심층 비교 (4인 실험 통합 서사)

### 4.1 [Stage 1] SFT 전 기준선 · 프롬프트 · 초기 RAG 탐색 (11/30 ~ 12/03)

초기 단계에서 4인이 **Oracle 기준선 / 프롬프트 / 디코딩 / 초기 RAG**를 병렬 탐색해 SFT의 출발점과 표적 약점을 정량 확정했습니다.

| 팀원 | 실험 트랙 | 핵심 조건 및 방법 | 대표 정량 결과 | 핵심 발견 및 팀 반영 |
| --- | --- | --- | --- | --- |
| **`u_10o0o`** | `init` 전수 · `dev_tuning` · 구조화 RAG | `init` (`T=0.7`) 1,299전수 & `test-200`, 10라운드 200쌍 디코딩 스윕(`T=0.3`), SQLite 구조 검색 + 멀티턴 | `init` 1,299: **59.6%** / `test-200`: **58.0%**(사후정정 64.0%) vs `tuned(T=0.3)` **63.0%**(Dev 21→23이 Test 미재현); 구조+2발췌 Dev100 완전전달 51→59, 멀티턴 **14/14** | 샘플링 튜닝의 Dev 과적합 확인, `batch=1` 안정성 실측(batch=2 깨짐), 구조화 RAG 토대 확립 |
| **`kokoball-eval`** | RAG 10트랙 (`retrieval-bm25` ~ `threshold-rewrite`) & **SFT 기준선 확정** | 사전 등록 기반 BM25(`strip_bi`, `k1=1.2, b=0.9`), 회사 필터(`F`), 표·소제목 보존 자르기(`FW`), `margin_gap` 분기(AUROC 0.8105), Oracle `P0 + greedy` | `D0 22/80 → B 45 → FW 50/80`; Oracle `test-200` **`P0+greedy` 139/200 (69.5%)** (`init` 128 대비 +5.5%p, 잘림 0) | **`configs/sft-baseline/v1.json` 팀 공식 SFT Lock 확정**, `strip_bi`·`Window` 로직 `src/rag/` 승격, **4대 약점 표적 정량화** |
| **`chanyeongg3-design`** | 프롬프트 누적 튜닝 (`prompt-v0-v6`) | `V0`(1줄) → `V1`(역할) → `V2`(근거) → `V3`(제약) → `V4`(단계) → `V5`(Few-shot) → **`V6`(5항목 Self-verification)** | Dev 100: `V0 48% → V6 56% (+8%p)`; `test-200` (`gpt-6-luna`): `init 108/200 (54.0%) → V6 122/200 (61.0%, +7%p)`, 토큰 `-29%`, 단위 오류 `9→0` | Self-verification으로 단위·기간 오류 0건 달성, 반면 간결 출력으로 `요구 항목 누락 24→31` 트레이드오프 확인 |
| **`Riddlerio`** | 초기 RAG 기준선 (`rag-baseline-14b`) | LangChain `BM25Retriever(kiwi)` K=10, 청크 350→700, 프롬프트 v2, `max_new_tokens=256` | `test-200` (`claude-opus-5-5`): `baseline(Base)` **83/200 (41.5%)** → `qwen3-14b-best` **85/200 (42.5%)** (`p=0.73`), 잘림 **25.5% → 5.0%** | 근거 부족(34%: BM25 밖 72건, 예산 초과 39건)은 RAG 과제로, 잘림·복사·한계 처리는 SFT 과제로 명확 분리 |

#### SFT 공식 기준선 Lock (`configs/sft-baseline/v1.json`) 및 4대 약점 표적
- **Lock (고정)**: `unsloth/Qwen3-14B-unsloth-bnb-4bit @ 46105e24`, `P0` 프롬프트, `greedy (T=0)`, `thinking=false`, `NVIDIA L4`, `batch=1`, `LoRA r<=16`, `max_seq=8192`, `max_new=1024` (L4 8,192토큰 OOM 0건 스모크 확인: 17.73 GiB).
- **`P0 + greedy` 오답 52건 분해 → SFT 4대 약점 표적** (지문 밖 환각은 3건=1.5%뿐):
  1. **요구 · 행 누락**: 28건 (항목 23 + 행 5)
  2. **계산 · 방향 오류**: 20건
  3. **대상 · 계정 · 기간 혼동**: 13건 (계정 10 + 기간 3)
  4. **단위 · 환산 오류**: 8건

---

### 4.2 [Stage 2] 4인 병렬 SFT 실험 돌파 및 팀 최종 모델 `v14_a1_postthink_dual` (12/04 ~ 12/08)

이 프로젝트의 **가장 드라마틱한 연구 서사**입니다. 4인 모두가 각자 다른 각도에서 **초기 SFT의 실패(분포 훼손·회귀)**를 겪고, 서로의 실험 결과를 공유·검증하며 **Minimal-Edit → 강한 업데이트(`α=32`) → 2-Stage Post-Think QLoRA**라는 돌파구에 수렴했습니다.

```mermaid
flowchart TD
    B["SFT 기준선 Lock\nP0 + greedy (sft-test-200: 73/200)"]
    F1["[1차 공통 벽] 초기 SFT 회귀\n• u_10o0o v2~v4: 압축 교사 65/120 (-6)\n• chanyeongg3 A~C: 39~41/90 (-3~-5)\n• Riddlerio v1/v3: 패킹 버그·긴 교정본 환각\n• kokoball Exp1 Ep3: 3ep 과적합(50<53)"]
    B2["[2차 돌파] P0-Lock 정공법\n• chanyeongg3 Model D/E: Minimal-Edit+1ep → Test 100/200\n• kokoball Exp 2: P0 오답채굴+산식보강 → Test 112 (6-way 102)\n• Riddlerio 4대 오류 분해: SFT=형식만 교정, 추론(계산) 한계 입증\n• u_10o0o v12/v13: α=32·메타정제 → 6-way 97/95 (환각 최저 10건)"]
    B3["[3차 대도약] 2-Stage Post-Think QLoRA\nBase <think> -100 마스킹 + 추론 시 disable_adapter() 2단계\n• Riddlerio minedit_think: 자체 123/200 (4-way 114)\n• u_10o0o v11_sft2: 113/200 (+40)"]
    V14["[최종 팀 합의] v14_a1_postthink_dual (aicampusLLM/team03)\n비압축 메타정제 Oracle 419 + RAG 기업판별 110 = 무누수 529건\n• Strict P0-Lock: 105/200 (+32, p<0.0001)\n• 2-Stage b512g: 118/200 (+45, Clean-196 60.2%, Pass70 95.7%)"]

    B --> F1 --> B2 --> B3 --> V14
```

#### 4인 최종 SFT 후보 및 `v14_a1_postthink_dual` 종합 성적표 (`sft-test-200`, `N=200`)
| 후보 모델 (팀원) | 핵심 방법론 · 학습 데이터 | 추론 모드 | 자체 채점 (`N=200`) | 팀 공통 6-way / 공식 `pure_llm` (`N=200`) | 주요 성과 · 강점 / 한계 | HF Hub 어댑터 |
| --- | --- | --- | ---: | ---: | --- | --- |
| **`P0 Base` (기준선)** | `Qwen3-14B` 4-bit 무학습 | `p0lock` | `70~76` | **`73 (36.5%)`** | `Err130` 교정 전 원점 (Judge/배치별 70~76) | `unsloth/Qwen3-14B-unsloth-bnb-4bit@46105e24` |
| **`Model E 1ep`** (`chanyeongg3`) | Minimal-Edit 403 + Self-distill 157 = **560건**, `r=16, α=32, lr=5e-5, 1ep` | `p0lock` | **100 (50.0%)** (`gpt-6.2-sol`) | — | Base 대비 **+15.0%p** (`+40/-14`), 정상군 91.4% 유지, 단위 오류 `12→4` | `chazero/findart-qwen3-14b-sft-e-v1` |
| **`v13_a4`** (`u_10o0o`) | Minimal-Edit 압축 280건, `r=16, α=32, lr=1e-4, 2ep` | `p0lock` | — | **95 (47.5%)** | **지문 밖 주장 10건(최저)** · 미흡 56건(최저); 단, 과압축으로 누락 `34→43` | (중간 실험) |
| **`v12_a3` (Adj)** (`u_10o0o`) | `wide420` 오류 67%·표 94%, `r=16, α=32, lr=8e-5, 2ep` | `p0lock` | — | **97 (48.5%)** *(Clean 49.5%)* | Dev-1 `89/120(74.2%)` · 단위 0건; 장문 교사(356자)로 환각 21건 | (중간 실험) |
| **`Exp 2`** (`kokoball-eval`) | P0 오답 채굴 179 + 정상 88 = **267건** (`2k-4k` 51건 재채굴·산식 보강), `r=16, α=32, lr=1e-4, 2ep` | `p0lock` | **112 (56.0%)** (`antigravity`) | **102 (51.0%)** *(4-way 103)* | `v14` 이전 **`thinking=false` 순수 Lock 1위**; 계산·방향 오류 34건 잔존 | `Kimkyeongmin/findart-qwen3-14b-sft-exp2-kokoball` |
| **`minedit_think`** (`Riddlerio`) | 최소 수정(402→208자) 146 + 정상 100 = **246건**, 2-Stage Post-Think (`1ep`, `lr=2e-4`) | `b512g` (2-Stage) | **123 (61.5%)** (`gemini-4-neon med`) | **114 (57.0%)** *(4-way 동배치)* | P0(76) 대비 **`+52/-5 (p<0.001)`**, 단위 `15→2`, 계산 `31→18`, 잘림 1.5% | `errorn/findart-qwen3-14b-sft-minedit-think-riddlerio` |
| **`v14` (`p0lock`)** (`u_10o0o` · **팀 제출**) | 비압축 메타정제 Oracle 419 + RAG 기업 판별 110 = **529건**, 100% Post-Think (`-100` 마스킹), `r=16, α=32, lr=7e-5, 1.4ep` | **`p0lock`** | — | **`105 (52.5%)`** *(Clean 53.6%)* | **Strict P0-Lock 최고점** (`+32, p<0.0001`), `Err130 33.1%`, `Pass70 88.6%`, `3.25s`, `think_leak=0` | **`aicampusLLM/team03 @ 622d4cd8`** |
| **`v14` (`b512g`)** (`u_10o0o` · **팀 제출 기본**) | 동일 단일 어댑터 (`v14_a1_postthink_dual`) | **`b512g`** *(2-Stage)* | — | **`118 (59.0%)`** *(Clean **60.2%**)* | **전 트랙 통합 1위** (`+45, p<0.0001`), `Err130 51/130(39.2%)`, **`Pass70 67/70(95.7%)`**, 계산 오류 `38→23(-15)` | **`aicampusLLM/team03 @ 622d4cd8`** |

> **왜 단일 어댑터 `v14_a1_postthink_dual`이 팀 최종 제출 모델로 합의되었는가?**  
> ① **듀얼 모드 양쪽 석권**: 발제/팀 Lock(`p0lock`)에서도 `105/200`으로 기존 최고(`kokoball Exp2` 102)를 넘겼고, 2-Stage(`b512g`)에서는 **`118/200`(Clean 60.2%, Pass70 95.7%)**으로 전 후보 1위를 달성함.  
> ② **RAG 실전 적응력 내재화**: 529건 중 110건을 Top-3 다중 공시 기업·기간 판별 및 근거 부재 기권 데이터로 구성해 STEP 5 RAG 환경에서 타사 오답 환각을 극적으로 억제함.  
> ③ **2-Stage `disable_adapter()` 설계의 우아함**: Stage 1에서 순정 Base가 `<think>`(≤512토큰)로 산술·비교 추론을 수행하고, Stage 2에서 LoRA 어댑터가 공시 형식·단위·완전성을 교정해 **추론 능력 보존과 형식 교정을 분리 결합**함.

---

### 4.3 [Stage 3] STEP 5 고정 `v14` 기반 4인 RAG 정량 비교 및 실서비스 채택 (12/08 ~ 12/10)

최종 제출 모델 `v14_a1_postthink_dual`을 **재학습 없이 고정**한 상태에서, 팀원 4인이 각기 다른 RAG 철학을 구현해 공식 **`test-200` (`N=200`)**으로 승부했습니다 ([`reports/rag-adoption-decision.md`](rag-adoption-decision.md), [`reports/test-results.md`](test-results.md)).

#### 문제 출발점: 실배포 `8,192` 토큰 벽
- 튜터 배포 HF Dedicated vLLM 엔드포인트는 `--max-model-len 8192` 제약이 존재함.
- 기존 공용 `src/rag/bm25.py` 기반 `H0_top3`(Top-3 합산 평균 `9,867`자)는 Dev 120 중 **40건(33%)**, Test 200 중 **66건(33%)이 컨텍스트 초과**(클램핑 보정 후에도 실패 6건, `84/200 = 42.0%`)로 무너짐.

#### 팀원 4인 STEP 5 `test-200` RAG 최종 성적 및 6축 비교표
| 팀원 | 파이프라인 | 추론 환경 · 컨텍스트 | 평가 조건 | `v14 b512g` 완전 충족 *(전체 / 보류 제외)* | `v14 p0lock` 완전 충족 | 근거 충분 시 독해율 | 근거 부족 무환각 기권 *(환각률)* | 평균 입력 · `8,192` 초과 실패 | Judge · 비고 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`u_10o0o`** *(최종 채택)* | **`H5_Balanced_v6`** (+ `v7` 보강) | **실배포 HF vLLM (`8,192`)** · 평균 2,475자 (`-74.9%`) | **순수 1턴** | **`125/200` (`62.5%` / `66.5%`)** | **`114/200` (`57.0%` / `60.6%`)** | **73.8%** *(124/168)* | **80.0%** *(24/30 · 핵심환각 13건)* | **1,733 tok** · **실패 0건** | `gemini-4-neon high` 20-샤드 통합 블라인드 (`H0` 대비 **`+44, p=1.03e-7`**) |
| **`chanyeongg3-design`** | `M1_hybrid_wide_top3` (`BM25+bge-m3+reranker` Top-3) | Colab L4 (**`12,288`**) · ~10,800자 | **2턴 상한** *(52건 정답 회사 hard filter)* | `125/200` (`62.5%` / `62.8%`) *(Base `p0lock` 118)* | `107/200` (`53.5%` / `53.8%`) | 72.3% | 55.6% *(15/27 · **환각 44.4%**)* | ~10,800자 · `8,192` 미검증 | `claude-opus-5-5 medium` (Dev 120 `85/120 = 70.8%`) |
| **`Riddlerio`** | `A_wide` (`BM25+BGE-M3+reranker` Top-3 + Stage1 점검) | Colab L4 · 넓은 발췌 | **순수 1턴** *(오라클 미공급)* | `102/200` (`51.0%` / `51.3%`) | — | 66.7% *(102/153)* | **80.9%** *(38/47 · 환각 19.1%)* | 넓은 발췌 · 0건 *(Colab)* | `pure_llm` (`M1` 오라클 제거 순수 1턴 대조군 역할) |
| **`kokoball-eval`** | `fw_top2_off + b6000` (순수 BM25 무과금 Top-2) | **실배포 HF vLLM (`8,192`)** · `6,000 tok` 상한 | **순수 1턴** *(역질문 ON 별도 집계)* | `95/200` (`47.5%` / `50.8%`) *(Base 86 · Exp2 86)* | `88/200` (`44.0%` / `45.6%`) | — | *(역질문 ON 시 68건 되묻기, 미흡 33~34건 차단)* | 4,744 tok · **실패 0건** | `claude-opus-5-5` + 보류 32문항 사람 블라인드 판정 |

#### 최종 실서비스 채택 결정 및 절제 검증 (`reports/rag-adoption-decision.md`)
1. **메인 기본 프리셋 (`정밀 분석`)**: **`H5_Balanced_v6 (+v7)` × `v14 postthink_b512g`** — 순수 1턴 **125/200 (62.5%, 보류 제외 66.5%)**, 입력 **-74.9% 절감(1,733 tok)**, `8,192` 초과 **0건**, 근거 부족 무환각 기권 **80.0%**, 멀티턴 **30/30(100%)**, `v7` 코퍼스 외 60% 즉시 기권.
2. **빠른 응답 프리셋 (`빠른 답변` UI 토글)**: **`H5_Balanced_v6 (+v7)` × `v14 p0lock`** — **114/200 (57.0%)**, 단일 채팅 체감 **~8초**(6병렬 P50 19.0s), PIN 없이 일반 사용자가 직접 전환 가능.
3. **경량·무비용 폴백**: `hybrid_no_luna` (API 0회 62ms) / `bm25_top3`.
4. **기각된 대안과 정량 근거**:
   - `M1_hybrid_wide_top3`: 52건(26%) 정답 회사 오라클 hard filter 상한 조건이며(오라클 제거한 동일 계열 `Riddlerio A_wide`는 **51.0%**, `-11.5%p`), 10,800자/`12,288` 컨텍스트로 실배포 `8,192` 초과 위험, 근거 부족 환각률 **44.4%**, `my-cloud` ARM64 CPU 서버에서 `bge-m3`+`bge-reranker` 실시간 추론 불가.
   - `H5_v6 + b896 + Stage-1 체크리스트`: Dev 120에서는 `68→74/120`이었으나 `test-200`에서는 **`124/200`으로 `b512g`(125)와 완전 동률(`12:12, p=1.000`)**이면서 추론 지연만 **1.73×(P50 84.1s → 147.6s)** 악화되어 기각.
   - `H5 v7 저유사도 컷오프`: Dev 120 회수 하락 확인 후 코드에서 즉시 제거(장거리 단위줄 265표 상속 + `mode="service"` 기권 게이트만 선별 채택).

---

## 5. 팀원 4인별 상세 프로필 · 실험 로그 · 코드 흐름 · 핵심 기여

### 5.1 최재선 (`u_10o0o` / `10o0o`, 팀장) — 아키텍처 · 평가 인프라 · SFT `v1~v14` · `H5` RAG · 풀스택 서비스/배포 총괄
- **담당 범위**: 팀 협업/평가/데이터 규약 수립, 13,315문항 채점기·`pure_llm` 보정, SFT `v1→v14` 및 `aicampusLLM/team03` 최종 제출, `H5 Precision-Span Tool-RAG`, 풀스택 웹 서비스(`src/service/`, `web/`)·Document Studio·DB Thread SSOT·`my-cloud` ARM64 운영 배포.
- **실험 계보 (시간순)**:
  1. **데이터·채점 인프라 (`11/27~12/04`)**: SHA-256 `document_id` 무누수 분할(`prepare_findart.py`), 13,315문항 채점표(`scripts/evaluate.py`), `init` 1,299전수 평가, `sft-test-200` 확정, `pure_llm` 6-앵커 Calibration(Acc 95.8%, κ=0.920) → `src/evaluation/` 승격.
  2. **SFT 14세대 대장정 (`v1 → v14`, `12/03~12/08`)**:
     - `v2/v3`(28/66 망각) · `v4_scaled`(압축 교사 65/120 실패) → `v5_clean`(`c5` 150건, Dev-1 76/120, Test 74/200) → `v6_targeted`(HOLD) → `v7_rs`(On-Policy 4,800 롤아웃 + Completion-Slice Forward KL `0.00→0.10` 유지율 `90.4→95.9%`, Dev-180 103/180) → `v8_rs`(보수 LR `thinking=false` 천장 확인).
     - `v9_breakthrough`(2단계 예산 제어 Thinking + 라우팅 `85/120=70.8%`) → `v10_hybrid_cot`(유지율 역대 최고 `97.3%`) → **`v11_final_overnight`(Post-Think `-100` 마스킹 첫 도입, `sft-test-200` `113/200`, `+40`)**.
     - `v12_p0_final`(`α=32, lr=8e-5` 강한 업데이트, Dev-1 `89/120`, 6-way Adj `97/200`) → `v13_final`(RunPod 4×A40 8-Arm, Minimal-Edit 압축, 환각 최저 10건 `95/200`) → **HF 5줄 헤더 절단 포렌식** → **`v14_a1_postthink_dual`(비압축 메타정제 419 + RAG 기업판별 110 = 529건, 100% Post-Think → `p0lock` 105/200 · `b512g` 118/200) 최종 승격**.
  3. **RAG 아키텍처 진화 (`12/02~12/10`)**: `rag_company_resolution`(편집 유사도 오타·종목코드 해석, 멀티턴 14/14) → `H0`(9,466자, 8,192 대량 초과) → `H1a`(BM25+KURE-v3 RRF 62ms) → `H3_HighRecall`(8,547자, 여전히 초과) → **`H5_Balanced_v6 (+v7)`**(SQLite 905공시 시맨틱 태깅 + 4종 통제 도구 + `span_assembler` 자동 표·단위·상위행·각주 조립 → 2,475자, 8,192 초과 **0건**, **`test-200` 125/200**, 멀티턴 **30/30**) → `src/rag/crag/` 공용 승격.
  4. **풀스택 서비스 & 하네스 (`12/09~12/10`)**: FastAPI 6개 수직 도메인 패키지 + `ServiceContainer`, 2계층 YAML vs 6키 `.env`, HF vLLM `8,192` 클램핑/Cold-Start 재시도, Resumable SSE Run Protocol, Base 905 불변 + SQLite Overlay Document Studio, HttpOnly 쿠키 DB Thread SSOT, `my-cloud` ARM64 Docker+Caddy 실배포, 4인 STEP 5 RAG 채택 의사결정서(`reports/rag-adoption-decision.md`).
- **핵심 코드 흐름**:
  - SFT: `sft/pipeline/build_v14_rag_postthink.py` → `run_v14_runpod.py` (`rollout_think_shard` + `train_eval.py` OOM 방지 `forward_completion_logits`·`-100` 마스킹) → `src/postthink.py` (`generate_postthink_answer`).
  - RAG: `scripts/prepare_semantic_catalog.py` → `src/rag/crag/precision_graph.py` (`route` → `initial_search` → `orchestrate_step` ⇄ `execute_tools` → `assemble_span`) → `span_assembler.py`.
- **핵심 교훈/트러블슈팅**: NLL 하락 vs 자유생성 괴리 규명, FinDartBench 5줄 헤더 절단 포렌식, VS Code Colab GPU 오할당(`nvidia-smi` 가드), 루프백 `trust_env=False` 프록시 우회, `contextlib.aclosing` SSE 누수 방지.

### 5.2 김경민 (`kokoball-eval`) — 사전 등록 기반 RAG 기준선 · SFT Lock 확정 · `Exp 2` · 공정 블라인드 검증 · 품질/UX
- **담당 범위**: 최종 평가 문항 규칙 초안(PR #2~#3), 단일 턴 RAG 11트랙 체계적 탐색, **팀 공식 SFT 기준선 `v1.json` 확정**, `P0` 오답 채굴 SFT `Exp 1/2`, STEP 5 `b6000` RAG & 4모델 공정 비교, 웹 자동 스크롤 버그 수정(PR #37), SFT 선호쌍 5쌍 정리(PR #48).
- **실험 계보 (시간순)**:
  1. **사전 등록 기반 RAG 10트랙 (`12/01~12/03`, `baseline-proposal.md`)**:
     - `retrieval-bm25`: 공백 `33.6%` → bigram `48.6%` → +출처 `51.0%` → 회사 필터 상한 `61.9%` (+10.9%p, 역질문 근거).
     - `retrieval-dense`: `e5-small`(30.0%)·Hybrid RRF(42.6%)·`bge-reranker-v2-m3`(46.2% vs BM25 51.7%, 타사 유사표 오판) **정량 기각**.
     - `tuning` & `retrieval-til`: `strip_bi`(조사 떼기+bigram) + `BM25(k1=1.2, b=0.9)`로 검증 R@1 **`51.0% → 53.9%` 확정**; Parent-Child(+0.94%p < +1%p 규칙)·`doc_type` 필터(-0.55%p) 기각.
     - `context-assembly` & `context-model-check`: 청크(`CH800`)는 오프라인 수치 포함률이 높았으나(`60.3%` vs `49.9%`) **14B 실답변에서는 문서 혼입으로 해석·계산 오류 증가 확인 → "오프라인 지표 ≠ 실답변 성능" 입증**.
     - `rag-next`: 단일 회사 필터(`F`, 적중률 99.8%) + 소제목·표 머리글 보존 자르기(`FW`, 검증 `54.1% → 60.2%`, 14B `D0 22 → B 45 → FW 50/80`) 확정 및 LangChain `BM25Retriever` 99.93% 일치 검증.
     - `prompt-check` / `token-budget` / `threshold-rewrite`: 튜터 Endpoint 2,048 토큰 제로섬 한계 규명(`P1/P2/L384/L512` 기각); `margin_gap` 분기 **AUROC 0.8105**(미흡 53% 포착) 발견; 오프라인 +2.94%p였던 `QR1+QR3_rrf`가 14B 120문항에서는 `59→58` 하락해 기각.
  2. **SFT 공식 기준선 `v1.json` 확정 (`12/03`, PR #14~#15)**: `P0 + greedy + thinking=false + L4 + batch=1`으로 `test-200` Oracle **139/200 (69.5%)** 실측, 4대 약점 표적 정량화, L4 `8,192` OOM 0건 스모크 증명, `answer-key.json` 기대값 오류 5건 발견.
  3. **SFT `Exp 1 → Exp 2` (`12/04~12/08`, PR #19)**: 3중 누수 차단 `Train_7903`에서 실제 L4 `P0` 600건 추론해 오답 224건 채굴 → `Train 251 / Dev 100` 구축 → `Exp 1`(Ep3 50% < Ep2 53% 과적합 발견, 단위 오류 6→0) → `2k-4k` 버퍼 51건 재채굴+산식 보강 `Train 267` **`Exp 2`**(Dev 100 **55/100** `hybrid`/`pure_llm` 92% 일치 → **`sft-test-200` 112/200 [팀 6-way 102/200, `v14` 이전 P0-Lock 1위]**).
  4. **STEP 5 `rag-budget` & 공정 검증 (`12/08~12/10`, PR #23, #36, #37, #48)**: `fw_top2_off` 문맥 예산 `b3400→b6000` 확대로 Dev 100 `30→38/100 (+8, p≈0.021)` 확정 → `test-200` 4모델(`Base 86 · Exp2 86 · v14 p0lock 88 · v14 b512g 95/200`) 블라인드+사람 32문항 판정으로 **"Oracle SFT 우위가 저예산 BM25 RAG에서 자동 전이되지 않음"과 "`v14 b512g` 우위"**를 투명 보고. 시연 웹 자동 스크롤 버그 수정(PR #37) 및 선호쌍 5쌍 README 정리(PR #48).
- **공용 승격 자산**: `configs/sft-baseline/v1.json`, `docs/sft-baseline.md`, `docs/sft-experiment-guide.md`, `src/rag/{parsing,bm25}.py`(`strip_bi`, `k1=1.2, b=0.9`, `Window`), `web/` 자동 스크롤 수정.
- **핵심 코드 흐름**: `run_fw_eval.py`(자립형 `strip_bi` BM25 + `detect_company` + `margin_gap` + `Window.best`) · `sft-data-prep/{prepare_sft_split,select_p0_mining_pool,build_sft_splits,package_sft_dataset}.py` · `sft-exp1/eval_sft_dev100.py`(사전검사 + 2×2/3×3 전이표).

### 5.3 권오륜 (`Riddlerio` / `errorn`) — 초기 RAG 기준선 · 4대 오류유형별 SFT & `minedit_think` · 순수 1턴 `A_wide` · UI Latency & 리뷰
- **담당 범위**: 초기 RAG 기준선(PR #13), 4대 오류 유형별 독립 SFT 분해 & 2-Stage `minedit_think` 개발(PR #21), STEP 5 순수 1턴 `A_wide` 실측(PR #41), 시연 웹 지연시간 분해·빈표·근거 카드 UI 개선(PR #46), 팀 `v14` 제출·선호쌍 3쌍 문서화 및 주요 PR 리뷰·머지.
- **실험 계보 (시간순)**:
  1. **초기 RAG 기준선 (`rag-baseline-14b`, `12/03`, PR #13)**: LangChain `BM25Retriever(kiwi)` K=10, 4가지 실험(`baseline` 112/300 → `prompt-v1` 110 기각 → `T=0.3` 118 기각 → `best-combined` 청크 700+v2 잘림 28.7%→9.7%) 후 `test-200`에서 `Base 83/200(41.5%) → Qwen3-14B 85/200(42.5%)`, 잘림 `25.5%→5.0%` 달성 및 RAG vs SFT 과제 경계 도출.
  2. **4대 오류유형별 SFT 체계적 분해 (`sft/`, `12/04~12/08`, PR #21)**:
     - **초기 결함 규명(`omission_v1_evidence.md`)**: Unsloth `UNSLOTH_DEFAULT_PACKING` 기본 ON 버그(66행→21묶음) 및 수치 대조 라벨 26% 오라벨 규명 → 이후 패킹 OFF·스텝 assert 강제 및 Gemini 라벨 전환.
     - **공통 Dev 418에서 4대 오류 단독·조합 제어 실험**: `P0` 289(69.1%) 대비 ① `omission_big` **301(72.0%, 누락 68→41)**, ② `calc_direction_big` **286(68.4%, 계산 오류 27→38 악화)**, ③ `target_period_big` **289(69.1%)**, ④ `unit_conversion_big` **299(71.5%, 단위 16→8)**, ①+④ `omission_unit_big` **290(신호 희석 실패, 환각 25)**.
     - **결정적 통찰**: **"SFT는 형식 오류(누락 53%·단위 56%)만 고치고 추론 오류(계산 19%·대상 18%)는 못 고치며, P0보다 3배 긴 교정 정답이 환각을 유발한다."**
     - **돌파구**: `epoch 2→1`(`omission_big_ep1` Dev 418 **310/418, p=0.024**) + 최소 수정 정답(402→208자) + **2-Stage Post-Think(`disable_adapter()` Base `<think>` ≤512 → LoRA 답)**으로 2회의 3-토큰 스킵 실패를 돌파해 **`minedit_think`** 완성: Dev 418 **322/418(77.0%, 잘림 0, p<0.001)**, **`sft-test-200` 자체 123/200 (61.5%, `+52/-5`, 단위 15→2, 계산 31→18; 팀 4-way 114/200)**.
  3. **STEP 5 순수 1턴 `A_wide` (`12/10`, PR #41)**: `BM25+BGE-M3+reranker` Top-3 넓은 발췌 + `v14 b512g` + Stage-1 근거 점검(오라클 미공급 순수 1턴) → Dev 120 **62/120(51.7%)**, **`test-200` 102/200 (51.0%, 무환각 기권 80.9%)**. 이 실측이 `chanyeongg3 M1`(오라클 포함 62.5%)의 순수 1턴 기준선 역할을 하여 팀이 `H5_v6`(순수 1턴 62.5%)를 채택하는 결정적 근거가 됨.
  4. **프로덕션 웹 UI/지연시간 개선 (`12/10`, PR #46)**: `LatencyDetails.tsx` 신설(검색[Luna 포함] vs 생성[TTFT·Decode] 비중 분해), 근거 부족 답변 시 검색 후보 카드 미노출, `RagMarkdown.tsx` 빈 표 방어.
- **핵심 코드 흐름**: `sft/dataset.py` · `sft/pooled.py` → `sft/train_eval.py`(`UNSLOTH_DEFAULT_PACKING=0`, `train_on_responses_only`, 스텝 assert) → `sft/hf/inference.py`(`with model.disable_adapter():` 2-Stage 추론).

### 5.4 김찬영 (`chanyeongg3-design`) — 프롬프트 `V0~V6` · Minimal-Edit `Model D~H` · Hybrid/Reranker·확인질문·멀티턴 RAG
- **담당 범위**: 체계적 누적 프롬프트 엔지니어링 `V0~V6`(PR #12), Minimal-Edit/Self-distill SFT `Model A~H`(`Model E`, PR #22), 6종 RAG 토너먼트(`R0~R5`)·확인 질문(`M1`)·멀티턴(`MT0~MT3`), STEP 5 `M1_hybrid_wide_top3` Dev 70.8% & `test-200` 3-Arm 비교(PR #33, #38).
- **실험 계보 (시간순)**:
  1. **누적 프롬프트 튜닝 `V0~V6` (`12/03`, PR #12)**: `V0`(48%) → `V1~V4` 하락/횡보 → `V5` Few-shot(51%) → **`V6` 5항목 Self-verification**으로 Dev 100 **56%(+8%p)**, `test-200` **`108 → 122/200 (+7.0%p)`**, 토큰 `-29%`, 단위·기간 오류 **0건** 달성.
  2. **Minimal-Edit SFT 14개 모델 통일 검증 (`12/04~12/08`, PR #22)**:
     - 1차 `Model A/B/C`(210건): Dev 90에서 전부 Base(44/90) 미만(`37~41/90`) — Base 기정답 49% 덮어쓰기 문제 진단.
     - 2차 **`Model D`(Minimal-Edit + Self-distill)**: 전 모델 중 **최저 회귀(5건)**·길이 보존(145.8 vs Base 140.2 tok) 입증 → 560건으로 확장한 **`Model E 1ep(lr=5e-5)`**가 Dev 90 1위(**46/90**, 약점 4버킷 전승), **`sft-test-200` `70 → 100/200 (+15.0%p, +40/-14, 정상군 91.4% 유지, 단위 12→4)`** 달성.
     - `Model F`(Replay 42/90), `Model G`(`r=8` 축소 시 계산 오류 +7 급증, 44/90), `Model H`(180자 과압축 시 43/90)까지 14개 전 실행을 **`gpt-6.2-sol` 단일 Judge로 통일 재채점**해 신뢰성 확보. (Minimal-Edit 통찰이 Riddlerio `minedit_think`에도 직접 확산됨.)
  3. **RAG 6종 토너먼트 · 확인질문 · 멀티턴 (`rag/`, `12/06~12/07`)**:
     - `R0`(BM25 80%) · `R1`(`bge-m3` 70%) · `R2`(Hybrid+Reranker Top-4, Doc in Ctx 90%, Stage2 **50/100**) · `R3`(구조청커+Parent-Child, 타사혼입 25%, 단위 오류 0, Stage2 43/100) · `R4`(1.7B Query Transform 23.4s 기각) · `R5`(CRAG 6.1s).
     - `R3` 구조청커 + `R2` Top-4 조립 결합(`R_hybrid_struct_topk`, Doc in Ctx 96%) + **규칙 확인질문 `M1`**(LLM 되묻기 대비 **오탐 1/3 [8.3% vs 25%] · 속도 5배 [0.93s vs 4.64s]**) → **`M1_hybrid_struct_topk` Dev 100 51/100 (Doc in Ctx 97%, 타사혼입 20%, 단위 오류 0)**.
     - **멀티턴 30세트 75턴**: **`MT3_hybrid_context_p0`**(세션 기업 필터 + 직전 턴 키워드 보강 + `P0` 단일 턴 전달)로 후속 45턴 **타사 혼입 0.0% · 재되묻기 0.0%**, Stage 2 **42/75(56.0%)** 달성.
  4. **STEP 5 `v14` × `M1_hybrid_wide_top3` (`12/09`, PR #33, #38)**:
     - 청크 절단으로 누락 30건이 나던 `struct_topk`(72/120)에 `src/rag.py`의 `focus_table_preserving_excerpt`(10,800자)를 결합한 **`M1_hybrid_wide_top3`**로 무누수 Dev 120 **85/120 (70.8%, 누락 30→11 `-63.3%`)** 돌파.
     - **`test-200` 3-Arm**(`M1_hybrid_wide_top3` 동일 입력): `Base(p0lock)` 118/199(59.3%) → `v14(p0lock)` 107/199(53.8%) → **`v14(b512g)` 125/199(62.8%, 전체 62.5%)** — 동일 RAG에서 `b512g`가 `p0lock`을 `+18건(28 vs 11)` 압도함을 실측하고, `M1` 52건 정답 회사 상한 조건 및 Test 추가 개봉 사실을 투명 공시함.
- **핵심 코드 흐름**: `rag/chunkers.py` (`StructureAwareChunker` 2단 서브헤더 복제·단위 상속) → `rag/retrievers.py` (`Kiwi` BM25 + `bge-m3` RRF + `bge-reranker-v2-m3` + Soft Entity Boost) → `rag_v14/build_test200_wide_top3.py` (`focus_table_preserving_excerpt`) → `run_v14_rag_eval.py` (`src.postthink.generate_postthink_answer`).

---

## 6. 최종 시스템 아키텍처 및 End-to-End 코드 흐름

### 6.1 전체 서비스 런타임 흐름 (`src/service/` · `src/rag/crag/` · `web/`)
```mermaid
flowchart LR
    U["사용자 (React 19 SPA)\n?thread=<id> · ?view=docs\n정밀분석(b512g) / 빠른답변(p0lock)"]
    API["FastAPI (src/service/app.py)\nHttpOnly findart_sid 쿠키\nPOST /api/v1/chat/runs (202)\nGET .../stream (Resumable SSE)"]
    ENG["OverlayCorpusEngine\nBase 905(불변) + Overlay SQLite\n단건 증분 임베딩 · corpus_rev"]
    H5["H5 Precision-Span Tool-RAG\nroute → hybrid(BM25+KURE-v3)\n→ Luna 4종 도구(read_lines 등)\n→ span_assembler(표·단위·각주)"]
    LLM["HF Dedicated vLLM (8,192)\nStage 1: qwen3-14b-base (<think>≤512)\nStage 2: v14 LoRA (답변≤768)\n컨텍스트 클램핑 · Cold-Start 재시도"]
    POST["attribution.py & 영속화\n사후 근거 귀속(S1..Sn) · 비공시 단락\nSQLite WAL (DB Thread SSOT)\nLangfuse 6-Span (PII 마스킹)"]

    U -->|"JSON / SSE"| API
    API -->|"ChatRunManager"| ENG --> H5
    H5 -->|"일반인사/근거부족 시 14B 단락"| POST
    H5 -->|"정밀 발췌 (~2,475자)"| LLM --> POST
    POST -->|"SSE id:<seq> + sources + diagnostics"| U
```

### 6.2 공용 계층 핵심 코드 아키텍처 요약 (`docs/architecture.md`)
| 계층 | 주요 모듈 경로 | 핵심 책임 및 설계 포인트 |
| --- | --- | --- |
| **코퍼스 · 기준선 · Post-Think** | `src/corpus.py`, `src/baseline.py`, `src/postthink.py` | Union-Find 전이 그룹 누수 검증(`assert_no_leakage`), SFT 매니페스트·선호쌍 계약 검증, `b512g`/`p0lock` 듀얼 추론기 |
| **공식 평가 · Calibration** | `src/evaluation/{io,constants,catalog,packet,numeric,grading,calibration,reporting}.py`, `scripts/evaluate.py` | 13,315문항 채점표 무결성, 위변조 방지 `request_id`, `pure_llm` 6-앵커 판정, 3단 RAG 분해, `Clean-N`, `human-sheet` |
| **통합 RAG & H5 CRAG** | `src/rag/{parsing,bm25}.py`, `src/rag/crag/{structure_db,chunking,encoders,hybrid_retriever,semantic_indexer,routing_v2,tools_v2,precision_graph,span_assembler}.py` | stdlib BM25 코어 + 905공시 시맨틱 SQLite(`catalog_v2.sqlite3`: 문서 905, 표 2,307, 절 6,176, 행그룹 1,971, 각주 5,721) + LangGraph 6노드 Tool-RAG + 결정론적 표·단위·각주 스팬 조립기 |
| **FastAPI 수직 모듈 백엔드** | `src/service/{config,container,app,dependencies}.py`, `infra/`, `llm/`, `chat/`, `documents/`, `threads/`, `feedback/`, `system/` | `ServiceContainer` Composition Root + 얇은 `app.py` + 6개 도메인 `APIRouter`. **2계층 YAML(`extra="forbid"`) vs 6키 `.env`(`SecretStr`) Fail-Fast 분리**. `ChatRunManager` 백그라운드 Run + `Last-Event-ID` 리플레이. `OverlayCorpusEngine` Base 905 불변 + 단건 증분 CRUD |
| **React 19 Document Studio** | `web/src/components/{FindartChatPortal,FindartSourcePanel,ThinkingPresetToggle,DiagnosticsDrawer,LatencyDetails}.tsx`, `web/src/components/rag/{RagChatWorkspace,RagCitationTree,RagDocumentStudio,RagMarkdown,resumableStream,markdownParser}.ts(x)` | `localStorage` 대화·토큰 완전 폐기(HttpOnly 쿠키 DB SSOT), 새로고침 자동 스트림 재부착, 비연속 발췌 계층 트리(`1-1`, `1-2`) + 끊김 없는 연속 하이라이트 밴드 + 형제 발췌 0ms 점프, 원화 `\80,000`/헤더 없는 표 파싱, 온디맨드 PIN 진단(6-Span·`<think>`·Langfuse 딥링크) |
| **CI · 컨테이너 · 운영 배포** | `Makefile`, `.github/workflows/ci.yml`, `deployment/{Dockerfile.api,compose.production.yaml,Caddyfile.findart.snippet,deploy_my_cloud.sh}` | `uv.lock` 기반 2-stage ARM64 단일 컨테이너(`non-root`, `read_only: true`, `cap_drop: [ALL]`, `mem_limit: 7g`), Caddy `flush_interval -1` SSE 무버퍼링, `paths-filter` 병렬 CI + `make check` |

---

## 7. 발표 Q&A 방어 논리 · 실패/미채택 교훈 · Base 우위 사례 · 20분 발표 스토리보드

### 7.1 심사위원 핵심 질문 예상 ("왜 이렇게 만들었는가?" 8문 8답)
1. **Q. 왜 DPO 대신 Post-Think QLoRA 단일 학습을 선택했나?**
   - 초기 `u_10o0o` `v5_dpo`·4인 SFT 탐색에서 핵심 병목은 "선호 스타일 정렬"이 아니라 **① 4대 형식 오류(누락·단위) 교정과 ② Base 산술·비교 추론 능력(`thinking`) 보존의 충돌**이었음. 2-Stage Post-Think(`-100` 마스킹)가 DPO 없이도 `sft-test-200`에서 **+45문항(+22.5%p, Pass70 95.7%)**을 달성했고, 선호쌍 11쌍+은 후속 정렬 자산으로 완비함.
2. **Q. 왜 2-Stage `b512g`가 느린데도 기본 모드로 채택했나? 지연 문제는 어떻게 풀었나?**
   - `sft-test-200` Oracle에서 `p0lock 105 → b512g 118 (+13, 계산·방향 오류 38→23)`이고, 실배포 RAG `test-200`에서도 `p0lock 114 → b512g 125 (+11)`·`M1`에서 `107 → 125 (+18)`으로 일관된 정확도 우위를 보임. 대신 단일 어댑터의 듀얼 성격을 살려 **일반 사용자 UI에 `정밀 분석(b512g)` / `빠른 답변(p0lock, ~8초)` 토글**을 제공하고, `H5_v6`로 입력 토큰을 75% 줄여 `p0lock` 지연 자체도 `50.8s → 27.9s`(6병렬; 1인 ~8초)로 단축함.
3. **Q. 왜 `chanyeongg3`의 `M1_hybrid_wide_top3`(125/200) 대신 `H5_Balanced_v6`(125/200)를 실서비스 메인으로 채택했나?**
   - 동점처럼 보이지만 **조건이 다름**: `M1`은 52건(26%)에 정답 회사명 오라클을 주입한 2턴 상한(`12,288` Colab 환경, 근거 부족 환각률 **44.4%**)이며, 오라클을 제거한 동일 계열 `Riddlerio A_wide`는 **51.0%(-11.5%p)**였음. 반면 `H5_v6`는 **순수 1턴 · 실배포 `8,192` 실패 0건 · 입력 1,733토큰(-74.9%) · 무환각 기권 80.0% · ARM64 CPU 서빙 적합성**을 모두 충족함.
4. **Q. "기본 모델(Base)이 학습 모델보다 더 나았던 사례"는 무엇이고 왜 발생했나? (발표 필수 항목!)**
   - **사례 ① Oracle `sft-test-200` Pass70 회귀 3건 (`v14 b512g` 67/70 유지, 3건 회귀; `p0lock` 62/70, 8건 회귀)**: SFT가 "완전한 항목·수치 나열" 습관을 학습하면서 간결한 단일 사실 질문에 과잉 부연이나 미세 조건 해석 변화를 일으킴. (초기 장문/압축 교사 `v4`, `Model A~C`, `omission_v3`에서는 이 회귀가 훨씬 심했고, Minimal-Edit·비압축 메타정제·1.4ep로 최소화함.)
   - **사례 ② RAG 환경에서 `Base(p0lock)` vs `v14(p0lock)` / `Exp 2`**: `chanyeongg3` `M1_wide_top3`에서 **`Base(p0lock)` 118 vs `v14(p0lock)` 107(-11)** — `v14`는 Post-Think(`</think>\n\n` 직후 출력) 분포에 맞춰 학습되었기 때문에 10,800자 장문 다중 공시 입력에서 `<think>` 없이 직답(`p0lock`)하면 요구 항목 누락(45건)이 증가함. `b512g`를 켜면 즉시 **125(+18)**로 역전됨. 또한 `kokoball` `fw_top2_off b6000`에서 **`Base 86 vs Exp 2 86`(동률)** — Oracle(+29)에서 이긴 SFT도 BM25 Top-2 저회수 병목 앞에서는 검색 품질에 가려지며, RAG와 결합된 `v14 b512g`(95/200)에서야 SFT+RAG 시너지가 드러남.
5. **Q. 왜 `e5-small`, `bge-reranker` 단독, `QR1+QR3_rrf`, `b896+체크리스트`, `v7 저유사도 컷오프`를 미채택했나?**
   - 전부 **"오프라인/Dev 지표 상승이 실답변 또는 Hold-out Test에서 재현되지 않거나(과적합·지연 2배) 오히려 악화"**되었기 때문 — 사전 등록·Hold-out 검증으로 가차 없이 기각한 사례들(발표 2단 "실패·미채택 시도와 이유"의 핵심 소재!).
6. **Q. Judge 편향이나 Test 누수 위험은 어떻게 통제했나?**
   - ① `document_id` SHA-256 + Union-Find로 Train/Dev ↔ Test 겹침 0건 자동 검증(`check-key`, `assert_no_leakage`).
   - ② `pure_llm` 6-앵커 보정(Acc 95.8%, κ=0.920, FP=0) + `gpt-6-luna` vs `gemini-4-neon` 794건 교차검증(3등급 88.4%, 이진 90.4%) + 200건 이상 사후 사람 블라인드 정정.
   - ③ `M1` 52건 정답 회사 상한, `kokoball`/`chanyeongg3`의 `test-200` 후속 비교 추가 개봉 사실, `FinDartBench` 헤더 5줄 절단 아티팩트(`Clean-N`)를 숨기지 않고 리포트에 투명 공시함.
7. **Q. 발제문서에서 "자율 도구 호출 에이전트는 범위 제외"라고 했는데 `H5 Tool-RAG`는 괜찮은가?**
   - `H5`는 외부 API·임의 행동 에이전트가 아니라, **사전 구축된 로컬 DART 공시 SQLite 카탈로그 내부에서 최대 3스텝으로 정밀 줄 번호 스팬(`line_ranges`)만 발췌하는 결정론적 RAG 검색 파이프라인**이며, 최종 답변은 발제 규격대로 고정 HF vLLM `v14` 모델이 단일 검색 컨텍스트를 받아 생성함(FastAPI 단일 요청 내 RAG + Context + Prompt + LLMOps 4영역 완결).
8. **Q. 현재 한계와 향후 개선 과제는?**
   - ① `b512g` 2-Stage 추론의 14B 지연(1인 20~45초, 6병렬 P50 84초) → vLLM Prefix Caching / Speculative Decoding / 복잡도 기반 자동 라우팅(`v9 arm7g` 아이디어) 실서비스 적용.
   - ② `H5` 앞단 시맨틱 오케스트레이터(`gpt-6-luna`)의 외부 API 의존 → 경량 오픈 모델(Qwen3-4B/8B) 증류로 완전 온프레미스화.
   - ③ 신규 업로드 PDF의 실시간 LLM 시맨틱 태깅 비동기 파이프라인 확장(현재 Overlay는 결정론적 폴백 태깅).

### 7.2 20분(시연 포함) 발표 자료(PDF) 권장 스토리보드 (16장 구성안)
> 권장 시간 배분: **발표 15분 (슬라이드 1~12, 14~16) + 녹화 시연 4분 (슬라이드 13) + 여유 1분 = 20분**

| 슬라이드 | 발표 4단 | 제목 (핵심 메시지) | 넣을 핵심 시각자료 · 수치 |
| :---: | :---: | --- | --- |
| **1** | 표지 | **FinDart QA — DART 기업 공시 SFT · Precision-Span RAG 챗봇** | 팀명(3팀 삼강오륜), 4인 이름·역할, 핵심 성과 배지(`SFT +22.5%p`, `RAG 62.5%`, `8,192 초과 0건`) |
| **2** | 1. 소개 | **문제 정의: 왜 기업 공시 QA가 어려운가?** | FinDartBench 도메인 특성(표 76.8%, 회사명 누락 65.9%, 단위 분리 52.9%) + **"지식은 RAG, 습관은 SFT"** 철학 |
| **3** | 1. 소개 | **팀 협업 체계 & 4인 역할·기여 한눈에 보기** | `experimentals/`→`src/` 승격 규칙, PR 48건·커밋 298건 타임라인, 4인 핵심 산출물 매트릭스 |
| **4** | 2. 과정 | **데이터 포렌식: 원천 결함 4가지를 찾아내다** | ① 동일 지문 70건 중복(1,129문항 격리, 겹침 0) ② `doc_id` 117건 충돌 ③ **HF 43분 커밋 5줄 헤더 절단 포렌식(`Clean-N`)** ④ 채점표 5문항 정정 |
| **5** | 2. 과정 | **공정 평가 하네스: 13,315 채점표 & Pure LLM Judge 보정** | 5대 평가 세트 격리도, 3등급·9종 오류 태그, 6-앵커 Calibration(**Acc 95.8%, κ=0.920, FP=0**), 3단 RAG 분해, Dual-Judge 일치율 90.4% |
| **6** | 2. 과정 | **출발점 고정: SFT 전 탐색 & 공식 기준선 Lock (`P0+greedy`)** | 4인 초기 탐색 비교(V0→V6 `+7%p`, FW `22→50/80`, Riddlerio 잘림 `25.5→5%`), `P0+greedy` 69.5% & **4대 약점 표적 도넛/막대 차트** |
| **7** | 2. 과정 | **SFT 실패와 돌파구 ①: 왜 초기 SFT는 모두 실패했는가?** | 4인의 1차 회귀 사례(`v2~v4`, `Model A~C`, `omission_v1/v3`, `Exp1 Ep3`) + **Riddlerio 4대 오류 분해("형식만 교정, 추론은 못 고침")** + Minimal-Edit(`Model E`, `Exp 2`) 돌파 |
| **8** | 2. 과정 | **SFT 실패와 돌파구 ②: 2-Stage Post-Think QLoRA (`v14`)** | `-100` 마스킹 + `disable_adapter()` 2단계 다이어그램, 무누수 529건(Oracle 419+RAG 110), **`sft-test-200` 4인 최종 비교표 (`P0 73 → Exp2 102 → v14 p0lock 105 → minedit 114 → v14 b512g 118, +22.5%p`)** |
| **9** | 2. 과정 | **실패·미채택 시도 모음 (사전 등록·Hold-out 검증의 힘)** | 기각 6선 표: `e5-small`/단독 리랭커, 청크 혼입(`CH800`), `QR1+QR3_rrf`, `b896+체크리스트`(동률·지연 2배), `v7` 저유사도 컷오프, `M1` 52건 오라클 상한 |
| **10** | 3. 결과 | **STEP 5: 실배포 `8,192` 벽을 넘은 `H5 Precision-Span RAG`** | `H0`(9,867자, 66건 초과) vs `H5_v6`(시맨틱 SQLite + 4종 도구 + 표·단위·각주 스팬 조립, **2,475자 `-74.9%`**, 초과 **0건**), 4인 `test-200` 정량 비교표 & 6축 채택 매트릭스 |
| **11** | 3. 결과 | **동일 화면 정성·정량 비교: Base vs 학습(`v14`) vs 원문** | 실제 공시 질문 2~3건(수치·단위·계산·근거부족 기권)에 대한 `Base(P0)` vs `v14(p0lock/b512g)` vs 원문 근거 대조 카드 + `H0(84) → H5 p0lock(114) → H5 b512g(125)` 개선/유지/악화 쌍대 집계 |
| **12** | 3. 결과 | **최종 시스템 아키텍처 & 프로덕션 배포 (`my-cloud` ARM64)** | End-to-End 흐름도(FastAPI 수직 모듈 · Resumable SSE · Overlay Document Studio · HttpOnly DB SSOT · 2계층 YAML/6키 `.env` · HF vLLM 가드 · Langfuse 6-Span) |
| **13** | 3. 결과 | **[녹화 시연 4분] FinDart QA 라이브 워크플로 & Langfuse** | 시연 시나리오: ① 정밀 분석(`b512g`) vs 빠른 답변(`p0lock`) ② 계층 근거 트리(`1-1`, `1-2`)·원문 하이라이트 점프 ③ Document Studio 신규 공시 업로드 즉시 검색 ④ 점검 모드(지연 분해·`<think>`·**Langfuse 6-Span Trace**) |
| **14** | 4. 회고 | **솔직한 분석: Base가 더 나았던 사례 & 테스트 공정성 공시** | ① Pass70 회귀 3건 ② `M1` 장문에서 `v14(p0lock)` < `Base` 원인(Post-Think 분포) 및 `b512g` 역전 ③ `kokoball` BM25 RAG에서 `Base 86 = Exp2 86` 교훈 ④ `M1` 상한·Test 개봉·`Clean-N` 투명 보고 |
| **15** | 4. 회고 | **팀원별 배운 점 · 한계 · 향후 로드맵** | 4인 핵심 회고 1줄씩 + 향후 과제 3가지(복잡도 자동 라우팅 지연 최적화, 시맨틱 오케스트레이터 온프레미스 증류, 실시간 업로드 시맨틱 태깅) |
| **16** | 부록 | **제출 · 재현 체크리스트 (HF 40자리 SHA · 선호쌍 · 실행 명령)** | `aicampusLLM/team03 @ 622d4cd8`, Colab L4 복원 링크·실답변, 선호쌍 11쌍+ 링크, `make setup && make dev && make check` |

### 7.3 시연 녹화 영상 필수 체크리스트 (발표회 안내 기준 · 상세 대본: [`docs/demo-recording-guide.md`](../docs/demo-recording-guide.md))
- [ ] **FastAPI 검색 + 학습 모델 Endpoint(`aicampusLLM/team03` `v14`) 호출** 화면 포함
- [ ] **근거 원문 출처(`RagCitationTree` + 우측 공시 원문 하이라이트)** 및 **처리 시간 분해(`LatencyDetails`: 검색/Luna vs 생성/TTFT·Decode)** 표시
- [ ] **`정밀 분석(b512g)` vs `빠른 답변(p0lock)`** 전환(실측 `6.0~7.6초`) 및 **가드레일 3종(일상 발화 `0.75초` · 모호 역질문 `0.73초` · 무환각 기권 `5.3초`)** 시연
- [ ] **Document Studio 증분 반영** (`저장 및 반영` 실측 `0.81초` → 즉시 검색·답변 `4.5초`, Base 905건 무손상 원복) 및 **새로고침(F5) Resumable SSE 자동 복구** 시연
- [ ] **Langfuse 대시보드 실제 Trace 화면** (모델 버전 `qwen3-14b-postthink-v14`, 6단계 스팬, 입출력 PII 마스킹, 처리 시간, 오류 여부 확인)
- [ ] **12/11(금) 오전 2시 전** LMS에 PPT/PPTX + PDF + 시연 영상 업로드 완료 검증
