# FinDartBench 프롬프트 튜닝 오답 유형 분석 (`error_analysis.md`)

- **생성 시각 (UTC)**: `2026-12-03T03:14:05.865021+00:00`
- **채점 기준**: `findart_base_v1` (3등급: 완전 충족 / 부분 충족 / 미흡 + 판정 보류, 9개 공식 오류 태그)
- **최종 선정 후보**: `V6`

## 1. 버전별 공식 오류 태그 집계 (`V0 → V6`)

| 버전 | 추가 기술 | 완전 충족 | 부분 충족 | 미흡 | 보류 | 요구 항목 누락 | 대상 행 누락 | 대상·계정 혼동 | 사건·기간 혼동 | 단위·환산 오류 | 계산·방향 오류 | 지문 밖 주장 | 근거 한계 처리 오류 | 기타 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V0 | Baseline | 48 | 21 | 30 | 1 | 22 | 1 | 4 | 5 | 1 | 4 | 12 | 2 | 0 |
| V1 | Role Prompting | 43 | 23 | 33 | 1 | 18 | 1 | 3 | 4 | 3 | 6 | 14 | 5 | 2 |
| V2 | Grounding | 48 | 19 | 31 | 2 | 27 | 1 | 1 | 4 | 3 | 7 | 5 | 3 | 1 |
| V3 | Constraint Prompting | 43 | 22 | 33 | 2 | 22 | 2 | 1 | 4 | 2 | 8 | 13 | 4 | 0 |
| V4 | Step-by-step | 46 | 17 | 36 | 1 | 23 | 2 | 4 | 3 | 1 | 7 | 8 | 4 | 1 |
| V5 | Few-shot | 51 | 13 | 35 | 1 | 25 | 1 | 1 | 3 | 1 | 7 | 6 | 4 | 1 |
| V6 | Self-verification | 56 | 10 | 34 | 0 | 22 | 1 | 1 | 4 | 1 | 5 | 2 | 7 | 1 |

## 2. Baseline(`V0`) 대비 최종 후보(`V6`) 오류 유형 변화

| 오류 유형 | V0 건수 | V6 건수 | 증감 | 해석 |
| --- | ---: | ---: | ---: | --- |
| 요구 항목 누락 | 22 | 22 | 0 | 유지 |
| 대상 행 누락 | 1 | 1 | 0 | 유지 |
| 대상·계정 혼동 | 4 | 1 | -3 | 개선 |
| 사건·기간 혼동 | 5 | 4 | -1 | 개선 |
| 단위·환산 오류 | 1 | 1 | 0 | 유지 |
| 계산·방향 오류 | 4 | 5 | +1 | 악화 |
| 지문 밖 주장 | 12 | 2 | -10 | 개선 |
| 근거 한계 처리 오류 | 2 | 7 | +5 | 악화 |
| 기타 | 0 | 1 | +1 | 악화 |

## 3. 최종 후보(`V6`) 잔존 오답 분석 (총 44건)

### 잔존 오류 태그 상위 분포

- **요구 항목 누락**: 22건
- **근거 한계 처리 오류**: 7건
- **계산·방향 오류**: 5건
- **사건·기간 혼동**: 4건
- **지문 밖 주장**: 2건
- **기타**: 1건
- **대상·계정 혼동**: 1건
- **단위·환산 오류**: 1건
- **대상 행 누락**: 1건

### 대표 잔존 오답 문항 (최대 15건)

| QID | 등급 | 주요 오류 태그 | 채점 사유 |
| ---: | :---: | --- | --- |
| 1169 | 부분 충족 | 요구 항목 누락 | coverage=sufficient, grounding=grounded, issues=f1:missing |
| 1618 | 미흡 | 기타 | coverage=sufficient, grounding=unsupported_core |
| 1626 | 미흡 | 대상·계정 혼동 | coverage=sufficient, grounding=unsupported_core, issues=f1:missing,f2:wrong |
| 1644 | 부분 충족 | 요구 항목 누락 | coverage=sufficient, grounding=grounded, issues=f1:missing |
| 1869 | 미흡 | 계산·방향 오류 | coverage=sufficient, grounding=grounded, issues=f1:wrong |
| 1874 | 미흡 | 요구 항목 누락 | coverage=sufficient, grounding=grounded, issues=f1:missing |
| 1881 | 미흡 | 요구 항목 누락 | coverage=sufficient, grounding=grounded, issues=f1:missing,f2:missing,f3:missing |
| 1885 | 미흡 | 요구 항목 누락 | coverage=sufficient, grounding=grounded, issues=f1:missing,f2:missing |
| 1900 | 부분 충족 | 요구 항목 누락 | coverage=sufficient, grounding=grounded, issues=f1:missing,f2:missing,f3:missing,f5:missing |
| 2346 | 미흡 | 계산·방향 오류 | coverage=sufficient, grounding=grounded, issues=f1:wrong |
| 2355 | 미흡 | 요구 항목 누락 | coverage=sufficient, grounding=unsupported_minor, issues=f1:missing,f2:missing |
| 2940 | 미흡 | 근거 한계 처리 오류 | coverage=sufficient, grounding=unsupported_core, issues=f2:wrong |
| 3660 | 미흡 | 요구 항목 누락 | coverage=sufficient, grounding=grounded, issues=f1:missing |
| 3922 | 미흡 | 사건·기간 혼동 | coverage=sufficient, grounding=unsupported_core, issues=f1:wrong,f3:wrong |
| 3928 | 미흡 | 근거 한계 처리 오류 | coverage=sufficient, grounding=unsupported_core, issues=f1:wrong,f2:wrong |

## 4. 후속 개선 시사점 (SFT 및 RAG 연계)

- 프롬프트 튜닝으로 해소된 오류(규칙·단위·근거 준수)와 달리, 잔존 오답(복합 계산·표 다중 행 누락·미세 기간 혼동)은 후속 **QLoRA SFT 학습 데이터** 및 **Preference Pair** 구성의 직접적인 타깃으로 활용한다.
