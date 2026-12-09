# Dev 100 `FW` 문맥 예산 확대 실험 — 사전 등록 (결과 보기 전 고정)

- **기록 시각**: `2026-12-08` (새 조건 추론 실행 중, 답변·채점 열람 전)
- **가설**: `fw_top2_off`에서 정답 문서가 들어갔는데도 틀린 긴 문서(`411, 984, 1684, 2440, 5623, 7814, 11875, 12228, 14362`)는 `FW` 압축이 근거를 잘라서 생긴 손실이다. 예산을 넓히면 회수된다.

## 조건 (바꾼 변수 1개 = 문맥 예산)

| 항목 | 기준 (`b3400`) | 후보 (`b6000`) |
| --- | --- | --- |
| 동결 파일 | `dev_fw_top2_off_frozen.jsonl` (재현 `100/100` 동일) | `dev_fw_top2_off_b6000_frozen.jsonl` |
| 예산 | `token_budget=3400`, `char_budget=5200` (문서당 약 `1,700`토큰·`3,800`자) | `token_budget=6000`, `char_budget=18000` (문서당 `3,000`토큰·`9,000`자) |
| 공통 고정 | 모델 `kokoball_sft_exp2_v1`, `fw_top2_off`, `P0`, `greedy`(`temperature=0`, `seed=42`), `max_tokens=1024`, `enable_thinking=False`, 같은 `Dev 100` ID | 동일 |
| 검색 결과 | 문서·순서 `100/100` 동일, `gold_hit 70` | 동일 (지문 바뀐 문항 `87`, 최대 입력 `6,247`토큰) |

## 채점 (같은 Judge, 블라인드 짝 채점)

- 두 조건의 답을 **같은 Judge**가 한 묶음 안에서 무작위 순서·익명 ID로 채점한다(이전 `antigravity` 점수와 Judge를 섞지 않음).
- Judge: `pure_llm` 프롬프트(`configs/evaluation/v1/pure_judge.md`) + 6-anchor(`calibration-anchors.json`), 모델 `claude-opus-5-5` 하위 에이전트(self-judge, 사람 판정 `0`건).
- 지문·답이 완전히 같은 짝은 한 번만 채점해 두 조건에 같은 판정을 쓴다.
- 산출: `evaluate.py prepare → score → compare --scope pipeline`.

## 채택 기준 (사전 고정)

1. 같은 Judge 기준 `완전 충족` 순증가 **`+3` 이상** (`b6000 - b3400`)
2. `b3400` 완전 충족 → `b6000` 비완전 회귀 **`2`건 이하**
3. `finish_reason="length"` 잘림 **`0`건**, 호출 실패 **`0`건**
4. 지연 P95 **`35초` 이하**

- 하나라도 미달하면 현행 `b3400` 유지.
- **대조군**: 지문이 바뀌지 않은 `13`문항은 답도 같아야 한다(다르면 Endpoint 비결정성으로 기록).
- **반복 제한**: `Dev 100` 추가 튜닝은 이 실험 1회로 끝낸다. 결과가 좋아도 예산 값 재탐색은 하지 않는다.
