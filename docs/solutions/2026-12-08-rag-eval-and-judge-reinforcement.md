# Compound Learnings — ralph/rag-eval-and-judge-reinforcement

- **Date:** 2026-12-08
- **Branch:** `ralph/rag-eval-and-judge-reinforcement`

## Codebase Patterns
- 샌드박스 환경에 `HTTP_PROXY`가 설정되어 있으므로 로컬 `HTTPServer` 모의 테스트 실행 시 `NO_PROXY=127.0.0.1,localhost python3 -m unittest discover -s tests -v`를 사용한다.
- `tests/test_repo_conventions.py`가 `src/`, `scripts/`, `tests/`의 모든 주석(`#`)과 docstring이 한국어인지 자동 검사한다.
- git worktree에는 gitignored `data/` 디렉터리가 기본 부재하므로, `test_tracked_markdown_relative_links_resolve`는 `data/` 하위 산출물 경로를 건너뛰고 추적 파일만 검증한다.

## Story Learnings
- **US-001**: 샌드박스에서 로컬 모의 HTTP 테스트는 `NO_PROXY=127.0.0.1,localhost` 필요.
- **US-002**: _score_case()에 stripped_header_artifact 불리언을 저장하면 compare()가 packet 없이도 clean_subset을 정확히 집계하며 구형 score.json과도 .get(..., False)로 호환됨.
- **US-003**: 표 머리글(prefix)의 질의 토큰 점수를 슬라이딩 윈도우 합계에 포함해야 헤더와 일치하는 질의어가 많은 표에서도 하단 목표 행 구간이 안정적으로 선택됨.
- **US-004**: select-dev-ids에서 --exclude-ids가 protected_groups(calibration 등)와 겹칠 수 있으므로 assert_no_leakage([], selected)로 보호 그룹을 검증하고 제외 공시 그룹 비중복은 별도 검증해야 함.

## Evaluator Findings
- **[Minor][quality] `tests/test_rag_eval_cli.py:205-229`** — The group-level leakage and artifact assertions run only when data/prepared/rag_documents.jsonl exists, so on a clean checkout only the id-level checks run -> Accept as is, or document that prepare_findart.py must run first for the full invariant check
- **[Minor][spec] `experimentals/u_10o0o/sft/pipeline/report.md (commit 0b95569)`** — This file shows up in base...HEAD, but the change is a human commit made before the Ralph run started, not a Ralph edit -> Informational only; confirm the human commit was intended to sit on this branch
- **[Minor][quality] `tests/test_repo_conventions.py:139-146`** — Links into data/experiments and data/evaluation are skipped even when the target exists locally -> Matches the spec; listed for awareness

## AGENTS.md Promotion Candidates
- [ ] 샌드박스 환경에 `HTTP_PROXY`가 설정되어 있으므로 로컬 `HTTPServer` 모의 테스트 실행 시 `NO_PROXY=127.0.0.1,localhost python3 -m unittest discover -s tests -v`를 사용한다.
- [ ] `tests/test_repo_conventions.py`가 `src/`, `scripts/`, `tests/`의 모든 주석(`#`)과 docstring이 한국어인지 자동 검사한다.
- [ ] git worktree에는 gitignored `data/` 디렉터리가 기본 부재하므로, `test_tracked_markdown_relative_links_resolve`는 `data/` 하위 산출물 경로를 건너뛰고 추적 파일만 검증한다.
