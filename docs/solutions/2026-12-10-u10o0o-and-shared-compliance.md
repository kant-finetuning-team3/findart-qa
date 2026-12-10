# Compound Learnings — ralph/u10o0o-and-shared-compliance

- **Date:** 2026-12-10
- **Branch:** `ralph/u10o0o-and-shared-compliance`

## Codebase Patterns
- `reporting.compare(base, candidate)` checks `base["protocol"] == candidate["protocol"]`, so per-run metadata (`run_id`, `code_commit`, `model_meta`, `ids_sha256`) must live in top-level `run_metadata`, not inside `protocol`.
- `packet()` / `verify_packet()` should only include/validate `protocol["pure_judge_prompt"]` when `(cfg_dir / "pure_judge.md").is_file()` so custom test config dirs without `pure_judge.md` remain backward-compatible.
- Fresh git worktrees lack `web/node_modules` and `data/prepared/`; run `npm --prefix web ci --offline` and symlink `data/prepared` to the main repo's `data/prepared` before `make check`.
- `sft/pipeline/tests/test_pipeline.py` also reads `data/experiments/u_10o0o/u_10o0o_sft_v5_clean/.../predictions.jsonl`; symlink that directory from the main repo in fresh worktrees.
- `tests/` suite is strictly stdlib-only (no third-party imports like `yaml`), so keep convention checks in `tests/test_repo_conventions.py` stdlib-only.

## Story Learnings
- **US-001**: `compare()`의 `protocol` 동등성 제약으로 인해 실행별 메타데이터는 `run_metadata` 최상위 필드로 분리해야 안전하다.
- **US-002**: `test_active_python_comments_and_docstrings_are_korean`은 멀티라인 `#` 주석도 줄 단위로 한국어 포함 여부를 검사하므로 영문 식별자 나열 줄에도 한국어 설명을 함께 적어야 한다.
- **US-003**: `run_retrieval_sweep.write_run_metadata()`를 공용 `build_run_metadata()` 래퍼로 두면 5개 runner가 일관된 `run.json` 계약을 공유하면서 단위 테스트가 간결해진다.
- **US-004**: `test_tracked_markdown_relative_links_resolve`는 `archive/` 내부 `.md` 파일의 상대 파일 링크도 검사하므로 디렉터리 깊이가 바뀌는 이관(`judge_calibration` 3→4단계) 시 상위 경로(`../../../`→`../../../../`)를 함께 갱신해야 한다.
- **US-005**: PEP 420 namespace package로 `from experimentals.u_10o0o.sft.pipeline import <mod> as <alias>`를 쓰면 `import <mod> as <alias>` 테스트 호출부까지 `sys.path` 없이 호환된다.
- **US-006**: `Makefile check` 동기화 검사는 전제 타깃(`lint`, `web-build`, `verify-hf-mock`)의 레시피를 재귀 전개해야 하며, `tests/`는 stdlib-only로 유지해 외부 의존성 없이 동작하게 한다.

## Evaluator Findings
- **[Minor][spec] `docs/evaluation.md:41`** — 문서에는 build_run_metadata 계약 키가 `created_at_utc`로 적혀 있지만, 실제 구현(src/evaluation/io.py:160)과 테스트는 `created_at` 키를 씁니다. -> 문서의 키 이름을 `created_at`으로 고쳐 코드와 일치시켜야 합니다.
- **[Minor][quality] `scripts/prepare_rag_eval.py:298`** — BM25RetrieverAssembler의 private 속성 `assembler._baseline`에 직접 접근합니다. 현재 private-import 가드 테스트는 이 패턴을 잡지 못합니다. -> src.baseline.load_baseline()['prompt_id']를 사용하거나, 공개 접근자를 통해 prompt_id를 얻어야 합니다.

## AGENTS.md Promotion Candidates
- [x] `reporting.compare(base, candidate)` checks `base["protocol"] == candidate["protocol"]`, so per-run metadata (`run_id`, `code_commit`, `model_meta`, `ids_sha256`) must live in top-level `run_metadata`, not inside `protocol`.
- [x] `packet()` / `verify_packet()` should only include/validate `protocol["pure_judge_prompt"]` when `(cfg_dir / "pure_judge.md").is_file()` so custom test config dirs without `pure_judge.md` remain backward-compatible.
- [x] Fresh git worktrees lack `web/node_modules` and `data/prepared/`; run `npm --prefix web ci --offline` and symlink `data/prepared` to the main repo's `data/prepared` before `make check`.
- [x] `sft/pipeline/tests/test_pipeline.py` also reads `data/experiments/u_10o0o/u_10o0o_sft_v5_clean/.../predictions.jsonl`; symlink that directory from the main repo in fresh worktrees.
- [x] `tests/` suite is strictly stdlib-only (no third-party imports like `yaml`), so keep convention checks in `tests/test_repo_conventions.py` stdlib-only.
