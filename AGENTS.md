# AGENTS.md — FinDart QA Repository Rules

상세 배경과 절차는 `docs/`를 따르며, 아래 규칙은 모든 에이전트 작업에 항상 우선 적용한다.

## 1. 검증 명령 (저장소 루트 기준)
- 전체 검증(린트·타입체크·빌드·전체 테스트·채점표): `make check` (`make lint`, `make test-e2e` 개별 실행 가능)
- 공용 회귀·서비스 테스트: `uv run python -m unittest discover -s tests -v`, `uv run python -m unittest discover -s tests_service -v`
- 데이터·채점표 무결성 검증: `uv run python scripts/evaluate.py check-key`
- 개인 트랙 테스트: `uv run python -m unittest discover -s experimentals/<github-id>/<track>/tests -v`
- **클린 git worktree 부트스트랩**: 새 worktree에는 gitignored 자산(`data/`, `web/node_modules`, `web/dist`)이 없으므로 `make check` 전 메인 저장소의 `data/` 심볼릭 링크 후 `npm --prefix web ci --offline && npm --prefix web run build`를 실행한다.

## 2. 디렉터리 경계 및 승격 원칙 (Strict)
- **개인 실험 선행**: 검증·팀 합의 전 실험 코드(SFT, RAG, 새 프롬프트, Judge Calibration 등)는 반드시 `experimentals/<github-id>/<track>/` 아래에만 작성한다.
- **공용 계층 보호**: 사용자가 명시적으로 공용 승격·리팩토링을 요청하거나 검증 및 팀 합의가 끝난 항목만 `src/`, `configs/`, `scripts/`, `web/`, `deployment/`에 반영한다. `web/` 수정 시 [DESIGN.md](DESIGN.md)와 [web/AGENTS.md](web/AGENTS.md)를 따른다.
- **공용 코드 재사용**: 데이터 격리(`src/corpus.py`), 기준선/Oracle 빌더(`src/baseline.py`), 채점 계약(`src/evaluation/`)은 복제하지 말고 `src/`에서 직접 import한다. `src/`, `scripts/`, `tests/`, `tests_service/`는 절대 `experimentals/`를 import하지 않는다.
- **코어 계층 · 지연 노출 경계**: `tests/`는 stdlib-only를 유지하고, `src/rag/crag/` 내부 모듈은 `src.rag` 루트 대신 `src.rag.parsing`을 직접 import한다. `src/service/__init__.py`·`app.py`·`infra/__init__.py`는 `__getattr__` 지연 노출을 유지해 테스트 import 시 fail-fast·순환 초기화를 방지한다.
- **개인 트랙 표준 구성**: `configs/`, `notebooks/`(얇은 실행 진입점), 역할별 `*.py`, `tests/`, `report.md`([표준 양식](docs/team-rules.md#개인-실험-reportmd-표준-템플릿)).

## 3. 산출물 · 보안 · 범위 경계
- **산출물·런타임 분리 (Git 제외)**: 팀 공식 평가 결과는 `data/evaluation/<run_id>/`, 개인 실험 산출물은 `data/experiments/<github-id>/<run_id>/`, 서비스 런타임(SQLite·벡터 캐시)은 `runtime/`에만 저장한다.
- **설정(YAML)·비밀(`.env`) 2계층 계약**: 비민감 서비스 설정은 `configs/service/{base,local,production,test}.yaml`에만 두고, `.env`는 `FINDART_ENV`와 5종 비밀(`HF_CALL_TOKEN`, `OPENAI_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `DEBUG_PIN`) 6키만 허용한다.
- **Git 추적 제한**: 소스 코드, 경량 설정(`configs/`), 고정 ID 배열, 요약 `report.md`만 추적한다.
- **보안 & 서비스 범위**: 접근 토큰·인증정보·개인정보(PII)는 코드·로그·문서에 커밋하지 않는다. 서비스 시연 범위는 검색+모델 답변+출처 반환까지며 자율 도구 호출 에이전트는 범위 외다.
- **HTTP · 비동기 클라이언트 위생**: 공용 OpenAI 클라이언트는 주변 `OPENAI_BASE_URL`을 읽지 않고 명시 `base_url`과 루프백(`src.evaluation.is_loopback_url`) 시 `httpx.(Async)Client(trust_env=False)`만 사용한다. `AsyncOpenAI`·`asyncio.Semaphore`는 실행 중인 이벤트 루프별로 바인딩하고, 중첩 async generator는 `contextlib.aclosing`으로 취소 시 세마포어를 즉시 해제한다.

## 4. 데이터 누수 금지 & 팀 고정 Lock (절대 불변)
- **Test 풀 격리**: `data/prepared/qa_test_candidates.jsonl`, `configs/evaluation/v1/sets/test.json`, `test-200.json`, `sft-test-200.json`의 문항·지문은 학습·Dev·하이퍼파라미터·Judge Calibration 튜닝에 절대 사용하지 않는다.
- **SFT 기준선 Lock** ([configs/sft-baseline/v1.json](configs/sft-baseline/v1.json)): `unsloth/Qwen3-14B-unsloth-bnb-4bit` (`46105e24`), `P0` 프롬프트, `greedy` (`thinking=false`), `NVIDIA L4`, `batch_size=1`, `r<=16`.
- **배치 평가 · 캐시 불변 격리**: `reporting.compare` 호환을 위해 실행별 메타는 `protocol`이 아닌 최상위 `run_metadata`에 두고, 서비스 전용 기능(`service_mode=True`·`prec-v2-svc`·Overlay)이 `batch_eval` 캐시·벡터 해시·프롬프트를 변경하지 않도록 격리한다.

## 5. 작업 완료 전 필수 체크
- **한국어 주석 규약**: `src/`, `scripts/`, `tests/`, `tests_service/` 및 활성 개인 트랙의 코드 주석(`#`)과 docstring은 한국어로 작성하는 것을 권장한다(코드 리뷰 기준).
- **행위 중심 테스트 (Change-Detector 금지)**: 테스트는 공개 계약과 핵심 불변식만 검증하고, 운영 YAML 변동 리터럴·배포/CI 문구 grep·CSS 클래스 정규식·중복 private 헬퍼 검증은 작성하지 않는다.
- `src/`/`scripts/`/`configs/`/`web/`/`deployment/` 수정 시 `make check` 통과를 확인한다.
- **Doc Ownership 경계 (append-only 누적 금지)**: `README.md`는 최상위 구조·실행/검증 명령·필수 설정·문서 인덱스 변경 시에만, `docs/architecture.md`는 모듈 책임·공개 API/스키마/설정 계약 변경 시에만 갱신한다(단순 UI/CSS 폴리싱·파서 엣지케이스·내부 리팩토링은 생략).
- 문서 링크·파일 경로 변경 시 깨진 상대경로·`#anchor` 마크다운 링크가 없는지 확인.

## 참고 문서
- [협업·승격 규약](docs/team-rules.md) · [아키텍처](docs/architecture.md) · [데이터·평가 규약](docs/evaluation.md) · [디자인 시스템](DESIGN.md)
- [SFT 기준선](docs/sft-baseline.md) · [SFT 실험 가이드](docs/sft-experiment-guide.md) · [채점 기준](docs/judge.md) · [채점 CLI](docs/train-dev-grading.md) · [배포 가이드](deployment/README.md)
