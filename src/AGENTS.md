# src/AGENTS.md

`src/`는 검증·채택이 끝난 **팀 공용 계약 계층**만 포함한다.

- **조기 승격 금지**: 실험성 튜닝·샘플링·임시 CLI 스크립트는 `experimentals/<github-id>/<track>/`에 먼저 구현하고, 검증 및 합의 후에만 `src/`로 승격한다.
- **도메인 패키지 통합**: 기존 단일 모듈과 같은 도메인 기능을 추가·승격할 때는 형제 모듈·패키지(`<domain>_*`)를 옆에 늘리지 말고 기존 모듈을 패키지로 승격·통합한다(`__init__.py`로 하위 호환 유지).
- **의존성 방향 & DAG**: `src/`는 `experimentals/`를 절대 import하지 않으며(`tests/test_repo_conventions.py`로 자동 검사), 최상위 도메인 경계·비순환 의존성 DAG와 `src/rag/`의 stdlib-only 코어(`parsing`·`bm25` ↔ `crag` 분리) 원칙은 코드 리뷰로 준수한다.
- **Private 크로스-임포트 금지**: `src/` 내부 모듈 간 밑줄(`_`) 시작 private 심볼 임포트를 금지한다. 공유가 필요하면 공개 API로 승격한다.
- **서비스 모듈 아키텍처 (`src/service/`)**: 외부 IoC 없이 `container.py`(`ServiceContainer` Composition Root)·`dependencies.py`(`Annotated`/`Depends` 주입·보안 가드)·얇은 `app.py`(중앙 `add_exception_handler`·6개 도메인 `APIRouter` 등록)로 진입 계층을 두고, 도메인 코드를 `infra/`, `chat/`(`events.py` 리프 격리), `documents/`, `threads/`, `feedback/`, `system/` 패키지로 수직 분리한다(구 평면 shim 금지).
- **파사드 최소화 & 채점 호환**: `src/evaluation/` 수정 시 `from src.evaluation import ...` 및 등록된 하위 호환 파사드(`src/evaluation_reports.py`, re-export 전용) 계약을 유지하되, 신규 파사드를 임의로 추가하지 않는다.
- **설정·비밀·런타임 경계**: 서비스 설정(`src/service/config.py`)은 2계층 YAML(`configs/service/*.yaml`, `extra="forbid"`)과 6키 비밀 전용 `.env`만 허용하며, 런타임 상태는 `runtime/`에 둔다.
- **한국어 주석·docstring**: `src/`, `tests/`, `tests_service/`의 모든 모듈·함수·클래스 docstring과 `#` 주석은 한국어로 작성한다.
- **수정 후 필수 검증 및 Doc Ownership**: `uv run python -m unittest discover -s tests -v`, `uv run python -m unittest discover -s tests_service -v`, `make check`(`make lint` 포함)를 통과한다. `docs/architecture.md`는 모듈 책임·공개 API/스키마/설정 계약 변경 시에만, `README.md`는 최상위 구조·실행/검증 명령·필수 설정·문서 인덱스 변경 시에만 갱신하며 UI 폴리싱·파서 엣지케이스·내부 리팩토링은 생략한다(append-only 누적 금지).
