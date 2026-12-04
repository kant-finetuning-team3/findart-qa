# src/AGENTS.md

`src/`는 검증·채택이 끝난 **팀 공용 계약 계층**만 포함한다.

- **조기 승격 금지**: 실험성 튜닝·샘플링·임시 CLI 스크립트는 `experimentals/<github-id>/<track>/`에 먼저 구현하고, 검증 및 합의 후에만 `src/`로 승격한다.
- **의존성 방향**: `src/`는 `experimentals/`를 절대 import하지 않는다.
- **채점 하위 호환**: `src/evaluation/` 수정 시 `from src.evaluation import ...` 및 `src.evaluation_reports` 파사드 계약을 유지한다.
- **한국어 주석·docstring**: 모든 모듈·함수·클래스 docstring과 `#` 주석은 한국어로 작성한다.
- **수정 후 필수 검증**: `python3 -m unittest discover -s tests -v` 및 변경된 구조가 있으면 `docs/architecture.md`·`README.md` 동시 갱신.
