"""FinDart QA 공용 평가 패키지 (공식 채점·리포팅 계약).

패키지 계층 구성:
- ``io``: 런타임 불변식 검사, SHA-256 해싱, 원자적 JSON/JSONL 입출력
- ``constants``: 경로, 등급 라벨, 단위 테이블, 지연 정책·프롬프트 로더
- ``catalog``: 코퍼스 로딩, 분할 ID, 정답키 및 누수 검증
- ``packet``: 생성 메타 정규화, 입력 문맥 출처 검증, 위변조 방지 패킷
- ``numeric``: 금융 수치, 단위, 금액 환산, 반올림 결정론적 검증
- ``grading``: 인용 근거 검증 및 규칙 기반 / 순수 LLM 최종 등급 산출
- ``calibration``: 순수 LLM Judge 보정 패널 관리, Few-shot 앵커 선정 및 게이트 일치율 검증
- ``reporting``: 사람 검수 시트, 진단 태그, 점수 집계, 쌍비교

``src.evaluation`` import 시 ``policy.json``이나 ``judge.md``/``pure_judge.md``를 즉시 읽지 않고,
``POLICY``, ``PROMPT``, ``PURE_PROMPT``는 PEP 562 ``__getattr__``를 통해 최초 접근 시 지연 로딩한다.
"""

from __future__ import annotations

from typing import Any

from .calibration import (
    DEFAULT_CALIBRATION_THRESHOLDS,
    cohens_kappa,
    compare_calibration_reports,
    evaluate_calibration,
    load_calibration_panel,
    normalize_calibration_row,
    render_calibrated_prompt,
    select_calibration_anchors,
    select_calibration_subset,
    split_anchors_and_eval_panel,
)
from .catalog import (
    candidate_questions,
    check_catalog,
    check_key,
    checked_ids,
    corpus,
    default_ids,
    select_key,
    validate_item,
)
from .constants import (
    ALIASES,
    AMOUNT,
    CATALOG,
    DEFAULT_CONFIG_DIR,
    FAIL,
    FULL,
    GRADES,
    ID_FILES,
    JUDGE_MODES,
    MONEY,
    PARTIAL,
    PASS_STATES,
    ROOT,
    SCORING_VERSION,
    UNIT_PATTERN,
    UNITS,
    get_config_dir,
    load_calibration_anchors,
    load_calibration_policy,
    load_judge_prompt,
    load_policy,
    load_pure_judge_prompt,
)
from .constants import (
    VALUE_PATTERN as VALUE,
)
from .grading import check_evidence, grade, grade_pure_llm
from .io import (
    build_run_metadata,
    current_git_commit,
    decimal,
    digest,
    is_loopback_url,
    load,
    require,
    rows,
    save_new,
    text_hash,
    unique,
)
from .numeric import ParsedAmount, normalize_unit, number_verdict, parse_amount
from .packet import generation_meta, input_contexts, packet, verify_packet
from .reporting import (
    agreement,
    clean_subset,
    compare,
    counts,
    diagnostics,
    human_decision,
    human_sheet,
    is_stripped_header_artifact,
    rag_breakdown,
    review_needed,
    score,
)

# 테스트에서 ``src.evaluation.CONFIG``를 몽키패치할 수 있도록 가변 모듈 속성으로 유지한다.
CONFIG = DEFAULT_CONFIG_DIR


def __getattr__(name: str) -> Any:
    config_dir = get_config_dir()
    if name == "POLICY":
        return load_policy(config_dir)
    if name == "PROMPT":
        return load_judge_prompt(config_dir)
    if name == "PURE_PROMPT":
        return load_pure_judge_prompt(config_dir)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALIASES",
    "AMOUNT",
    "CATALOG",
    "CONFIG",
    "DEFAULT_CALIBRATION_THRESHOLDS",
    "DEFAULT_CONFIG_DIR",
    "FAIL",
    "FULL",
    "GRADES",
    "ID_FILES",
    "JUDGE_MODES",
    "MONEY",
    "PARTIAL",
    "PASS_STATES",
    "POLICY",
    "PROMPT",
    "PURE_PROMPT",
    "ROOT",
    "SCORING_VERSION",
    "UNITS",
    "UNIT_PATTERN",
    "VALUE",
    "ParsedAmount",
    "agreement",
    "build_run_metadata",
    "candidate_questions",
    "check_catalog",
    "check_evidence",
    "check_key",
    "checked_ids",
    "clean_subset",
    "cohens_kappa",
    "compare",
    "compare_calibration_reports",
    "corpus",
    "counts",
    "current_git_commit",
    "decimal",
    "default_ids",
    "diagnostics",
    "digest",
    "evaluate_calibration",
    "generation_meta",
    "get_config_dir",
    "grade",
    "grade_pure_llm",
    "human_decision",
    "human_sheet",
    "input_contexts",
    "is_loopback_url",
    "is_stripped_header_artifact",
    "load",
    "load_calibration_anchors",
    "load_calibration_panel",
    "load_calibration_policy",
    "load_judge_prompt",
    "load_policy",
    "load_pure_judge_prompt",
    "normalize_calibration_row",
    "normalize_unit",
    "number_verdict",
    "packet",
    "parse_amount",
    "rag_breakdown",
    "render_calibrated_prompt",
    "require",
    "review_needed",
    "rows",
    "save_new",
    "score",
    "select_calibration_anchors",
    "select_calibration_subset",
    "select_key",
    "split_anchors_and_eval_panel",
    "text_hash",
    "unique",
    "validate_item",
    "verify_packet",
]
