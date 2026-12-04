"""FinDart 평가를 위한 핵심 상수, 경로 및 지연 설정 로더."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_DIR = ROOT / "configs/evaluation/v1"
CATALOG = DEFAULT_CONFIG_DIR / "answer-key.json"

ID_FILES: dict[str, str] = {
    "dev": "train-dev.json",
    "test": "test.json",
    "calibration": "calibration.json",
}

SCORING_VERSION = 2

FULL = "완전 충족"
PARTIAL = "부분 충족"
FAIL = "미흡"
GRADES: tuple[str, str, str] = (FULL, PARTIAL, FAIL)

UNIT_ERROR_TAG = "단위·환산 오류"

PASS_STATES: frozenset[str] = frozenset(
    {"pass", "missing", "wrong", "review", "unit_missing"}
)
COVERAGE_STATES: frozenset[str] = frozenset(
    {"sufficient", "partial", "absent", "review"}
)
GROUNDING_STATES: frozenset[str] = frozenset(
    {"grounded", "unsupported_minor", "unsupported_core", "review"}
)
EXTRA_ERROR_STATES: frozenset[str] = frozenset({"none", "minor", "core", "review"})
JUDGE_MODES: frozenset[str] = frozenset({"hybrid", "pure_llm"})

MONEY: dict[str, int] = {
    "원": 1,
    "천원": 1_000,
    "만원": 10_000,
    "백만원": 10**6,
    "억원": 10**8,
    "조원": 10**12,
}

UNITS: frozenset[str] = frozenset(
    {
        *MONEY,
        "%",
        "%p",
        "명",
        "주",
        "회",
        "일",
        "개",
        "건",
        "대",
        "곳",
        "포인트",
        "달러",
        "유로",
    }
)

ALIASES: dict[str, str] = {
    "퍼센트": "%",
    "퍼센트포인트": "%p",
    "퍼센트 포인트": "%p",
    "％": "%",
    "％p": "%p",
    "%포인트": "%p",
    "% 포인트": "%p",
    "프로": "%",
    "usd": "달러",
    "eur": "유로",
    "krw": "원",
}

VALUE_PATTERN = r"[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
AMOUNT = re.compile(rf"(?P<value>{VALUE_PATTERN})(?:\s*(?P<unit>[^\d.,]+))?")
UNIT_PATTERN = "|".join(
    re.escape(unit) for unit in sorted(UNITS | ALIASES.keys(), key=len, reverse=True)
)


def get_config_dir() -> Path:
    """활성 평가 설정 디렉터리를 반환하며 테스트의 src.evaluation.CONFIG 패치를 반영한다."""
    pkg = sys.modules.get("src.evaluation")
    if pkg is not None and hasattr(pkg, "CONFIG"):
        return Path(pkg.CONFIG)
    return DEFAULT_CONFIG_DIR


@lru_cache(maxsize=16)
def _load_json_from(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=8)
def _load_prompt_from(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_policy(config_dir: Path | None = None) -> dict[str, Any]:
    """디스크에서 고정 채점 정책 JSON을 읽어 경로별로 캐시한다."""
    base = DEFAULT_CONFIG_DIR if config_dir is None else Path(config_dir)
    return _load_json_from((base / "policy.json").resolve())


def load_judge_prompt(config_dir: Path | None = None) -> str:
    """디스크에서 고정 LLM Judge 시스템 프롬프트 텍스트를 읽어 경로별로 캐시한다."""
    base = DEFAULT_CONFIG_DIR if config_dir is None else Path(config_dir)
    return _load_prompt_from((base / "judge.md").resolve())


def load_pure_judge_prompt(config_dir: Path | None = None) -> str:
    """디스크에서 순수 LLM Judge 시스템 프롬프트 텍스트를 읽어 경로별로 캐시한다."""
    base = DEFAULT_CONFIG_DIR if config_dir is None else Path(config_dir)
    return _load_prompt_from((base / "pure_judge.md").resolve())


def load_calibration_policy(config_dir: Path | None = None) -> dict[str, Any]:
    """디스크에서 Judge 보정 게이트 정책 JSON을 읽어 경로별로 캐시한다."""
    base = DEFAULT_CONFIG_DIR if config_dir is None else Path(config_dir)
    return _load_json_from((base / "calibration-policy.json").resolve())


def load_calibration_anchors(config_dir: Path | None = None) -> list[dict[str, Any]]:
    """디스크에서 검증된 기본 Few-shot 보정 앵커 예시 목록을 읽어 경로별로 캐시한다."""
    base = DEFAULT_CONFIG_DIR if config_dir is None else Path(config_dir)
    return _load_json_from((base / "calibration-anchors.json").resolve())
