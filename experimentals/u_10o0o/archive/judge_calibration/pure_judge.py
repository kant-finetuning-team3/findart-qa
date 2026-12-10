"""공용 ``src.evaluation`` 기반 순수 LLM Judge 호환 래퍼 및 실험 실행기."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any
from urllib.error import HTTPError

TRACK_DIR = Path(__file__).resolve().parent
ROOT = TRACK_DIR.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate import api_settings, cached_call  # noqa: E402
from src.evaluation.calibration import render_calibrated_prompt  # noqa: E402
from src.evaluation.constants import (  # noqa: E402
    DEFAULT_CONFIG_DIR,
    load_policy,
    load_pure_judge_prompt,
)
from src.evaluation.grading import grade_pure_llm  # noqa: E402
from src.evaluation.io import load, save_new, text_hash  # noqa: E402
from src.evaluation.packet import verify_packet  # noqa: E402
from src.evaluation.reporting import score  # noqa: E402

DEFAULT_PROMPT_PATH = DEFAULT_CONFIG_DIR / "pure_judge.md"

__all__ = [
    "DEFAULT_PROMPT_PATH",
    "grade_pure_llm",
    "load_pure_judge_prompt",
    "render_calibrated_prompt",
    "run_pure_judge",
    "save_json",
    "score_pure_judge",
]


def run_pure_judge(
    pack: dict[str, Any],
    *,
    endpoint: str,
    model: str,
    revision: str,
    cache_dir: str | Path = ROOT / "data/evaluation/cache",
    prompt_path: str | Path = DEFAULT_PROMPT_PATH,
    anchors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """검증된 패킷의 모든 'ok' 문항에 대해 공용 pure_llm 규칙으로 Judge 호출을 실행한다."""
    verify_packet(pack)
    settings = api_settings(endpoint, model, revision)
    policy = load_policy()
    system_prompt = render_calibrated_prompt(
        load_pure_judge_prompt(Path(prompt_path).parent)
        if Path(prompt_path) == DEFAULT_PROMPT_PATH
        else Path(prompt_path).read_text(encoding="utf-8"),
        anchors,
    )

    results: list[dict[str, Any]] = []
    for case in pack["cases"]:
        if case["status"] != "ok":
            continue
        row: dict[str, Any] = {
            "question_id": case["question_id"],
            "request_id": case["request_id"],
        }
        try:
            payload = {"allowed_errors": policy["errors"], **case["task"]}
            row["result"] = cached_call(
                Path(cache_dir),
                settings,
                system_prompt,
                payload,
                lambda decision, current_case=case: grade_pure_llm(
                    current_case, decision
                ),
            )
        except (
            OSError,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
        ) as exc:
            row["error"] = (
                f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
            )
        results.append(row)

    return {
        "protocol": pack["protocol"],
        "judge": {
            **settings,
            "judge_mode": "pure_llm",
            "prompt_sha256": text_hash(system_prompt),
        },
        "rows": results,
    }


def score_pure_judge(
    pack: dict[str, Any],
    reviews: dict[str, Any],
    overrides: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """순수 LLM Judge 응답을 공용 ``src.evaluation.reporting.score``로 집계한다."""
    normalized_reviews = {
        "protocol": pack["protocol"],
        "judge": {**reviews["judge"], "judge_mode": "pure_llm"},
        "rows": reviews["rows"],
    }
    return score(pack, normalized_reviews, overrides)


def save_json(path: str | Path, payload: Any, *, overwrite: bool = False) -> None:
    """원자적 save_new 또는 허용된 덮어쓰기 방식으로 실험 JSON 결과를 저장한다."""
    target = Path(path)
    if overwrite and target.exists():
        target.unlink()
    save_new(target, payload)
    _ = load(target)
