"""PII 마스킹된 로컬 실행 감사 로그(runs.jsonl) 기록기."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.service.infra.masking import mask_pii_payload
from src.service.infra.sqlite import iso_utc


class RunAuditLogger:
    """실행 요약을 PII 제거 후 JSONL 파일에 스레드 안전하게 덧붙이는 로거."""

    def __init__(
        self,
        runs_jsonl_path: Path | str,
        *,
        clock: Callable[[], float] | None = None,
        lock: threading.RLock | None = None,
    ) -> None:
        self.runs_jsonl_path = Path(runs_jsonl_path)
        self._clock: Callable[[], float] = clock or time.time
        self._lock = lock or threading.RLock()

    def append_run_log(self, record: dict[str, Any]) -> Path:
        """PII를 제거한 실행 요약을 로컬 runs.jsonl 폴백 로그에 안전하게 기록한다."""
        scrubbed = mask_pii_payload(dict(record))
        scrubbed.setdefault("logged_at", iso_utc(self._clock()))
        line = json.dumps(scrubbed, ensure_ascii=False, default=str)
        with self._lock:
            self.runs_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.runs_jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        return self.runs_jsonl_path
