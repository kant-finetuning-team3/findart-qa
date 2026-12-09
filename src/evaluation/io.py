"""런타임 검증, 결정론적 SHA-256 해싱 및 원자적 JSON/JSONL 입출력 유틸리티."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def require(condition: Any, message: str) -> None:
    """조건이 거짓이면 주어진 메시지로 ValueError를 발생시킨다."""
    if not condition:
        raise ValueError(message)


def text_hash(text: str) -> str:
    """UTF-8 문자열의 소문자 SHA-256 16진 해시를 반환한다."""
    return sha256(text.encode("utf-8")).hexdigest()


def digest(value: Any) -> str:
    """JSON 직렬화 가능 객체의 정규화된 SHA-256 다이제스트를 반환한다 (NaN 불허)."""
    canonical = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return text_hash(canonical)


def load(path: str | Path) -> Any:
    """UTF-8 JSON 파일을 읽어 파싱한다."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path: str | Path) -> Iterator[dict[str, Any]]:
    """UTF-8 JSONL 파일에서 비어 있지 않은 JSON 객체 줄을 순차적으로 읽는다."""
    file_path = Path(path)
    with file_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            require(
                isinstance(record, dict),
                f"{file_path}:{line_number}: expected an object",
            )
            yield record


def save_new(path: str | Path, value: Any) -> None:
    """기존 대상 파일을 덮어쓰지 않고 새 JSON 파일을 원자적으로 저장한다."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(dir=target.parent, delete=False, mode="w", encoding="utf-8") as tmp:
            tmp_path = Path(tmp.name)
            json.dump(value, tmp, ensure_ascii=False, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        if os.name == "nt":
            # Windows에서는 대상 파일이 이미 존재하면 rename이 실패한다.
            tmp_path.rename(target)
        else:
            os.link(tmp_path, target)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def unique(records: Iterable[dict[str, Any]], field: str) -> dict[Any, dict[str, Any]]:
    """중복 키를 거부하면서 지정한 필드 기준으로 레코드를 색인화한다."""
    indexed: dict[Any, dict[str, Any]] = {}
    for record in records:
        key = record[field]
        require(key not in indexed, f"Duplicate {field}: {key}")
        indexed[key] = record
    return indexed


def decimal(value: Any) -> Decimal:
    """유한한 Decimal 값을 파싱하며 유효하지 않으면 ValueError를 발생시킨다."""
    try:
        parsed = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid decimal: {value}") from exc
    require(parsed.is_finite(), "Expected a finite decimal")
    return parsed
