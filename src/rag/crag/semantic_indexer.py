"""공시 원문 기반 오프라인 1회 시맨틱 태깅 및 SQLite 구조+시맨틱 DB 모듈."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pydantic import BaseModel, Field

from src.evaluation import is_loopback_url
from src.rag.crag.structure_db import (
    FilingStructure,
    StructureCatalog,
    normalize_line_for_search,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_YEAR_PERIOD_RE = re.compile(r"(?:20\d{2}년?|제\s*\d+\s*기|\d+\s*분기)")
_SCOPE_RE = re.compile(r"(연결|별도|개별)")


class TableSemanticTag(BaseModel):
    """문서 내 개별 표(table_id)의 주제·기준 한 줄 요약 스키마."""

    table_id: int = Field(description="문서 내 0-based 표 번호")
    table_summary: str = Field(description="표가 담고 있는 지표·기간·단위 한 줄 요약(60자 이내)")


class DocumentSemanticTag(BaseModel):
    """단일 공시 문서의 오프라인 시맨틱 메타데이터 스키마."""

    doc_summary: str = Field(
        description="공시 문서 핵심 주제·재무/사업 내용 1~2문장 요약(140자 이내)"
    )
    periods: list[str] = Field(
        default_factory=list,
        description="문서에서 다루는 주요 연도·기수(예: 2024, 2023, 제55기, 최대 8개)",
    )
    scopes: list[str] = Field(
        default_factory=list,
        description="문서에 명시된 회계 범위(연결, 별도, 개별 중 해당 항목만)",
    )
    entities: list[str] = Field(
        default_factory=list,
        description="핵심 사업부문·제품·자회사·공장·계정·주요 사건 키워드(최대 10개)",
    )
    table_tags: list[TableSemanticTag] = Field(
        default_factory=list,
        description="문서에 포함된 표별 1줄 요약 목록",
    )


_SEMANTIC_TAG_INSTRUCTIONS = (
    "당신은 한국어 기업공시(DART) 인덱싱 전처리기입니다. "
    "주어진 공시 제목, 표 목록, 원문만을 읽고 검색·DB 필터링용 구조화 메타데이터를 JSON으로 추출하세요. "
    "1) doc_summary: 어떤 회사·공시의 어떤 핵심 항목(실적/부문/생산/지배구조/소송/계약 등)인지 1~2문장(140자 이내)으로 요약하세요. "
    "2) periods: 원문에 실제로 등장하는 주요 연도·기수만 최대 8개 담으세요. "
    "3) scopes: 원문에 '연결', '별도', '개별' 기준이 명시된 경우만 담으세요. "
    "4) entities: 사업부문명, 주력 제품, 공장/자회사 약어(예: HMMA, H&A, HBM, 컨테이너), 핵심 계정명 등 검색 단서가 될 고유 키워드를 최대 10개 추출하세요. "
    "5) table_tags: 입력에 제공된 table_id 각각에 대해 표의 주제·단위·비교기간을 60자 이내 1줄로 요약하세요. "
    "원문에 없는 사실은 절대 추측하지 마세요."
)


def _compact_json(obj: Any) -> str:
    """캐시 해시 생성을 위해 공백 없이 정렬된 JSON 문자열을 반환한다."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def deterministic_fallback_tag(filing: FilingStructure) -> DocumentSemanticTag:
    """외부 API 콘텐츠 필터(HTTP 400)나 오프라인 모드 시 원문 규칙으로 시맨틱 태그를 생성한다."""
    norm_text = "\n".join(filing.norm_lines)
    periods = list(dict.fromkeys(_YEAR_PERIOD_RE.findall(norm_text)))[:8]
    scopes = list(dict.fromkeys(_SCOPE_RE.findall(norm_text)))[:3]
    headings = [s.title for s in filing.sections if s.title not in {"본문", "서문"}][:4]
    first_nonempty = next((ln for ln in filing.norm_lines if ln and not ln.startswith("|")), "")
    summary_base = " / ".join(headings) if headings else first_nonempty[:100]
    doc_summary = f"{filing.title}: {summary_base}"[:140]

    entities: list[str] = []
    for h in headings:
        if h not in entities:
            entities.append(h[:30])

    table_tags: list[TableSemanticTag] = []
    for tbl in filing.tables:
        cols = ", ".join(" ".join(c) for c in tbl.column_paths[:5])
        eff_unit = tbl.unit_line if tbl.unit_line is not None else tbl.inherited_unit_line
        unit = filing.norm_lines[eff_unit] if eff_unit is not None else ""
        t_sum = f"{cols} {unit}".strip()[:60] or f"표 {tbl.table_id}"
        table_tags.append(TableSemanticTag(table_id=tbl.table_id, table_summary=t_sum))

    return DocumentSemanticTag(
        doc_summary=doc_summary,
        periods=periods,
        scopes=scopes,
        entities=entities[:10],
        table_tags=table_tags,
    )


class SemanticTagger:
    """공시 문서의 오프라인 1회 gpt-6-luna 시맨틱 태깅 및 원자적 캐시 관리기."""

    def __init__(
        self,
        *,
        model: str = "gpt-6-luna",
        reasoning_effort: str = "none",
        cache_dir: Path | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        transport: Any | None = None,
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._base_url = base_url
        self._client = None
        self._lock = threading.Lock()
        self._transport = transport

    def _get_client(self) -> Any:
        with self._lock:
            if self._client is None:
                import httpx
                from openai import OpenAI

                key = self._api_key or os.environ.get("OPENAI_API_KEY")
                if not key:
                    raise RuntimeError("OPENAI_API_KEY가 필요합니다.")
                client_kwargs: dict[str, Any] = {"api_key": key}
                if self._base_url:
                    resolved_base_url_str = str(self._base_url)
                    client_kwargs["base_url"] = resolved_base_url_str
                    if is_loopback_url(resolved_base_url_str):
                        # 로컬 루프백 서버 호출은 시스템 HTTP_PROXY 영향을 받지 않도록 우회한다.
                        client_kwargs["http_client"] = httpx.Client(trust_env=False)
                self._client = OpenAI(**client_kwargs)
            return self._client

    def _build_payload(self, filing: FilingStructure) -> dict[str, Any]:
        tables_meta = []
        for tbl in filing.tables[:15]:
            eff_unit = tbl.unit_line if tbl.unit_line is not None else tbl.inherited_unit_line
            tables_meta.append(
                {
                    "table_id": tbl.table_id,
                    "lines": [tbl.start_line + 1, tbl.end_line],
                    "unit": filing.norm_lines[eff_unit][:48] if eff_unit is not None else None,
                    "cols": [" / ".join(c)[:36] for c in tbl.column_paths[:8]],
                }
            )
        norm_body = "\n".join(filing.norm_lines)
        return {
            "document_id": filing.document_id,
            "title": filing.title,
            "tables": tables_meta,
            "text": norm_body[:7000],
        }

    def tag_filing(self, filing: FilingStructure) -> tuple[DocumentSemanticTag, str]:
        """단일 문서의 시맨틱 태그를 캐시 우선으로 생성하고 출처 모드('llm'|'fallback')를 반환한다."""
        payload = self._build_payload(filing)
        sig = hashlib.sha256(
            _compact_json(
                {
                    "v": "sem-v1",
                    "model": self.model,
                    "effort": self.reasoning_effort,
                    "doc_id": filing.document_id,
                    "tables": len(filing.tables),
                }
            ).encode("utf-8")
        ).hexdigest()
        cache_file = (self.cache_dir / f"{sig}.json") if self.cache_dir is not None else None
        if cache_file is not None and cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            return DocumentSemanticTag.model_validate(cached["tag"]), str(cached["source_mode"])

        try:
            if self._transport is not None:
                raw_json = self._transport(payload=payload)
            else:
                from openai.lib._pydantic import to_strict_json_schema

                schema = to_strict_json_schema(DocumentSemanticTag)
                client = self._get_client()
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "instructions": _SEMANTIC_TAG_INSTRUCTIONS,
                    "input": json.dumps(payload, ensure_ascii=False),
                    "store": False,
                    "max_output_tokens": 900,
                    "prompt_cache_key": "findart-offline-semtag-v1",
                    "text": {
                        "format": {
                            "type": "json_schema",
                            "name": "DocumentSemanticTag",
                            "strict": True,
                            "schema": schema,
                        }
                    },
                }
                if self.reasoning_effort:
                    kwargs["reasoning"] = {"effort": self.reasoning_effort}
                resp = client.responses.create(**kwargs)
                raw_json = resp.output_text

            tag = DocumentSemanticTag.model_validate_json(
                raw_json if isinstance(raw_json, str) else json.dumps(raw_json)
            )
            source_mode = "llm"
        except Exception:
            tag = deterministic_fallback_tag(filing)
            source_mode = "fallback"

        if cache_file is not None:
            with TemporaryDirectory(dir=cache_file.parent, prefix=".sem-") as tmp:
                tmp_file = Path(tmp) / cache_file.name
                tmp_file.write_text(
                    json.dumps(
                        {"tag": tag.model_dump(), "source_mode": source_mode},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                tmp_file.replace(cache_file)
        return tag, source_mode

    def tag_all(
        self, filings: list[FilingStructure], *, workers: int = 16
    ) -> dict[str, tuple[DocumentSemanticTag, str]]:
        """전체 공시 문서 목록을 병렬 태깅하고 document_id별 결과를 반환한다."""
        results: dict[str, tuple[DocumentSemanticTag, str]] = {}
        t0 = time.perf_counter()

        def _work(f: FilingStructure) -> tuple[str, DocumentSemanticTag, str]:
            tag, mode = self.tag_filing(f)
            return f.document_id, tag, mode

        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for idx, (did, tag, mode) in enumerate(pool.map(_work, filings), 1):
                    results[did] = (tag, mode)
                    if idx % 150 == 0 or idx == len(filings):
                        print(
                            f"[시맨틱 태깅] {idx}/{len(filings)} 완료 ({time.perf_counter() - t0:.1f}s)",
                            flush=True,
                        )
        else:
            for f in filings:
                did, tag, mode = _work(f)
                results[did] = (tag, mode)
        return results


class SemanticStructureDB:
    """SQLite 구조 DB + 오프라인 시맨틱 메타데이터 통합 조회 저장소."""

    def __init__(
        self,
        catalog: StructureCatalog,
        tags_by_doc: dict[str, tuple[DocumentSemanticTag, str]],
        db_path: Path | None = None,
    ) -> None:
        self.catalog = catalog
        self.tags_by_doc = tags_by_doc
        self.doc_tags: dict[str, DocumentSemanticTag] = {
            did: pair[0] for did, pair in tags_by_doc.items()
        }
        self.table_summary_map: dict[tuple[str, int], str] = {}
        for did, tag in self.doc_tags.items():
            for tt in tag.table_tags:
                self.table_summary_map[(did, tt.table_id)] = tt.table_summary

        if db_path is not None:
            self._persist_semantic_tables(Path(db_path))

    def _persist_semantic_tables(self, db_path: Path) -> None:
        """기존 StructureCatalog SQLite DB에 doc_semantic·table_semantic 테이블을 적재한다."""
        doc_rows: list[tuple[str, str, str, str, str, str]] = []
        tbl_rows: list[tuple[str, int, str]] = []
        for did, (tag, mode) in self.tags_by_doc.items():
            doc_rows.append(
                (
                    did,
                    tag.doc_summary,
                    json.dumps(tag.periods, ensure_ascii=False),
                    json.dumps(tag.scopes, ensure_ascii=False),
                    json.dumps(tag.entities, ensure_ascii=False),
                    mode,
                )
            )
            seen_tids: set[int] = set()
            for tt in tag.table_tags:
                if tt.table_id in seen_tids:
                    continue
                seen_tids.add(tt.table_id)
                tbl_rows.append((did, int(tt.table_id), tt.table_summary))

        db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(db_path)) as db, db:
            db.executescript(
                """
                DROP TABLE IF EXISTS doc_semantic;
                DROP TABLE IF EXISTS table_semantic;
                CREATE TABLE doc_semantic (
                    document_id TEXT PRIMARY KEY,
                    doc_summary TEXT,
                    periods_json TEXT,
                    scopes_json TEXT,
                    entities_json TEXT,
                    source_mode TEXT
                );
                CREATE TABLE table_semantic (
                    document_id TEXT,
                    table_id INTEGER,
                    table_summary TEXT,
                    PRIMARY KEY (document_id, table_id)
                );
                """
            )
            db.executemany("INSERT INTO doc_semantic VALUES (?, ?, ?, ?, ?, ?)", doc_rows)
            db.executemany("INSERT INTO table_semantic VALUES (?, ?, ?)", tbl_rows)

    def get_doc_card(self, document_id: str) -> dict[str, Any]:
        """특정 문서의 초경량 시맨틱·표 요약 카드를 반환한다."""
        filing = self.catalog.filings_by_id[document_id]
        tag = self.doc_tags.get(document_id) or deterministic_fallback_tag(filing)
        tables_info = []
        for tbl in filing.tables[:12]:
            t_sum = self.table_summary_map.get((document_id, tbl.table_id))
            if not t_sum:
                t_sum = ", ".join(" ".join(c) for c in tbl.column_paths[:4])[:56]
            eff_unit = tbl.unit_line if tbl.unit_line is not None else tbl.inherited_unit_line
            tables_info.append(
                {
                    "table_id": tbl.table_id,
                    "lines": [tbl.start_line + 1, tbl.end_line],
                    "unit": filing.norm_lines[eff_unit][:40] if eff_unit is not None else None,
                    "summary": t_sum,
                    "has_totals": bool(tbl.total_rows),
                    "has_notes": bool(tbl.note_lines),
                }
            )
        sections_info = [
            {
                "section_id": s.section_id,
                "lines": [s.start_line + 1, s.end_line],
                "path": s.path[:50],
            }
            for s in filing.sections[:10]
        ]
        return {
            "doc_id": document_id,
            "title": filing.title,
            "total_lines": len(filing.raw_lines),
            "summary": tag.doc_summary,
            "periods": tag.periods[:6],
            "scopes": tag.scopes,
            "entities": tag.entities[:8],
            "sections": sections_info,
            "tables": tables_info,
        }

    def query(
        self,
        *,
        company: str | None = None,
        period: str | None = None,
        keyword: str | None = None,
        doc_ids: list[str] | None = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """회사·기간·키워드·doc_ids 조건으로 시맨틱 구조 DB를 고속 검색해 문서 카드를 반환한다."""
        if doc_ids:
            valid = [d for d in doc_ids if d in self.catalog.filings_by_id]
            return [self.get_doc_card(d) for d in valid[:limit]]

        kw_tokens = [
            tok for tok in normalize_line_for_search(keyword or "").lower().split() if len(tok) >= 2
        ]
        period_clean = (period or "").strip().lower()

        scored: list[tuple[int, str]] = []
        for filing in self.catalog.filings:
            if company and company not in filing.company_set:
                continue
            tag = self.doc_tags.get(filing.document_id)
            if tag is None:
                continue
            haystack = " ".join(
                [
                    filing.title,
                    tag.doc_summary,
                    " ".join(tag.periods),
                    " ".join(tag.scopes),
                    " ".join(tag.entities),
                    " ".join(tt.table_summary for tt in tag.table_tags),
                ]
            ).lower()

            score = 0
            if period_clean:
                if any(period_clean in p.lower() for p in tag.periods) or period_clean in haystack:
                    score += 3
                else:
                    continue
            if kw_tokens:
                hits = sum(1 for tok in kw_tokens if tok in haystack)
                if hits == 0:
                    continue
                score += hits * 2
            else:
                score += 1
            scored.append((score, filing.document_id))

        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [self.get_doc_card(did) for _, did in scored[:limit]]

    @classmethod
    def from_sqlite(
        cls,
        catalog: StructureCatalog,
        db_path: Path | str,
    ) -> SemanticStructureDB:
        """지정 경로의 유효한 시맨틱 SQLite에서 외부 API 호출 없이 태그를 즉시 로드한다."""
        path = Path(db_path)
        validate_semantic_sqlite(path)

        table_tags_by_doc: dict[str, list[TableSemanticTag]] = {}
        tags_by_doc: dict[str, tuple[DocumentSemanticTag, str]] = {}
        with closing(sqlite3.connect(path)) as db:
            for did, tid, t_sum in db.execute(
                "SELECT document_id, table_id, table_summary FROM table_semantic ORDER BY document_id, table_id"
            ):
                table_tags_by_doc.setdefault(str(did), []).append(
                    TableSemanticTag(table_id=int(tid), table_summary=str(t_sum or ""))
                )

            for (
                did,
                doc_summary,
                periods_json,
                scopes_json,
                entities_json,
                source_mode,
            ) in db.execute(
                "SELECT document_id, doc_summary, periods_json, scopes_json, entities_json, source_mode "
                "FROM doc_semantic"
            ):
                doc_id = str(did)
                tag = DocumentSemanticTag(
                    doc_summary=str(doc_summary or ""),
                    periods=list(json.loads(periods_json or "[]")),
                    scopes=list(json.loads(scopes_json or "[]")),
                    entities=list(json.loads(entities_json or "[]")),
                    table_tags=table_tags_by_doc.get(doc_id, []),
                )
                tags_by_doc[doc_id] = (tag, str(source_mode or "fallback"))

        # 카탈로그에 있으나 SQLite에 누락된 문서는 외부 API 호출 없이 결정론적 fallback으로 보완한다.
        for filing in catalog.filings:
            if filing.document_id not in tags_by_doc:
                tags_by_doc[filing.document_id] = (deterministic_fallback_tag(filing), "fallback")

        return cls(catalog, tags_by_doc, db_path=None)

    @classmethod
    def load_for_runtime(
        cls,
        catalog: StructureCatalog,
        db_path: Path | str,
    ) -> SemanticStructureDB:
        """서비스 런타임용 시맨틱 DB 로더: 유효한 SQLite는 즉시 로드하고 없을 때만 fallback 생성한다."""
        path = Path(db_path)
        if path.is_file():
            return cls.from_sqlite(catalog, path)
        return load_or_build_semantic_db(
            catalog,
            {},
            use_llm=False,
            db_path=path,
            force_rebuild=True,
        )


_REQUIRED_DOC_SEMANTIC_COLS: frozenset[str] = frozenset(
    {
        "document_id",
        "doc_summary",
        "periods_json",
        "scopes_json",
        "entities_json",
        "source_mode",
    }
)
_REQUIRED_TABLE_SEMANTIC_COLS: frozenset[str] = frozenset(
    {"document_id", "table_id", "table_summary"}
)


def validate_semantic_sqlite(
    db_path: Path | str,
    *,
    expected_doc_ids: set[str] | None = None,
) -> dict[str, Any]:
    """시맨틱 SQLite 파일의 스키마·JSON 컬럼·문서 커버리지를 검증하고 요약 통계를 반환한다."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"시맨틱 SQLite 파일을 찾을 수 없습니다: {path}")

    try:
        with closing(sqlite3.connect(path)) as db:
            tables = {
                str(row[0])
                for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            missing_tables = {"doc_semantic", "table_semantic"} - tables
            if missing_tables:
                raise ValueError(
                    f"시맨틱 SQLite 필수 테이블이 누락되었습니다({path}): {sorted(missing_tables)}"
                )

            doc_cols = {
                str(row[1]) for row in db.execute("PRAGMA table_info(doc_semantic)").fetchall()
            }
            if not _REQUIRED_DOC_SEMANTIC_COLS.issubset(doc_cols):
                missing_cols = sorted(_REQUIRED_DOC_SEMANTIC_COLS - doc_cols)
                raise ValueError(f"doc_semantic 필수 컬럼이 누락되었습니다({path}): {missing_cols}")

            tbl_cols = {
                str(row[1]) for row in db.execute("PRAGMA table_info(table_semantic)").fetchall()
            }
            if not _REQUIRED_TABLE_SEMANTIC_COLS.issubset(tbl_cols):
                missing_cols = sorted(_REQUIRED_TABLE_SEMANTIC_COLS - tbl_cols)
                raise ValueError(
                    f"table_semantic 필수 컬럼이 누락되었습니다({path}): {missing_cols}"
                )

            doc_ids: set[str] = set()
            llm_count = 0
            fallback_count = 0
            for did, p_json, s_json, e_json, mode in db.execute(
                "SELECT document_id, periods_json, scopes_json, entities_json, source_mode "
                "FROM doc_semantic"
            ):
                doc_ids.add(str(did))
                for raw_json in (p_json, s_json, e_json):
                    parsed = json.loads(raw_json or "[]")
                    if not isinstance(parsed, list):
                        raise ValueError(f"시맨틱 JSON 컬럼이 배열이 아닙니다({did})")
                if str(mode) == "llm":
                    llm_count += 1
                else:
                    fallback_count += 1

            table_count = int(db.execute("SELECT COUNT(*) FROM table_semantic").fetchone()[0])
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"유효하지 않은 SQLite 파일입니다({path}): {exc}") from exc

    if not doc_ids:
        raise ValueError(f"doc_semantic 테이블에 레코드가 없습니다: {path}")

    missing_doc_ids = sorted(expected_doc_ids - doc_ids) if expected_doc_ids else []
    return {
        "db_path": str(path),
        "doc_count": len(doc_ids),
        "table_count": table_count,
        "llm_count": llm_count,
        "fallback_count": fallback_count,
        "missing_doc_ids": missing_doc_ids,
    }


def load_or_build_semantic_db(
    catalog: StructureCatalog,
    cfg: dict[str, Any],
    *,
    workers: int = 16,
    use_llm: bool = True,
    db_path: Path | None = None,
    cache_dir: Path | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    force_rebuild: bool = False,
    transport: Any | None = None,
) -> SemanticStructureDB:
    """캐시된 시맨틱 태그를 로드하거나 누락 문서를 태깅해 통합 SQLite DB를 반환한다."""
    raw_out = Path(cfg.get("output_root", "runtime/rag_crag"))
    out_root = raw_out if raw_out.is_absolute() else (_REPO_ROOT / raw_out)
    resolved_db_path = Path(db_path) if db_path is not None else (out_root / "catalog_v2.sqlite3")

    # 오프라인(use_llm=False) 모드에서 유효한 SQLite가 이미 있고 강제 재생성이 아니면 즉시 로드한다.
    if not use_llm and not force_rebuild and resolved_db_path.is_file():
        return SemanticStructureDB.from_sqlite(catalog, resolved_db_path)

    # 먼저 기본 구조 테이블을 지정 SQLite 파일에 보장한다.
    if not resolved_db_path.is_file():
        StructureCatalog(catalog.docs, db_path=resolved_db_path)

    if not use_llm:
        tags = {f.document_id: (deterministic_fallback_tag(f), "fallback") for f in catalog.filings}
        return SemanticStructureDB(catalog, tags, db_path=resolved_db_path)

    resolved_cache_dir = (
        Path(cache_dir) if cache_dir is not None else (resolved_db_path.parent / "semantic_cache")
    )
    tagger = SemanticTagger(
        model=str(cfg.get("luna", {}).get("model", "gpt-6-luna")),
        reasoning_effort="none",
        cache_dir=resolved_cache_dir,
        api_key=api_key,
        base_url=base_url,
        transport=transport,
    )
    tags = tagger.tag_all(catalog.filings, workers=workers)
    return SemanticStructureDB(catalog, tags, db_path=resolved_db_path)
