"""FinDart 공용 RAG 패키지(공시 파싱 기반·BM25 조립기 및 Adaptive-CRAG 하위 패키지).

표준 라이브러리 전용 코어(`parsing`, `bm25`)만 최상위에서 재노출하며,
선택적 서비스 의존성(`numpy`, `langgraph`, `pydantic`)을 사용하는 Adaptive-CRAG 코어는
`from src.rag.crag import ...`로 명시적으로 임포트한다.
"""

from __future__ import annotations

from src.rag.bm25 import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_RETRIEVE_K,
    DEFAULT_TOP1_MAX_CHARS,
    DEFAULT_TOP3_MAX_CHARS,
    DEFAULT_TOP3_SHARES,
    PRESET_TOP1_P0,
    PRESET_TOP3_MULTIDOC,
    SUPPORTED_PRESETS,
    BM25RetrieverAssembler,
    assemble_top1_p0,
    assemble_top3_multidoc,
)
from src.rag.parsing import (
    allocate_char_budgets,
    build_p0_multidoc_user_content,
    detect_filter_company,
    document_source_metadata,
    focus_table_preserving_excerpt,
    format_document_title,
    is_footnote_line,
    is_heading_line,
    is_table_line,
    is_unit_line,
    strip_particle,
    tokenize_korean_bigram,
)

__all__ = [
    "DEFAULT_BM25_B",
    "DEFAULT_BM25_K1",
    "DEFAULT_RETRIEVE_K",
    "DEFAULT_TOP1_MAX_CHARS",
    "DEFAULT_TOP3_MAX_CHARS",
    "DEFAULT_TOP3_SHARES",
    "PRESET_TOP1_P0",
    "PRESET_TOP3_MULTIDOC",
    "SUPPORTED_PRESETS",
    "BM25RetrieverAssembler",
    "allocate_char_budgets",
    "assemble_top1_p0",
    "assemble_top3_multidoc",
    "build_p0_multidoc_user_content",
    "detect_filter_company",
    "document_source_metadata",
    "focus_table_preserving_excerpt",
    "format_document_title",
    "is_footnote_line",
    "is_heading_line",
    "is_table_line",
    "is_unit_line",
    "strip_particle",
    "tokenize_korean_bigram",
]
