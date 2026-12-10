"""승격된 공용 H5 Precision-Span (v6+v7) Adaptive-CRAG 핵심 패키지."""

from __future__ import annotations

from src.rag.crag.assembler import (
    assemble_multidoc_payload,
    assemble_sections_or_tables_excerpt,
    assemble_small_to_big_excerpt,
    expand_document_context,
)
from src.rag.crag.chunking import Chunk, build_chunks
from src.rag.crag.encoders import (
    DenseEncoder,
    KureEncoder,
    OpenAIDenseEncoder,
    build_dense_encoder,
)
from src.rag.crag.hybrid_retriever import (
    DenseChunkStore,
    DocCandidate,
    HybridContextualRetriever,
)
from src.rag.crag.luna_client import LunaClient
from src.rag.crag.precision_graph import (
    PrecisionSpanWorkflow,
    PrecisionState,
    PrecisionToolClient,
)
from src.rag.crag.query_gatekeeper import (
    GatekeeperDecision,
    QueryGatekeeperClient,
    enforce_gatekeeper_guardrails,
)
from src.rag.crag.routing_v2 import classify_general_utterance, route_query
from src.rag.crag.semantic_indexer import (
    DocumentSemanticTag,
    SemanticStructureDB,
    SemanticTagger,
    TableSemanticTag,
    deterministic_fallback_tag,
    load_or_build_semantic_db,
    validate_semantic_sqlite,
)
from src.rag.crag.span_assembler import (
    assemble_line_span_excerpt,
    assemble_precision_payload,
    format_focused_numbered_preview,
    format_numbered_lines,
)
from src.rag.crag.structure_db import (
    FilingStructure,
    StructureCatalog,
    TableInfo,
    normalize_line_for_search,
    tokenize_hybrid_lexical,
)
from src.rag.crag.tools_v2 import (
    PrecisionToolExecutor,
    build_precision_tool_schemas,
)

__all__ = [
    "Chunk",
    "DenseChunkStore",
    "DenseEncoder",
    "DocCandidate",
    "DocumentSemanticTag",
    "FilingStructure",
    "GatekeeperDecision",
    "HybridContextualRetriever",
    "KureEncoder",
    "LunaClient",
    "OpenAIDenseEncoder",
    "PrecisionSpanWorkflow",
    "PrecisionState",
    "PrecisionToolClient",
    "PrecisionToolExecutor",
    "QueryGatekeeperClient",
    "SemanticStructureDB",
    "SemanticTagger",
    "StructureCatalog",
    "TableInfo",
    "TableSemanticTag",
    "assemble_line_span_excerpt",
    "assemble_multidoc_payload",
    "assemble_precision_payload",
    "assemble_sections_or_tables_excerpt",
    "assemble_small_to_big_excerpt",
    "build_chunks",
    "build_dense_encoder",
    "build_precision_tool_schemas",
    "classify_general_utterance",
    "deterministic_fallback_tag",
    "enforce_gatekeeper_guardrails",
    "expand_document_context",
    "format_focused_numbered_preview",
    "format_numbered_lines",
    "load_or_build_semantic_db",
    "normalize_line_for_search",
    "route_query",
    "tokenize_hybrid_lexical",
    "validate_semantic_sqlite",
]
