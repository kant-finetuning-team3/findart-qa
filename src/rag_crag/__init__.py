"""승격된 공용 Adaptive-CRAG(Bounded H3) 핵심 패키지."""

from __future__ import annotations

from src.rag_crag.assembler import (
    assemble_multidoc_payload,
    assemble_sections_or_tables_excerpt,
    assemble_small_to_big_excerpt,
    expand_document_context,
)
from src.rag_crag.chunking import Chunk, build_chunks
from src.rag_crag.encoders import (
    DenseEncoder,
    KureEncoder,
    OpenAIDenseEncoder,
    build_dense_encoder,
)
from src.rag_crag.graph import AdaptiveCRAGWorkflow, RAGGraphState
from src.rag_crag.hybrid_retriever import (
    DenseChunkStore,
    DocCandidate,
    HybridContextualRetriever,
)
from src.rag_crag.luna_client import LunaClient
from src.rag_crag.routing_v2 import route_query
from src.rag_crag.structure_db import (
    FilingStructure,
    StructureCatalog,
    normalize_line_for_search,
    tokenize_hybrid_lexical,
)

__all__ = [
    "AdaptiveCRAGWorkflow",
    "Chunk",
    "DenseChunkStore",
    "DenseEncoder",
    "DocCandidate",
    "FilingStructure",
    "HybridContextualRetriever",
    "KureEncoder",
    "LunaClient",
    "OpenAIDenseEncoder",
    "RAGGraphState",
    "StructureCatalog",
    "assemble_multidoc_payload",
    "assemble_sections_or_tables_excerpt",
    "assemble_small_to_big_excerpt",
    "build_chunks",
    "build_dense_encoder",
    "expand_document_context",
    "normalize_line_for_search",
    "route_query",
    "tokenize_hybrid_lexical",
]
