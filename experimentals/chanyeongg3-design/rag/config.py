"""FinDart RAG 벤치마크 공통 설정, 고정 SFT 모델 상수 및 데이터 구조."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
RAG_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = RAG_DIR / "artifacts"
PREPARED_DIR = ROOT / "data/prepared"
STAGE1_OUTPUT_DIR = ROOT / "data/experiments/chanyeongg3-design/rag/stage1"
CACHE_DIR = ROOT / "data/experiments/chanyeongg3-design/rag/cache"

# 팀에서 확정한 최종 SFT 어댑터(김경민 Exp 2) 및 추론 고정 계약
SFT_BASE_MODEL = "unsloth/Qwen3-14B-unsloth-bnb-4bit"
SFT_BASE_REVISION = "46105e245750aad3be7fd1d81c21cb03a0e438ed"
SFT_ADAPTER_REPO = "Kimkyeongmin/findart-qwen3-14b-sft-exp2-kokoball"
SFT_ADAPTER_SHA = "1c1c0741e12dfabf84fdd72a03b74a3de55bd14b"
SFT_BASELINE_CONFIG = ROOT / "configs/sft-baseline/v1.json"

DEFAULT_DENSE_MODEL = "BAAI/bge-m3"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_AUX_MODEL = "Qwen/Qwen3-1.7B"

# 공식 10개 공시 대상 기업 목록
KNOWN_COMPANIES: tuple[str, ...] = (
    "삼성전자",
    "LG전자",
    "SK텔레콤",
    "SK하이닉스",
    "현대자동차",
    "기아",
    "한국전력",
    "국민은행",
    "HMM",
    "두나무",
)

# 4개 모호성 계층 이름 및 Dev 100 목표 할당량
AMBIGUITY_STRATA: tuple[str, ...] = (
    "explicit",
    "alias_affiliate",
    "missing_with_clue",
    "missing_generic",
)

DEV100_TARGETS: dict[str, int] = {
    "explicit": 30,
    "alias_affiliate": 10,
    "missing_with_clue": 30,
    "missing_generic": 30,
}


def load_p0_prompt_spec(config_path: Path = SFT_BASELINE_CONFIG) -> dict[str, Any]:
    """공식 P0 프롬프트 및 생성 설정 JSON을 읽어 반환한다."""
    return json.loads(Path(config_path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class DocumentRecord:
    """RAG 색인에 적재되는 공시 원문 및 메타데이터 레코드."""

    document_id: str
    text: str
    company: str
    doc_type: str
    doc_types: tuple[str, ...]
    source_doc_ids: tuple[int, ...]
    source_references: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class Chunk:
    """청킹 단계에서 생성된 검색용 자식 청크 단위."""

    chunk_id: str
    parent_doc_id: str
    company: str
    doc_type: str
    section: str
    unit: str
    period: str
    kind: str
    search_text: str
    raw_text: str
    parent_section_text: str
    char_len: int


@dataclass(frozen=True)
class RetrievedItem:
    """검색기 또는 재정렬기가 반환한 단일 청크 결과."""

    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None
    boost: float = 0.0


@dataclass(frozen=True)
class ContextEntry:
    """evaluate.py prepare --mode rag 규격과 호환되는 최종 입력 문맥 항목."""

    document_id: str
    text: str


@dataclass
class PipelineOutput:
    """단일 질문에 대한 RAG/확인 질문 파이프라인 실행 결과."""

    run_id: str
    question_id: int
    question: str
    contexts: list[ContextEntry]
    context_sha256: str
    retrieved_document_ids: list[str]
    top_chunks: list[dict[str, Any]] = field(default_factory=list)
    latency_s: float = 0.0
    evidence_status: str = "sufficient"
    clarification_triggered: bool = False
    clarification_question: str = ""
    candidate_companies: list[str] = field(default_factory=list)
    resolved_company_turn2: str = ""
    crag_attempts: int = 1
    rewritten_queries: list[str] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)
