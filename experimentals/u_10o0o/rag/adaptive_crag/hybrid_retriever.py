"""한국어 문맥 청크 기반 BM25 + KURE-v3 Dense RRF 하이브리드 검색기 모듈."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from typing import Any

import numpy as np

from src.rag.crag.chunking import Chunk, build_chunks
from experimentals.u_10o0o.rag.adaptive_crag.structure_db import (
    FilingStructure,
    StructureCatalog,
    tokenize_hybrid_lexical,
)
from src.rag import detect_filter_company


def _compact_json(obj: Any) -> str:
    """결정론적 해시 계산을 위한 공백 없는 정렬 JSON 문자열을 반환한다."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _file_sha256(path: Path) -> str:
    """대용량 벡터 파일의 SHA-256 해시를 청크 단위로 계산한다."""
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for buf in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(buf)
    return digest.hexdigest()


class KureEncoder:
    """고정 리비전 nlpai-lab/KURE-v3 임베딩 인코더 래퍼."""

    def __init__(self, dense_cfg: dict[str, Any], device: str | None = None) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.cfg = dense_cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = "bfloat16" if self.device == "cuda" else "float32"
        self.model = SentenceTransformer(
            dense_cfg["model"],
            revision=dense_cfg["revision"],
            device=self.device,
            model_kwargs={"dtype": getattr(torch, self.dtype)},
        )
        self.model.max_seq_length = int(dense_cfg["max_tokens"])
        if self.model.get_embedding_dimension() != int(dense_cfg["dimensions"]):
            raise ValueError("임베딩 차원이 설정값과 일치하지 않습니다.")
        self._lock = threading.Lock()
        self._passage_prefix = str(dense_cfg.get("passage_prefix", "passage: "))
        self._query_prefix = str(dense_cfg.get("query_prefix", "query: "))

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """지문 청크 배치에 passage 접두사를 붙여 L2 정규화 float32 벡터를 반환한다."""
        with self._lock:
            return self.model.encode(
                texts,
                prompt=self._passage_prefix,
                batch_size=int(self.cfg.get("batch_size", 16)),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32, copy=False)

    @lru_cache(maxsize=1024)
    def encode_query(self, query: str) -> np.ndarray:
        """단일 질의 문자열에 query 접두사를 붙여 L2 정규화 float32 벡터를 반환한다."""
        with self._lock:
            vec = self.model.encode(
                [query],
                prompt=self._query_prefix,
                batch_size=1,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32, copy=False)
        return vec[0]


class DenseChunkStore:
    """정렬 해시 및 SHA-256 검증을 포함한 청크 임베딩 캐시·코사인 랭킹 저장소."""

    def __init__(
        self,
        chunks: list[Chunk],
        dense_cfg: dict[str, Any],
        cache_dir: Path,
        *,
        device: str | None = None,
        encoder: Any | None = None,
    ) -> None:
        self.chunks = chunks
        self.cfg = dense_cfg
        self.encoder = encoder if encoder is not None else KureEncoder(dense_cfg, device)

        texts = [c.contextual_text for c in chunks]
        alignment = hashlib.sha256()
        for c in chunks:
            alignment.update(
                _compact_json(
                    [c.document_id, c.kind, c.start_line, c.end_line, c.contextual_text]
                ).encode("utf-8")
                + b"\n"
            )
        signature = {
            "model": dense_cfg["model"],
            "revision": dense_cfg["revision"],
            "dimensions": int(dense_cfg["dimensions"]),
            "max_tokens": int(dense_cfg["max_tokens"]),
            "dtype": getattr(self.encoder, "dtype", "float32"),
            "passage_prefix": dense_cfg.get("passage_prefix", "passage: "),
            "query_prefix": dense_cfg.get("query_prefix", "query: "),
            "chunks": len(chunks),
            "alignment": alignment.hexdigest(),
        }
        sig_hash = hashlib.sha256(_compact_json(signature).encode("utf-8")).hexdigest()
        target = Path(cache_dir) / sig_hash
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            self._build(target, texts, signature)

        manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        vec_path = target / "vectors.npy"
        if manifest["signature"] != signature or manifest["sha256"] != _file_sha256(vec_path):
            raise ValueError(f"Dense 캐시 무결성 검증 실패: {target}")
        self.vectors = np.load(vec_path, mmap_mode="r", allow_pickle=False)
        self.norms = np.sqrt(np.einsum("ij,ij->i", self.vectors, self.vectors))
        self.doc_indices = np.asarray([c.doc_idx for c in chunks], dtype=np.int32)

    def _build(self, target: Path, texts: list[str], signature: dict[str, Any]) -> None:
        """임시 디렉터리에서 임베딩 행렬을 구축한 뒤 원자적으로 캐시에 게시한다."""
        dim = int(signature["dimensions"])
        with TemporaryDirectory(dir=target.parent, prefix=".vec-") as tmp:
            draft = Path(tmp) / "ready"
            draft.mkdir()
            vec_path = draft / "vectors.npy"
            mmap = np.lib.format.open_memmap(
                vec_path, mode="w+", dtype=np.float32, shape=(len(texts), dim)
            )
            step = 256
            for start in range(0, len(texts), step):
                batch = self.encoder.encode_passages(texts[start : start + step])
                mmap[start : start + len(batch)] = batch
                if start % 2048 == 0 or start + len(batch) == len(texts):
                    print(
                        f"[KURE-v3] 청크 임베딩 {start + len(batch)}/{len(texts)}",
                        flush=True,
                    )
            mmap.flush()
            del mmap
            (draft / "manifest.json").write_text(
                _compact_json({"signature": signature, "sha256": _file_sha256(vec_path)}),
                encoding="utf-8",
            )
            try:
                os.rename(draft, target)
            except OSError:
                if not target.is_dir():
                    raise

    def rank(
        self, query: str, allowed_doc_indices: set[int], limit: int
    ) -> list[tuple[int, float]]:
        """허용 문서 집합 내에서 코사인 유사도 상위 limit개 (chunk_id, score)를 반환한다."""
        if not allowed_doc_indices or not self.chunks:
            return []
        q_vec = self.encoder.encode_query(query)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm <= 0.0:
            return []
        mask = np.isin(self.doc_indices, list(allowed_doc_indices))
        allowed_cids = np.flatnonzero(mask)
        if len(allowed_cids) == 0:
            return []
        products = self.vectors[allowed_cids] @ q_vec
        cosines = products / (self.norms[allowed_cids] * q_norm)
        top_n = min(limit, len(allowed_cids))
        order = np.argsort(-cosines, kind="stable")[:top_n]
        return [(int(allowed_cids[i]), float(cosines[i])) for i in order]


@dataclass
class DocCandidate:
    """문서 단위로 집계된 검색 순위·점수 및 대표 청크 후보."""

    doc_idx: int
    document_id: str
    rrf_score: float
    bm25_rank: int | None
    dense_rank: int | None
    top_chunks: list[Chunk]
    source_references: list[dict[str, Any]]
    bm25_score: float = 0.0
    dense_score: float = 0.0


class HybridContextualRetriever:
    """Contextual BM25 + KURE-v3 RRF 하이브리드 검색기."""

    def __init__(
        self,
        catalog: StructureCatalog,
        cfg: dict[str, Any],
        *,
        chunk_strategy: str = "blocks",
        vector_cache_dir: Path | None = None,
        use_dense: bool = True,
        dense_encoder: Any | None = None,
        device: str | None = None,
        sem_db: Any | None = None,
    ) -> None:
        self.catalog = catalog
        self.docs = catalog.docs
        self.filings: list[FilingStructure] = catalog.filings
        self.cfg = cfg
        self.chunk_strategy = chunk_strategy

        self.chunks: list[Chunk] = build_chunks(
            self.filings,
            strategy=chunk_strategy,
            cfg=cfg.get("chunking", {}),
            sem_db=sem_db,
        )
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.chunk_lens: list[int] = []
        for chunk in self.chunks:
            tok_counts = Counter(tokenize_hybrid_lexical(chunk.contextual_text))
            self.chunk_lens.append(sum(tok_counts.values()))
            for tok, cnt in tok_counts.items():
                self.postings[tok].append((chunk.chunk_id, cnt))

        n_chunks = max(len(self.chunks), 1)
        self.avg_len = sum(self.chunk_lens) / n_chunks if self.chunks else 1.0
        if self.avg_len <= 0.0:
            self.avg_len = 1.0

        self.idf_map: dict[str, float] = {
            tok: math.log(1.0 + (n_chunks - len(hits) + 0.5) / (len(hits) + 0.5))
            for tok, hits in self.postings.items()
        }

        ret_cfg = cfg.get("retrieval", {})
        self.k1 = float(ret_cfg.get("bm25_k1", 1.2))
        self.b = float(ret_cfg.get("bm25_b", 0.9))
        self.branch_depth = int(ret_cfg.get("branch_depth", 50))
        self.rrf_constant = int(ret_cfg.get("rrf_constant", 60))
        self.bm25_weight = float(ret_cfg.get("bm25_weight", 0.5))
        self.dense_weight = float(ret_cfg.get("dense_weight", 0.5))

        self.dense: DenseChunkStore | None = None
        if use_dense:
            cache_dir = vector_cache_dir or (
                Path(cfg.get("output_root", "data/experiments/u_10o0o/rag_adaptive_crag"))
                / "vectors"
            )
            self.dense = DenseChunkStore(
                self.chunks,
                cfg["dense"],
                cache_dir,
                device=device,
                encoder=dense_encoder,
            )

    def eligible_doc_indices(
        self, company: str | None = None, doc_type: str | None = None
    ) -> set[int]:
        """발행사 및 공시유형 제약 조건을 만족하는 문서 인덱스 집합을 반환한다."""
        if not company and not doc_type:
            return set(range(len(self.docs)))
        allowed: set[int] = set()
        for idx, doc in enumerate(self.docs):
            for ref in doc["source_references"]:
                if (not company or ref["company"] == company) and (
                    not doc_type or ref["doc_type"] == doc_type
                ):
                    allowed.add(idx)
                    break
        return allowed

    def bm25_rank_chunks(
        self, query: str, allowed_doc_indices: set[int], limit: int
    ) -> list[tuple[int, float]]:
        """허용 문서 집합 내 청크별 BM25 점수를 계산해 상위 limit개를 반환한다."""
        q_tokens = sorted(set(tokenize_hybrid_lexical(query)))
        scores: dict[int, float] = defaultdict(float)
        for tok in q_tokens:
            hits = self.postings.get(tok)
            if not hits:
                continue
            idf = self.idf_map[tok]
            for cid, tf in hits:
                chunk = self.chunks[cid]
                if chunk.doc_idx not in allowed_doc_indices:
                    continue
                dl = self.chunk_lens[cid]
                norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avg_len))
                scores[cid] += idf * (tf * (self.k1 + 1.0)) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:limit]

    def search(
        self,
        query: str,
        *,
        company: str | None = None,
        doc_type: str | None = None,
        top_k: int | None = None,
        use_company_filter: bool = True,
        bm25_weight: float | None = None,
        dense_weight: float | None = None,
        mode: str = "rrf",
    ) -> dict[str, Any]:
        """질의에 대해 BM25, Dense, 또는 RRF 하이브리드 검색 및 문서별 상위 청크를 반환한다."""
        k_out = int(top_k or self.cfg.get("retrieval", {}).get("top_k", 5))
        resolved_company = company
        if resolved_company is None and use_company_filter:
            resolved_company = detect_filter_company(query, self.catalog.companies)

        allowed = self.eligible_doc_indices(resolved_company, doc_type)
        if not allowed and resolved_company is not None and company is None:
            # 자동 추정 필터 결과가 비어 있으면 전체 코퍼스로 안전 폴백한다.
            resolved_company = None
            allowed = self.eligible_doc_indices(None, doc_type)

        depth = self.branch_depth
        bm25_hits = self.bm25_rank_chunks(query, allowed, depth) if mode in {"rrf", "bm25"} else []
        dense_hits = (
            self.dense.rank(query, allowed, depth)
            if (self.dense is not None and mode in {"rrf", "dense"})
            else []
        )

        w_bm25 = self.bm25_weight if bm25_weight is None else float(bm25_weight)
        w_dense = self.dense_weight if dense_weight is None else float(dense_weight)
        if mode == "bm25":
            w_bm25, w_dense = 1.0, 0.0
        elif mode == "dense":
            w_bm25, w_dense = 0.0, 1.0

        rrf_k = self.rrf_constant
        chunk_scores: dict[int, float] = defaultdict(float)
        bm25_rank_map: dict[int, int] = {}
        dense_rank_map: dict[int, int] = {}

        for rank, (cid, _) in enumerate(bm25_hits, 1):
            bm25_rank_map[cid] = rank
            if w_bm25 > 0:
                chunk_scores[cid] += w_bm25 / (rrf_k + rank)

        for rank, (cid, _) in enumerate(dense_hits, 1):
            dense_rank_map[cid] = rank
            if w_dense > 0:
                chunk_scores[cid] += w_dense / (rrf_k + rank)

        sorted_cids = sorted(
            chunk_scores,
            key=lambda cid: (
                -chunk_scores[cid],
                self.chunks[cid].document_id,
                self.chunks[cid].start_line,
            ),
        )

        # 문서별로 최대 2개의 최고 점수 청크를 보존하고 문서 최고 RRF 점수로 순위를 매긴다.
        doc_chunks: dict[int, list[Chunk]] = defaultdict(list)
        doc_best_score: dict[int, float] = {}
        doc_best_bm25: dict[int, int] = {}
        doc_best_dense: dict[int, int] = {}

        for cid in sorted_cids:
            ch = self.chunks[cid]
            d_idx = ch.doc_idx
            if d_idx not in doc_best_score:
                doc_best_score[d_idx] = chunk_scores[cid]
            if cid in bm25_rank_map and d_idx not in doc_best_bm25:
                doc_best_bm25[d_idx] = bm25_rank_map[cid]
            if cid in dense_rank_map and d_idx not in doc_best_dense:
                doc_best_dense[d_idx] = dense_rank_map[cid]
            if len(doc_chunks[d_idx]) < 2:
                doc_chunks[d_idx].append(ch)

        ordered_docs = sorted(
            doc_best_score,
            key=lambda d_idx: (-doc_best_score[d_idx], self.docs[d_idx]["document_id"]),
        )

        if len(ordered_docs) >= 2:
            s1 = doc_best_score[ordered_docs[0]]
            s2 = doc_best_score[ordered_docs[1]]
            margin_gap = 0.0 if s1 <= 0 else round(max(0.0, (s1 - s2) / s1), 6)
        elif len(ordered_docs) == 1:
            margin_gap = 1.0
        else:
            margin_gap = 0.0

        # BM25·Dense 원시 문서 최고 점수 및 BM25-Dense 1순위 합의 여부를 함께 산출한다.
        bm25_doc_scores: dict[int, float] = {}
        for cid, sc in bm25_hits:
            d_idx = self.chunks[cid].doc_idx
            if d_idx not in bm25_doc_scores:
                bm25_doc_scores[d_idx] = float(sc)
        dense_doc_scores: dict[int, float] = {}
        for cid, sc in dense_hits:
            d_idx = self.chunks[cid].doc_idx
            if d_idx not in dense_doc_scores:
                dense_doc_scores[d_idx] = float(sc)
        bm25_sorted = sorted(bm25_doc_scores.values(), reverse=True)
        if len(bm25_sorted) >= 2 and bm25_sorted[0] > 0:
            bm25_margin_gap = round(max(0.0, (bm25_sorted[0] - bm25_sorted[1]) / bm25_sorted[0]), 6)
        elif len(bm25_sorted) == 1 and bm25_sorted[0] > 0:
            bm25_margin_gap = 1.0
        else:
            bm25_margin_gap = 0.0

        bm25_top_doc = self.chunks[bm25_hits[0][0]].doc_idx if bm25_hits else None
        dense_top_doc = self.chunks[dense_hits[0][0]].doc_idx if dense_hits else None
        consensus_top1 = (
            bm25_top_doc is not None
            and dense_top_doc is not None
            and bm25_top_doc == dense_top_doc
            and bool(ordered_docs)
            and ordered_docs[0] == bm25_top_doc
        )

        candidates: list[DocCandidate] = []
        for d_idx in ordered_docs[:k_out]:
            doc = self.docs[d_idx]
            refs = [
                r
                for r in doc["source_references"]
                if (not resolved_company or r["company"] == resolved_company)
                and (not doc_type or r["doc_type"] == doc_type)
            ]
            candidates.append(
                DocCandidate(
                    doc_idx=d_idx,
                    document_id=doc["document_id"],
                    rrf_score=round(doc_best_score[d_idx], 6),
                    bm25_rank=doc_best_bm25.get(d_idx),
                    dense_rank=doc_best_dense.get(d_idx),
                    top_chunks=doc_chunks[d_idx],
                    source_references=refs or list(doc["source_references"]),
                    bm25_score=round(bm25_doc_scores.get(d_idx, 0.0), 6),
                    dense_score=round(dense_doc_scores.get(d_idx, 0.0), 6),
                )
            )

        return {
            "candidates": candidates,
            "retrieved_document_ids": [c.document_id for c in candidates],
            "filter_company": resolved_company,
            "filter_doc_type": doc_type,
            "margin_gap": margin_gap,
            "bm25_margin_gap": bm25_margin_gap,
            "consensus_top1": consensus_top1,
        }
