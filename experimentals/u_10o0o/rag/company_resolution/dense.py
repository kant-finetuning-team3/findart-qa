"""Pinned Korean embeddings for exactly the filing blocks used by BM25."""
import hashlib
import json
import os
import threading
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from models import compact


def block_passages(index):
    issuers = [" ".join(sorted({r["company"] for r in d["source_references"]})) for d in index.docs]
    for b in index.blocks:
        yield issuers[b.doc]+"\n"+"\n".join(index.lines[b.doc][b.start:b.start+index.cfg["block_lines"]])


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


class KoreanEncoder:
    def __init__(self, cfg, device=None):
        import torch
        from sentence_transformers import SentenceTransformer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = "bfloat16" if self.device == "cuda" else "float32"
        self.cfg = cfg
        self.model = SentenceTransformer(cfg["model"], revision=cfg["revision"], device=self.device,
                                         model_kwargs={"dtype": getattr(torch, self.dtype)})
        self.model.max_seq_length = cfg["max_tokens"]
        if self.model.get_embedding_dimension() != cfg["dimensions"]:
            raise ValueError("Embedding dimensions disagree with the pinned configuration")
        self.lock = threading.Lock()

    def encode(self, texts, prefix):
        with self.lock:
            return self.model.encode(texts, prompt=prefix, batch_size=self.cfg["batch_size"], normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False).astype(np.float32, copy=False)

    @lru_cache(maxsize=512)
    def query(self, text):
        return self.encode([text], "query: ")[0]


class DenseBlocks:
    def __init__(self, index, cfg, cache, device=None):
        self.encoder = KoreanEncoder(cfg, device)
        texts = list(block_passages(index))
        alignment = hashlib.sha256()
        for block, text in zip(index.blocks, texts):
            alignment.update(compact([index.docs[block.doc]["document_id"], block.start, text]).encode()+b"\n")
        signature = {"model": cfg["model"], "revision": cfg["revision"], "dimensions": cfg["dimensions"],
                     "max_tokens": cfg["max_tokens"], "dtype": self.encoder.dtype, "normalized": True,
                     "passage_prefix": "passage: ", "query_prefix": "query: ", "blocks": len(texts),
                     "alignment": alignment.hexdigest()}
        target = Path(cache)/hashlib.sha256(compact(signature).encode()).hexdigest()
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            self.build(target, texts, signature)
        manifest = json.loads((target/"manifest.json").read_text())
        path = target/"vectors.npy"
        if manifest["signature"] != signature or manifest["sha256"] != file_hash(path):
            raise ValueError(f"Invalid dense snapshot: {target}")
        self.manifest = manifest
        self.vectors = np.load(path, mmap_mode="r", allow_pickle=False)
        if self.vectors.shape != (len(texts), cfg["dimensions"]) or self.vectors.dtype != np.float32:
            raise ValueError("Vector matrix does not match the ordered filing blocks")
        # The encoder normalizes in its inference dtype. Correct bf16 rounding for exact cosine ranking.
        self.norms = np.sqrt(np.einsum("ij,ij->i", self.vectors, self.vectors))
        self.parents = np.asarray([b.doc for b in index.blocks], dtype=np.int32)

    def build(self, target, texts, signature):
        with TemporaryDirectory(dir=target.parent, prefix=".build-") as tmp:
            draft = Path(tmp)/"complete"
            draft.mkdir()
            path = draft/"vectors.npy"
            vectors = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                                shape=(len(texts), signature["dimensions"]))
            for start in range(0, len(texts), 256):
                batch = self.encoder.encode(texts[start:start+256], "passage: ")
                if not np.allclose(np.linalg.norm(batch, axis=1), 1.0, atol=0.015):
                    raise ValueError("Passage encoder returned non-unit or non-finite vectors")
                vectors[start:start+len(batch)] = batch
                if start % 2048 == 0 or start+len(batch) == len(texts):
                    print(f"Embedded {start+len(batch)}/{len(texts)} filing blocks", flush=True)
            vectors.flush()
            del vectors
            (draft/"manifest.json").write_text(compact({"signature": signature, "sha256": file_hash(path)}))
            try:
                os.rename(draft, target)
            except OSError:
                if not target.is_dir():
                    raise  # Another process may have atomically published this same snapshot.

    def rank(self, query, eligible, limit):
        if not eligible:
            return []
        vector = self.encoder.query(query)
        query_norm = np.linalg.norm(vector)
        if not np.isclose(query_norm, 1, atol=0.015):
            raise ValueError("Invalid query embedding")
        allowed = np.flatnonzero(np.isin(self.parents, list(eligible)))
        # Restrict both rank lists before top-k. Stable ordering breaks ties by block ID.
        products = self.vectors @ vector
        cosine = products[allowed] / (self.norms[allowed] * query_norm)
        order = np.argsort(-cosine, kind="stable")[:limit]
        return allowed[order].tolist()
