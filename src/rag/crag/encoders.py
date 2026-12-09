"""교체 가능한 밀집 임베딩 인코더 프로토콜(DenseEncoder) 및 구현체 모듈."""

from __future__ import annotations

import os
import threading
from functools import lru_cache
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlparse

import numpy as np

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_loopback_url(url: str) -> bool:
    """URL 호스트가 로컬 루프백(127.0.0.1/localhost/::1)인지 판별한다."""
    host = (urlparse(url).hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS


@runtime_checkable
class DenseEncoder(Protocol):
    """하이브리드 검색기가 사용하는 교체형 밀집 임베딩 인코더 프로토콜."""

    dtype: str

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """지문 목록을 L2 정규화된 2차원 float32 임베딩 행렬로 변환한다."""
        ...

    def encode_query(self, query: str) -> np.ndarray:
        """단일 질의 문자열을 L2 정규화된 1차원 float32 임베딩 벡터로 변환한다."""
        ...


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """2차원 임베딩 행렬의 각 행을 안전하게 L2 정규화한 float32 배열을 반환한다."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (arr / safe_norms).astype(np.float32, copy=False)


class KureEncoder:
    """로컬 SentenceTransformer 기반 KURE(v3/v2/v1) 임베딩 인코더 래퍼."""

    def __init__(self, dense_cfg: dict[str, Any], device: str | None = None) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.cfg = dict(dense_cfg)
        self.model_name = str(self.cfg.get("model", "nlpai-lab/KURE-v3"))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = "bfloat16" if self.device == "cuda" else "float32"

        st_kwargs: dict[str, Any] = {
            "device": self.device,
            "model_kwargs": {"dtype": getattr(torch, self.dtype)},
        }
        revision = self.cfg.get("revision")
        if revision:
            st_kwargs["revision"] = str(revision)

        self.model = SentenceTransformer(self.model_name, **st_kwargs)
        max_tokens = self.cfg.get("max_tokens")
        if max_tokens is not None:
            self.model.max_seq_length = int(max_tokens)

        model_dim = self.model.get_embedding_dimension()
        expected_dim = self.cfg.get("dimensions")
        if expected_dim is not None and model_dim is not None and model_dim != int(expected_dim):
            raise ValueError("임베딩 차원이 설정값과 일치하지 않습니다.")
        self.dimensions = int(expected_dim or model_dim or 0)

        self._lock = threading.Lock()
        # KURE-v3 계열은 passage/query 접두사를 기본 적용하고 v1/v2는 설정값을 우선한다.
        is_kure_v3 = "kure-v3" in self.model_name.lower()
        default_passage_prefix = "passage: " if is_kure_v3 else ""
        default_query_prefix = "query: " if is_kure_v3 else ""
        self._passage_prefix = str(self.cfg.get("passage_prefix", default_passage_prefix))
        self._query_prefix = str(self.cfg.get("query_prefix", default_query_prefix))
        self._encode_query_cached = lru_cache(maxsize=1024)(self._encode_query_uncached)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """지문 청크 배치에 접두사를 붙여 L2 정규화 float32 벡터 행렬을 반환한다."""
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        encode_kwargs: dict[str, Any] = {
            "batch_size": int(self.cfg.get("batch_size", 16)),
            "normalize_embeddings": True,
            "convert_to_numpy": True,
            "show_progress_bar": False,
        }
        if self._passage_prefix:
            encode_kwargs["prompt"] = self._passage_prefix
        with self._lock:
            vecs = self.model.encode(texts, **encode_kwargs)
        return np.asarray(vecs, dtype=np.float32)

    def _encode_query_uncached(self, query: str) -> np.ndarray:
        """단일 질의 문자열을 캐시 없이 임베딩하여 L2 정규화 float32 벡터를 반환한다."""
        encode_kwargs: dict[str, Any] = {
            "batch_size": 1,
            "normalize_embeddings": True,
            "convert_to_numpy": True,
            "show_progress_bar": False,
        }
        if self._query_prefix:
            encode_kwargs["prompt"] = self._query_prefix
        with self._lock:
            vec = self.model.encode([query], **encode_kwargs)
        return np.asarray(vec, dtype=np.float32)[0]

    def encode_query(self, query: str) -> np.ndarray:
        """단일 질의 문자열에 접두사를 붙여 L2 정규화 float32 벡터를 반환한다."""
        return self._encode_query_cached(query)


class OpenAIDenseEncoder:
    """OpenAI Embeddings API 기반 경량 원격 임베딩 인코더."""

    def __init__(
        self,
        dense_cfg: dict[str, Any],
        *,
        client: Any | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.cfg = dict(dense_cfg)
        self.model_name = str(self.cfg.get("model", "text-embedding-3-small"))
        self.dimensions = int(self.cfg.get("dimensions", 1536))
        self.batch_size = max(1, int(self.cfg.get("batch_size", 64)))
        self.dtype = "float32"
        self._lock = threading.Lock()
        self._send_dimensions = bool(
            self.cfg.get("send_dimensions", self.model_name.startswith("text-embedding-3"))
        )
        self._encode_query_cached = lru_cache(maxsize=1024)(self._encode_query_uncached)

        if client is not None:
            self._client = client
        else:
            import httpx
            from openai import OpenAI

            resolved_key = api_key or self.cfg.get("api_key") or os.getenv("OPENAI_API_KEY")
            if not resolved_key:
                raise ValueError("OpenAIDenseEncoder 사용 시 OPENAI_API_KEY가 필요합니다.")
            resolved_timeout = float(self.cfg.get("timeout", timeout))
            client_kwargs: dict[str, Any] = {
                "api_key": resolved_key,
                "timeout": resolved_timeout,
            }
            resolved_base_url = base_url or self.cfg.get("base_url") or os.getenv("OPENAI_BASE_URL")
            if resolved_base_url:
                resolved_base_url_str = str(resolved_base_url)
                client_kwargs["base_url"] = resolved_base_url_str
                if _is_loopback_url(resolved_base_url_str):
                    # 로컬 루프백 서버 호출은 시스템 HTTP_PROXY 영향을 받지 않도록 trust_env=False를 적용한다.
                    client_kwargs["http_client"] = httpx.Client(
                        timeout=resolved_timeout,
                        trust_env=False,
                    )
            self._client = OpenAI(**client_kwargs)

    def _request_embeddings(self, texts: list[str]) -> np.ndarray:
        """OpenAI Embeddings API를 배치 호출해 L2 정규화된 float32 행렬을 반환한다."""
        kwargs: dict[str, Any] = {"model": self.model_name, "input": texts}
        if self._send_dimensions and self.dimensions > 0:
            kwargs["dimensions"] = self.dimensions
        with self._lock:
            resp = self._client.embeddings.create(**kwargs)
        items = sorted(resp.data, key=lambda item: getattr(item, "index", 0))
        matrix = np.asarray([item.embedding for item in items], dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(texts):
            raise ValueError("OpenAI 임베딩 응답 크기가 입력 배치 크기와 일치하지 않습니다.")
        return _normalize_rows(matrix)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """지문 청크 목록을 배치 단위로 임베딩하여 L2 정규화 float32 행렬을 반환한다."""
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        batches: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            batches.append(self._request_embeddings(batch))
        return np.vstack(batches).astype(np.float32, copy=False)

    def _encode_query_uncached(self, query: str) -> np.ndarray:
        """단일 질의를 캐시 없이 임베딩하여 L2 정규화 float32 벡터를 반환한다."""
        return self._request_embeddings([query])[0]

    def encode_query(self, query: str) -> np.ndarray:
        """단일 질의를 임베딩하여 L2 정규화 float32 벡터를 반환한다."""
        return self._encode_query_cached(query)


def build_dense_encoder(
    dense_cfg: dict[str, Any],
    *,
    device: str | None = None,
    backend: str | None = None,
    **kwargs: Any,
) -> DenseEncoder:
    """설정의 backend 값에 따라 KureEncoder 또는 OpenAIDenseEncoder를 생성한다."""
    raw_backend = (
        backend
        or dense_cfg.get("backend")
        or os.getenv("DENSE_BACKEND")
        or "kure"
    )
    resolved = str(raw_backend).strip().lower()
    if resolved in {"kure", "kure-v3", "kure-v2", "kure-v1", "local", "sentence-transformers"}:
        return KureEncoder(dense_cfg, device=device)
    if resolved in {"openai", "openai-api", "remote"}:
        return OpenAIDenseEncoder(dense_cfg, **kwargs)
    raise ValueError(f"지원하지 않는 밀집 인코더 백엔드입니다: {raw_backend}")
