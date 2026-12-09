"""검색기(BM25/Dense/Hybrid), Cross-Encoder 재정렬기, 엔티티 추출 및 문맥 조립기."""

from __future__ import annotations

from collections import defaultdict
import gc
import hashlib
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from .config import (
    CACHE_DIR,
    DEFAULT_DENSE_MODEL,
    DEFAULT_RERANK_MODEL,
    Chunk,
    ContextEntry,
    DocumentRecord,
    RetrievedItem,
)
from src.evaluation.io import text_hash

# 10개 공식 기업 및 단일 약칭 탐지 패턴
_ENTITY_PATTERNS: dict[str, list[str]] = {
    "삼성전자": [r"삼성\s*전자", r"삼전", r"Samsung\s*Electronics"],
    "LG전자": [r"LG\s*전자", r"엘지\s*전자", r"(?<![A-Za-z])LGE(?![A-Za-z])"],
    "SK텔레콤": [
        r"SK\s*텔레콤",
        r"(?<![A-Za-z])SKT(?![A-Za-z])",
        r"에스케이\s*텔레콤",
    ],
    "SK하이닉스": [r"SK\s*하이닉스", r"에스케이\s*하이닉스", r"하이닉스"],
    "현대자동차": [r"현대\s*자동차(?!\s*그룹)", r"현대차(?!\s*그룹)", r"Hyundai\s*Motor"],
    "기아": [
        r"기아\s*자동차",
        r"기아차",
        r"(?<![가-힣A-Za-z])기아(?![가-힣])",
        r"(?<![A-Za-z])(?:KIA|Kia)(?![A-Za-z])",
    ],
    "한국전력": [
        r"한국\s*전력\s*공사",
        r"한국\s*전력",
        r"한전(?!KPS|KDN|기술|MCS|원자력)",
        r"(?<![A-Za-z])KEPCO(?![A-Za-z])",
    ],
    "국민은행": [r"KB\s*국민\s*은행", r"국민\s*은행", r"케이비\s*국민\s*은행"],
    "HMM": [r"(?<![A-Za-z])HMM(?![A-Za-z])", r"에이치엠엠", r"현대상선"],
    "두나무": [r"두나무", r"Dunamu"],
}

_SINGLE_SHORT_PATTERNS: dict[str, list[str]] = {
    "삼성전자": [
        r"삼성(?!\s*(?:전자|증권|생명|화재|물산|SDI|SDS|전기|디스플레이|바이오|카드|중공업|엔지니어링|자산|E&A|그룹|글로벌))"
    ],
    "LG전자": [
        r"(?<![A-Za-z])LG(?!\s*(?:전자|화학|에너지|디스플레이|이노텍|유플러스|U\+|CNS|생활건강|헬로비전|그룹|마그나|사이언스파크|경영개발원|[A-Za-z]))"
    ],
    "국민은행": [
        r"(?<![A-Za-z])KB(?!\s*(?:국민|금융|증권|손해|카드|캐피탈|생명|라이프|자산|저축|부동산|데이타|[A-Za-z]))"
    ],
}

# 거래 상대방·객체 맥락 탐지 패턴 (주어가 아닌 경우 필터링 방지)
_COUNTERPARTY_SUFFIX = r"(?:으로부터|로\s*부터|에게|와\s*체결|과\s*체결|을\s*대상|를\s*대상|로부터\s*취득|와의\s*거래|과의\s*거래)"
_GROUP_AMBIG_RE: list[tuple[str, str, list[str]]] = [
    (
        "SK",
        r"(?<![A-Za-z])SK(?!(?:텔레콤|하이닉스|T(?![A-Za-z])|[A-Za-z]))|SK\s*그룹",
        ["SK텔레콤", "SK하이닉스"],
    ),
    (
        "현대그룹",
        r"현대\s*(?:차\s*그룹|자동차\s*그룹|그룹)",
        ["현대자동차", "기아"],
    ),
]

_FALLBACK_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\.\-%]*|[가-힣]{1,}")
_KIWI_POS_PREFIXES = ("NN", "SL", "SN", "SH", "NR", "NP", "VV", "VA", "XR")


def extract_subject_company(question: str) -> dict[str, Any]:
    """질문에서 확정 주어 기업, 거래 상대방, 복수 그룹 약칭 모호성 여부를 추출한다."""
    matched: list[tuple[str, bool]] = []
    for comp, pats in _ENTITY_PATTERNS.items():
        found_spans = [m for p in pats for m in re.finditer(p, question)]
        if not found_spans:
            continue
        is_counterparty_only = all(
            bool(re.match(_COUNTERPARTY_SUFFIX, question[m.end() : m.end() + 14].strip()))
            for m in found_spans
        )
        matched.append((comp, is_counterparty_only))

    if not matched:
        for comp, pats in _SINGLE_SHORT_PATTERNS.items():
            found_spans = [m for p in pats for m in re.finditer(p, question)]
            if found_spans:
                is_cp = all(
                    bool(
                        re.match(
                            _COUNTERPARTY_SUFFIX,
                            question[m.end() : m.end() + 14].strip(),
                        )
                    )
                    for m in found_spans
                )
                matched.append((comp, is_cp))

    subjects = [c for c, is_cp in matched if not is_cp]
    counterparties = [c for c, is_cp in matched if is_cp]

    ambig_label = None
    ambig_candidates: list[str] = []
    if not subjects:
        for label, pat, cands in _GROUP_AMBIG_RE:
            if re.search(pat, question):
                ambig_label = label
                ambig_candidates = list(cands)
                break

    subject_company = subjects[0] if len(subjects) == 1 else None
    return {
        "subject_company": subject_company,
        "subject_candidates": subjects or ambig_candidates,
        "counterparty_mentions": counterparties,
        "ambiguous_group": ambig_label,
        "has_exact_company": subject_company is not None,
    }


def _simple_tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for tok in _FALLBACK_TOKEN_RE.findall(text):
        tl = tok.lower()
        tokens.append(tl)
        # 긴 한글 어절은 2글자 접두·접미 서브토큰을 보조로 추가하지 않고 원형을 유지한다.
    return tokens


class KiwiTokenizer:
    """한국어 공시 텍스트용 Kiwi 형태소·수치·영문 혼합 토크나이저."""

    def __init__(self, use_kiwi: bool = True) -> None:
        self.use_kiwi = use_kiwi
        self._kiwi = None
        if use_kiwi:
            from kiwipiepy import Kiwi

            self._kiwi = Kiwi()

    def tokenize(self, text: str) -> list[str]:
        """텍스트에서 내용어 형태소와 숫자/영문 원형 토큰을 함께 추출한다."""
        if not self.use_kiwi or self._kiwi is None:
            return _simple_tokenize(text)
        tokens: list[str] = []
        for tok in self._kiwi.tokenize(text):
            if tok.tag.startswith(_KIWI_POS_PREFIXES):
                form = tok.form.strip().lower()
                if len(form) >= 2 or tok.tag in ("SN", "SL", "NR"):
                    tokens.append(form)
        # 하이픈·소수점·단위가 붙은 복합 숫자·계정 표기도 원형으로 보강한다.
        for raw_tok in re.findall(r"[A-Za-z0-9]+(?:[.\-%/][A-Za-z0-9]+)*", text):
            rt = raw_tok.lower()
            if rt not in tokens:
                tokens.append(rt)
        return tokens if tokens else _simple_tokenize(text)


class BM25Index:
    """코퍼스 청크 집합에 대한 BM25 키워드 검색 인덱스."""

    def __init__(
        self,
        chunks: list[Chunk],
        tokenizer: KiwiTokenizer | None = None,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        self.chunks = chunks
        self.tokenizer = tokenizer or KiwiTokenizer(use_kiwi=True)
        self.chunk_id_to_idx = {c.chunk_id: idx for idx, c in enumerate(chunks)}
        tokenized = [self.tokenizer.tokenize(c.search_text) for c in chunks]
        self._bm25 = BM25Okapi(tokenized, k1=k1, b=b)

    def search(
        self,
        query: str,
        top_k: int = 20,
        company_filter: str | None = None,
    ) -> list[tuple[int, float]]:
        """질의에 대한 상위 (chunk_index, bm25_score) 목록을 반환한다."""
        q_tokens = self.tokenizer.tokenize(query)
        scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        if company_filter:
            mask = np.array(
                [c.company == company_filter for c in self.chunks], dtype=bool
            )
            scores = np.where(mask, scores, -1e9)
        limit = min(top_k, len(self.chunks))
        top_indices = np.argsort(-scores)[:limit]
        return [
            (int(idx), float(scores[idx]))
            for idx in top_indices
            if scores[idx] > -1e8
        ]


class DenseIndex:
    """BGE-M3 등 임베딩 기반 Dense 검색 인덱스 (디스크 캐싱 및 메모리 해제 지원)."""

    def __init__(
        self,
        chunks: list[Chunk],
        cache_key: str,
        model_name: str = DEFAULT_DENSE_MODEL,
        cache_dir: Path = CACHE_DIR,
        device: str | None = None,
        batch_size: int = 32,
        embeddings: np.ndarray | None = None,
    ) -> None:
        self.chunks = chunks
        self.cache_key = cache_key
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.batch_size = batch_size
        self._device = device
        self._model = None
        self.embeddings: np.ndarray | None = embeddings

        if self.embeddings is None:
            self._load_or_encode()

    def _corpus_signature(self) -> str:
        h = hashlib.sha256()
        h.update(self.model_name.encode("utf-8"))
        for c in self.chunks:
            h.update(c.chunk_id.encode("utf-8"))
            h.update(str(c.char_len).encode("utf-8"))
        return h.hexdigest()[:16]

    def _cache_path(self) -> Path:
        return self.cache_dir / f"dense_{self.cache_key}_{self._corpus_signature()}.npz"

    def _ensure_model(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.float16 if dev.startswith("cuda") else torch.float32
            self._model = SentenceTransformer(
                self.model_name,
                device=dev,
                model_kwargs={"torch_dtype": dtype},
            )
        return self._model

    def _load_or_encode(self) -> None:
        path = self._cache_path()
        if path.exists():
            data = np.load(path)
            emb = data["embeddings"]
            if emb.shape[0] == len(self.chunks):
                self.embeddings = emb.astype(np.float32, copy=False)
                return

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        model = self._ensure_model()
        texts = [c.search_text for c in self.chunks]
        emb = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        self.embeddings = np.asarray(emb, dtype=np.float32)
        np.savez_compressed(path, embeddings=self.embeddings.astype(np.float16))

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        """질의 문장 목록을 정규화된 임베딩 벡터로 변환한다."""
        if not queries:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._ensure_model()
        emb = model.encode(
            queries,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(emb, dtype=np.float32)

    def search_with_query_vec(
        self,
        query_vec: np.ndarray,
        top_k: int = 20,
        company_filter: str | None = None,
    ) -> list[tuple[int, float]]:
        """사전 인코딩된 질의 벡터로 상위 (chunk_index, cosine_sim) 목록을 반환한다."""
        assert self.embeddings is not None
        scores = self.embeddings @ query_vec.astype(np.float32)
        if company_filter:
            mask = np.array(
                [c.company == company_filter for c in self.chunks], dtype=bool
            )
            scores = np.where(mask, scores, -1e9)
        limit = min(top_k, len(self.chunks))
        top_indices = np.argsort(-scores)[:limit]
        return [
            (int(idx), float(scores[idx]))
            for idx in top_indices
            if scores[idx] > -1e8
        ]

    def search(
        self,
        query: str,
        top_k: int = 20,
        company_filter: str | None = None,
    ) -> list[tuple[int, float]]:
        """단일 질의를 인코딩한 뒤 상위 청크를 검색한다."""
        q_vec = self.encode_queries([query])[0]
        return self.search_with_query_vec(
            q_vec, top_k=top_k, company_filter=company_filter
        )

    def unload(self) -> None:
        """GPU 메모리 확보를 위해 로드된 임베딩 모델을 해제한다."""
        if self._model is not None:
            del self._model
            self._model = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


class CrossEncoderReranker:
    """BGE Cross-Encoder 기반 배치 재정렬기 (8GB VRAM 보호를 위해 선택적 언로드 지원)."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANK_MODEL,
        device: str | None = None,
        max_length: int = 1024,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self._device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> tuple[Any, Any, str]:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self._model is None or self._tokenizer is None:
            dtype = torch.float16 if dev.startswith("cuda") else torch.float32
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, torch_dtype=dtype
            ).to(dev)
            self._model.eval()
        return self._tokenizer, self._model, dev

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """(질문, 청크) 쌍 목록의 시그모이드 정규화(0~1) 관련도 점수를 반환한다."""
        if not pairs:
            return []
        import torch

        tokenizer, model, dev = self._ensure_loaded()
        scores: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(pairs), self.batch_size):
                batch = pairs[start : start + self.batch_size]
                q_list = [p[0] for p in batch]
                d_list = [p[1] for p in batch]
                enc = tokenizer(
                    q_list,
                    d_list,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(dev)
                logits = model(**enc).logits.view(-1).float()
                probs = torch.sigmoid(logits).cpu().tolist()
                scores.extend(float(x) for x in probs)
        return scores

    def unload(self) -> None:
        """GPU VRAM 확보를 위해 재정렬 모델과 토크나이저를 해제한다."""
        if self._model is not None or self._tokenizer is not None:
            del self._model
            del self._tokenizer
            self._model = None
            self._tokenizer = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[int, float]]],
    weights: list[float] | None = None,
    k: int = 60,
    top_n: int = 20,
) -> list[tuple[int, float, dict[int, int]]]:
    """여러 순위 리스트를 RRF(Reciprocal Rank Fusion)로 병합한다."""
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    fused: dict[int, float] = defaultdict(float)
    ranks_by_list: dict[int, dict[int, int]] = defaultdict(dict)
    for list_idx, ranked in enumerate(ranked_lists):
        w = weights[list_idx]
        for rank_1, (chunk_idx, _) in enumerate(ranked, start=1):
            fused[chunk_idx] += w / (k + rank_1)
            ranks_by_list[chunk_idx][list_idx] = rank_1
    sorted_items = sorted(fused.items(), key=lambda x: -x[1])[:top_n]
    return [(cid, score, ranks_by_list[cid]) for cid, score in sorted_items]


def apply_soft_entity_boost(
    items: list[RetrievedItem],
    entity_info: dict[str, Any],
    boost_weight: float = 0.15,
) -> list[RetrievedItem]:
    """확정 주어 기업이 있을 때 하드 필터 대신 점수 가산(Soft Boost)만 적용한다."""
    subj = entity_info.get("subject_company")
    if not subj:
        return sorted(items, key=lambda x: -x.score)

    adjusted: list[RetrievedItem] = []
    for item in items:
        bonus = boost_weight if item.chunk.company == subj else 0.0
        adjusted.append(
            RetrievedItem(
                chunk=item.chunk,
                score=item.score + bonus,
                bm25_rank=item.bm25_rank,
                dense_rank=item.dense_rank,
                rerank_score=item.rerank_score,
                boost=bonus,
            )
        )
    adjusted.sort(key=lambda x: -x.score)
    return adjusted


def _make_context_sha256(contexts: list[ContextEntry]) -> str:
    joined = "\n\n".join(c.text for c in contexts)
    return text_hash(joined)


def assemble_contexts(
    retrieved: list[RetrievedItem],
    docs: dict[str, DocumentRecord],
    mode: str = "parent_child",
    max_chars: int = 7500,
    top_k_chunks: int = 4,
) -> tuple[list[ContextEntry], str, list[str]]:
    """검색된 청크를 최종 LLM 입력 문맥 배열과 해시로 조립한다."""
    if not retrieved:
        return [], text_hash(""), []

    if mode in {"naive_topk", "section_topk"}:
        # naive_topk(R0~R2, R_hybrid) 또는 section_topk(v2: 섹션 확장 + 점수 컷오프)
        is_v2 = mode == "section_topk"
        chosen_by_doc: dict[str, list[str]] = {}
        doc_order: list[str] = []
        used_chars = 0

        top1_doc_id = retrieved[0].chunk.parent_doc_id
        top1_rr = retrieved[0].rerank_score

        for idx, item in enumerate(retrieved[:top_k_chunks]):
            c = item.chunk
            if is_v2 and idx >= 1 and top1_rr is not None and item.rerank_score is not None:
                # v2 노이즈 컷오프: 타사 하위 청크가 점수 기준에 미달하면 문맥에서 제외한다.
                same_top1_doc = c.parent_doc_id == top1_doc_id
                if same_top1_doc:
                    if item.rerank_score < 0.08:
                        continue
                else:
                    if item.rerank_score < 0.15 or item.rerank_score < top1_rr * 0.38:
                        continue

            if is_v2 and c.parent_section_text.strip():
                piece = c.parent_section_text.strip()
                # 동일 문서 내 기존 포함 조각과 완전히 겹치면 중복 삽입을 피한다.
                existing = chosen_by_doc.get(c.parent_doc_id, [])
                if any(piece in ex or ex in piece for ex in existing):
                    if any(len(piece) > len(ex) and ex in piece for ex in existing):
                        # 더 긴 섹션 텍스트로 교체할 여지가 있으면 raw_text와 중복 없는 것만 유지
                        pass
                    else:
                        continue
            else:
                piece = c.raw_text.strip()

            if not piece:
                continue
            if used_chars + len(piece) > max_chars and doc_order:
                remain = max_chars - used_chars
                if remain < 250:
                    break
                piece = piece[:remain].strip()
            if c.parent_doc_id not in chosen_by_doc:
                chosen_by_doc[c.parent_doc_id] = []
                doc_order.append(c.parent_doc_id)
            chosen_by_doc[c.parent_doc_id].append(piece)
            used_chars += len(piece)

        contexts = [
            ContextEntry(
                document_id=did,
                text="\n\n...\n\n".join(chosen_by_doc[did]),
            )
            for did in doc_order
        ]
        retrieved_ids = []
        for item in retrieved:
            if item.chunk.parent_doc_id not in retrieved_ids:
                retrieved_ids.append(item.chunk.parent_doc_id)
        return contexts, _make_context_sha256(contexts), retrieved_ids

    # Parent-Child 모드 (R3~R5, M0~M2): 부모 문서 단위 점수로 Top-1 원문 전체 우선 투입
    doc_scores: dict[str, float] = {}
    best_chunk_by_doc: dict[str, RetrievedItem] = {}
    second_chunk_by_doc: dict[str, RetrievedItem] = {}
    for item in retrieved:
        did = item.chunk.parent_doc_id
        if did not in best_chunk_by_doc:
            best_chunk_by_doc[did] = item
            doc_scores[did] = item.score
        elif did not in second_chunk_by_doc:
            second_chunk_by_doc[did] = item
            doc_scores[did] += 0.1 * max(0.0, item.score)

    ranked_doc_ids = sorted(doc_scores.keys(), key=lambda d: -doc_scores[d])
    top1_id = ranked_doc_ids[0]
    top1_doc = docs[top1_id]
    top1_header = f"[회사명: {top1_doc.company} | 공시종류: {top1_doc.doc_type}]"
    top1_text = f"{top1_header}\n{top1_doc.text.strip()}"

    if len(top1_text) > max_chars:
        # 7,500자를 초과하는 극히 드문 경우 최고 득점 섹션을 먼저 넣고 앞부분을 보강한다.
        best_sec = best_chunk_by_doc[top1_id].chunk.parent_section_text
        if best_sec and best_sec not in top1_text[: max_chars - 500]:
            remain = max(0, max_chars - len(best_sec) - len(top1_header) - 20)
            top1_text = f"{top1_header}\n{top1_doc.text[:remain].strip()}\n\n[관련 핵심 구간]\n{best_sec}"[
                :max_chars
            ]
        else:
            top1_text = top1_text[:max_chars]

    contexts = [ContextEntry(document_id=top1_id, text=top1_text)]
    remain_budget = max_chars - len(top1_text)

    # 남은 예산이 충분하고 Top-2 문서 점수가 Top-1과 근접할 때만 Top-2 핵심 섹션을 추가한다.
    if len(ranked_doc_ids) >= 2 and remain_budget >= 1500:
        top2_id = ranked_doc_ids[1]
        top1_sc = max(1e-6, doc_scores[top1_id])
        top2_sc = doc_scores[top2_id]
        if top2_sc >= top1_sc * 0.72:
            top2_sec = best_chunk_by_doc[top2_id].chunk.parent_section_text.strip()
            if top2_sec:
                contexts.append(
                    ContextEntry(
                        document_id=top2_id,
                        text=top2_sec[:remain_budget],
                    )
                )

    return contexts, _make_context_sha256(contexts), ranked_doc_ids
