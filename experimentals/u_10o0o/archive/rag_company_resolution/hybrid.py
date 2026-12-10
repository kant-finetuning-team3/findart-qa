"""ADEN-style block-level BM25 + dense reciprocal rank fusion for FinDart."""
from collections import defaultdict

from retrieval import Index
from structure import Filing


def reciprocal_ranks(bm25, dense, config, tie_key):
    scores = defaultdict(float)
    for ranking, weight in ((bm25, config["bm25_weight"]), (dense, config["dense_weight"])):
        for rank, bid in enumerate(dict.fromkeys(ranking), 1):
            scores[bid] += weight/(config["rrf_constant"]+rank)
    return sorted(scores, key=lambda bid: (-scores[bid], tie_key(bid))), dict(scores)


class HybridIndex(Index):
    def __init__(self, docs, config, database, vector_directory, *, device=None, compare_ranks=False, encoder_factory=None):
        self.filings = [Filing(d["text"]) for d in docs]
        self.positions = {d["document_id"]: i for i, d in enumerate(docs)}
        super().__init__(docs, config["retrieval"], database, filings=self.filings)
        self.hybrid = config["hybrid"]
        self.compare_ranks = compare_ranks
        if encoder_factory is None:
            from dense import DenseBlocks
            encoder_factory = DenseBlocks
        self.dense = encoder_factory(self, self.hybrid, vector_directory, device)

    def unit(self, bid):
        block = self.blocks[bid]
        return self.docs[block.doc]["document_id"], block.start

    def read_evidence(self, hit, query, start_line=None):
        pos = self.positions[hit["document_id"]]
        filing = self.filings[pos]
        anchor = hit["block_start"] if start_line is None else start_line
        if type(anchor) is not int or not 1 <= anchor <= len(filing.lines):
            raise ValueError("Choose a source line inside the observed parent")
        if start_line is not None and not filing.lines[anchor-1].strip():
            raise ValueError("Choose a nonempty source line")
        cap = self.cfg["chars_per_document"]
        if len(self.docs[pos]["text"]) <= cap:
            text, lines = self.docs[pos]["text"], list(range(1, len(filing.lines) + 1))
        else:
            text, lines = filing.assemble(query, anchor-1, cap, directed=start_line is not None)
            if start_line is not None and anchor not in lines:
                raise ValueError("The requested line and its supporting labels exceed the excerpt budget")
            if not lines:  # A single original line can exceed the entire character budget.
                text, lines = self.excerpt(pos, anchor-1)
        return {**hit, "text": text, "full_source_lines": lines, "block_start": anchor,
                "outline": filing.outline(anchor-1), "parent_lines": len(filing.lines)}

    def search_evidence(self, query, company, doc_type):
        allowed = self.eligible(company, doc_type)
        depth = self.hybrid["branch_depth"]
        bm25 = self.bm25_order(query, allowed)[:depth]
        dense = self.dense.rank(query, allowed, depth)
        fused, scores = reciprocal_ranks(bm25, dense, self.hybrid, self.unit)
        sparse_ranks = {bid: i for i, bid in enumerate(bm25, 1)}
        dense_ranks = {bid: i for i, bid in enumerate(dense, 1)}
        prepared = {}
        def passage(bid):
            if bid not in prepared:
                prepared[bid] = self.read_evidence(self.evidence(bid, company, doc_type), query)
            return prepared[bid]
        candidates = []
        for bid in self.distinct_blocks(fused):
            candidates.append({**passage(bid), "bm25_rank": sparse_ranks.get(bid),
                               "dense_rank": dense_ranks.get(bid), "rrf_score": scores[bid]})
        comparison = {}
        if self.compare_ranks:
            for label, ranking in (("bm25", bm25), ("dense", dense), ("rrf", fused)):
                blocks = self.distinct_blocks(ranking)
                comparison[label] = {"retrieved_document_ids": [self.unit(b)[0] for b in blocks],
                    "contexts": [passage(b) for b in blocks[:self.cfg["context_documents"]]]}
        return candidates, comparison

    def search(self, query, company=None, doc_type=None):
        ranked, _ = self.search_evidence(query, company, doc_type)
        return [c["document_id"] for c in ranked], ranked[:self.cfg["context_documents"]]
