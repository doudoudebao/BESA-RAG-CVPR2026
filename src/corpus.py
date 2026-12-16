"""Dataset loading, open-pool corpus construction, and fast sparse/dense/hybrid retrievers."""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "is", "was", "are", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "must",
    "can", "that", "this", "these", "those", "it", "its", "he", "she", "they", "them",
    "their", "his", "her", "who", "whom", "whose", "which", "what", "where", "when", "why",
    "how", "not", "no", "nor", "so", "than", "too", "very", "just", "into", "over", "after",
    "before", "between", "under", "about", "above", "below", "up", "down", "out", "off",
    "if", "then", "also", "both", "same", "each", "more", "most", "other", "some", "such",
    "only", "own", "there", "here", "all", "any", "one", "two", "first", "second",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str, remove_stop: bool = True) -> List[str]:
    toks = TOKEN_RE.findall(text.lower())
    if remove_stop:
        return [t for t in toks if len(t) > 1 and t not in STOPWORDS]
    return toks


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


@dataclass
class QAItem:
    qid: str
    question: str
    answer: str
    qtype: str
    gold_titles: List[str]
    gold_sents: List[Tuple[str, int]]


@dataclass
class Document:
    doc_id: int
    title: str
    sentences: List[str]
    text: str


def load_benchmark(
    path: Path,
    dataset_name: str,
    n_dev: int = 200,
    n_test: int = 1000,
    seed: int = 42,
) -> Tuple[List[QAItem], List[QAItem], List[Document], Dict[str, int]]:
    """Load HotpotQA or 2WikiMultiHopQA and build a shared open-pool corpus."""
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    # Group by question type for stratified sampling
    by_type: Dict[str, List[dict]] = defaultdict(list)
    for ex in raw:
        qtype = ex.get("type", "unknown")
        # Ensure at least 2 distinct gold titles exist
        sfs = ex.get("supporting_facts", [])
        gold_titles = list(dict.fromkeys(sf[0] for sf in sfs))
        if len(gold_titles) >= 2:
            by_type[qtype].append(ex)

    rng = np.random.default_rng(seed)
    total_avail = sum(len(v) for v in by_type.values())
    total_needed = min(n_dev + n_test, total_avail)

    selected: List[dict] = []
    types_sorted = sorted(by_type.keys())
    remaining = total_needed
    for idx, t in enumerate(types_sorted):
        pool = by_type[t]
        if idx == len(types_sorted) - 1:
            k = min(remaining, len(pool))
        else:
            k = min(len(pool), max(1, int(round(total_needed * len(pool) / total_avail))))
            remaining -= k
        perm = rng.permutation(len(pool))[:k]
        selected.extend(pool[i] for i in perm)

    rng.shuffle(selected)

    # Build shared open-pool corpus from all sampled items' context paragraphs
    title_to_sents: Dict[str, List[str]] = {}
    items: List[QAItem] = []
    for ex in selected:
        ctx = ex.get("context", [])
        local_titles = set()
        for pair in ctx:
            title, sents = pair[0], pair[1]
            local_titles.add(title)
            if title not in title_to_sents or len(sents) > len(title_to_sents[title]):
                title_to_sents[title] = list(sents)
        sfs = ex.get("supporting_facts", [])
        gold_titles = list(dict.fromkeys(sf[0] for sf in sfs if sf[0] in local_titles))
        if len(gold_titles) < 2:
            continue
        items.append(
            QAItem(
                qid=str(ex.get("_id", len(items))),
                question=ex["question"],
                answer=str(ex["answer"]),
                qtype=ex.get("type", "unknown"),
                gold_titles=gold_titles,
                gold_sents=[(sf[0], int(sf[1])) for sf in sfs],
            )
        )

    docs: List[Document] = []
    title_to_id: Dict[str, int] = {}
    for doc_id, (title, sents) in enumerate(sorted(title_to_sents.items())):
        text = title + " . " + " ".join(sents)
        docs.append(Document(doc_id=doc_id, title=title, sentences=sents, text=text))
        title_to_id[title] = doc_id

    dev_items = items[:n_dev]
    test_items = items[n_dev : n_dev + n_test]
    return dev_items, test_items, docs, title_to_id


class FastBM25:
    """Vectorized Okapi BM25 retriever using scipy CSR matrix."""

    def __init__(self, docs: Sequence[Document], k1: float = 1.5, b: float = 0.75):
        self.n_docs = len(docs)
        self.k1 = k1
        self.b = b
        self.vocab: Dict[str, int] = {}
        doc_tfs: List[Counter] = []
        df = Counter()
        doc_lens = np.zeros(self.n_docs, dtype=np.float32)

        for i, doc in enumerate(docs):
            # Weight title tokens slightly higher (2x) as standard in Wikipedia IR
            toks = tokenize(doc.title) * 2 + tokenize(" ".join(doc.sentences))
            doc_lens[i] = max(len(toks), 1)
            tf = Counter(toks)
            doc_tfs.append(tf)
            for term in tf:
                df[term] += 1

        self.avgdl = float(np.mean(doc_lens))
        self.idf = np.zeros(len(df), dtype=np.float32)
        for idx, (term, freq) in enumerate(df.items()):
            self.vocab[term] = idx
            self.idf[idx] = math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)

        rows, cols, vals = [], [], []
        for doc_id, tf in enumerate(doc_tfs):
            dl = doc_lens[doc_id]
            denom_base = k1 * (1.0 - b + b * dl / self.avgdl)
            for term, count in tf.items():
                tid = self.vocab[term]
                score = (count * (k1 + 1.0)) / (count + denom_base) * self.idf[tid]
                rows.append(doc_id)
                cols.append(tid)
                vals.append(score)

        # Store as (n_docs x vocab) CSC for ultra-fast column slicing
        self.mat = sparse.csc_matrix(
            (np.array(vals, dtype=np.float32), (rows, cols)),
            shape=(self.n_docs, len(self.vocab)),
            dtype=np.float32,
        )

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        q_toks = tokenize(query)
        if not q_toks:
            return []
        q_counts = Counter(q_toks)
        cols = []
        weights = []
        for term, cnt in q_counts.items():
            tid = self.vocab.get(term)
            if tid is not None:
                cols.append(tid)
                weights.append(float(cnt))
        if not cols:
            return []
        sub = self.mat[:, cols]
        scores = np.asarray(sub.dot(np.array(weights, dtype=np.float32))).ravel()
        if top_k >= self.n_docs:
            order = np.argsort(-scores)
        else:
            part = np.argpartition(-scores, top_k)[:top_k]
            order = part[np.argsort(-scores[part])]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0.0]


class FastDenseLSA:
    """Fast deterministic dense semantic retriever (L2-normalized TF-IDF + Truncated SVD)."""

    def __init__(self, docs: Sequence[Document], dim: int = 192):
        self.n_docs = len(docs)
        self.vocab: Dict[str, int] = {}
        df = Counter()
        doc_tfs: List[Counter] = []

        for doc in docs:
            toks = tokenize(doc.title) * 2 + tokenize(" ".join(doc.sentences))
            # Add word bigrams for phrase semantics
            bigrams = [f"{toks[j]}_{toks[j+1]}" for j in range(len(toks) - 1)]
            tf = Counter(toks)
            for bg in bigrams:
                tf[bg] += 1
            doc_tfs.append(tf)
            for term in tf:
                df[term] += 1

        # Filter rare terms (df >= 2) to keep SVD clean and fast
        kept = [t for t, c in df.items() if c >= 2]
        self.vocab = {t: i for i, t in enumerate(kept)}
        self.idf = np.array(
            [math.log((self.n_docs + 1.0) / (df[t] + 1.0)) + 1.0 for t in kept],
            dtype=np.float32,
        )

        rows, cols, vals = [], [], []
        for doc_id, tf in enumerate(doc_tfs):
            for term, cnt in tf.items():
                tid = self.vocab.get(term)
                if tid is not None:
                    rows.append(doc_id)
                    cols.append(tid)
                    vals.append((1.0 + math.log(cnt)) * self.idf[tid])

        tfidf = sparse.csr_matrix(
            (np.array(vals, dtype=np.float32), (rows, cols)),
            shape=(self.n_docs, len(self.vocab)),
            dtype=np.float32,
        )
        # Row L2 normalize
        norms = np.sqrt(np.asarray(tfidf.multiply(tfidf).sum(axis=1)).ravel()) + 1e-12
        tfidf = sparse.diags(1.0 / norms).dot(tfidf)

        k = min(dim, min(tfidf.shape) - 2)
        u, s, vt = svds(tfidf.astype(np.float32), k=k)
        # Sort descending singular values
        idx = np.argsort(-s)
        u, s, vt = u[:, idx], s[idx], vt[idx, :]
        doc_emb = u * s[None, :]
        doc_norms = np.linalg.norm(doc_emb, axis=1, keepdims=True) + 1e-12
        self.doc_emb = (doc_emb / doc_norms).astype(np.float32)
        self.proj = vt.T.astype(np.float32)  # (vocab, k)

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        toks = tokenize(query)
        if not toks:
            return []
        bigrams = [f"{toks[j]}_{toks[j+1]}" for j in range(len(toks) - 1)]
        tf = Counter(toks)
        for bg in bigrams:
            tf[bg] += 1
        q_vec = np.zeros(self.proj.shape[1], dtype=np.float32)
        total_w = 0.0
        for term, cnt in tf.items():
            tid = self.vocab.get(term)
            if tid is not None:
                w = (1.0 + math.log(cnt)) * self.idf[tid]
                q_vec += w * self.proj[tid]
                total_w += w
        if total_w == 0.0:
            return []
        q_norm = float(np.linalg.norm(q_vec)) + 1e-12
        q_vec /= q_norm
        scores = self.doc_emb.dot(q_vec)
        if top_k >= self.n_docs:
            order = np.argsort(-scores)
        else:
            part = np.argpartition(-scores, top_k)[:top_k]
            order = part[np.argsort(-scores[part])]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0.0]


class HybridRRFRetriever:
    """Reciprocal Rank Fusion (RRF) combining BM25 and Dense LSA."""

    def __init__(self, bm25: FastBM25, dense: FastDenseLSA, rrf_k: int = 60, w_bm25: float = 0.80):
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.w_bm25 = w_bm25
        self.w_dense = 1.0 - w_bm25

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        pool_k = max(top_k * 4, 40)
        b_res = self.bm25.retrieve(query, top_k=pool_k)
        d_res = self.dense.retrieve(query, top_k=pool_k)
        fused: Dict[int, float] = defaultdict(float)
        for rank, (doc_id, _) in enumerate(b_res, start=1):
            fused[doc_id] += self.w_bm25 / (self.rrf_k + rank)
        for rank, (doc_id, _) in enumerate(d_res, start=1):
            fused[doc_id] += self.w_dense / (self.rrf_k + rank)
        ordered = sorted(fused.items(), key=lambda x: -x[1])[:top_k]
        return ordered
