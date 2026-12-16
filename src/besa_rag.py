"""BESA-RAG and baseline Agentic RAG controllers (training-free, model-agnostic)."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from corpus import Document, tokenize

ENTITY_RE = re.compile(
    r"\b[A-Z][a-zA-Z0-9'\-]*(?:\s+(?:of|the|in|for|and|de|da|van|von|la|le)?\s*[A-Z][a-zA-Z0-9'\-]*){0,4}\b"
)
QUOTED_RE = re.compile(r'["“]([^"”]{2,60})["”]')

GENERIC_CAPS = {
    "the", "a", "an", "in", "on", "at", "to", "for", "of", "by", "from", "with", "as",
    "he", "she", "it", "they", "we", "you", "his", "her", "its", "their", "this", "that",
    "these", "those", "which", "what", "who", "whom", "whose", "where", "when", "why", "how",
    "is", "was", "were", "are", "did", "does", "do", "has", "have", "had", "can", "could",
    "would", "should", "also", "both", "same", "between", "after", "before", "during",
    "however", "although", "while", "since", "because", "there", "here", "many", "some",
    "most", "more", "other", "first", "second", "third", "new", "old", "one", "two", "three",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "american", "british", "english", "french", "german", "chinese",
    "japanese", "italian", "spanish", "indian", "russian", "canadian", "australian",
}

COMPARISON_CUES = (
    "both", "same", "more", "less", "older", "younger", "earlier", "later",
    "longer", "shorter", "larger", "smaller", "higher", "lower", "compare",
    "or", "either", "neither", "who was born first", "which film came out first",
    "which came first", "which was founded first",
)


def norm_entity(s: str) -> str:
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"[^a-zA-Z0-9\s]", " ", s).lower()
    return " ".join(s.split())


def extract_entities(text: str, is_question: bool = False) -> List[str]:
    """Extract candidate named entities / multi-word capitalized phrases from text."""
    found: List[str] = []
    seen: Set[str] = set()

    for m in QUOTED_RE.findall(text):
        ne = norm_entity(m)
        if len(ne) >= 2 and ne not in GENERIC_CAPS and ne not in seen:
            seen.add(ne)
            found.append(m.strip())

    for m in ENTITY_RE.finditer(text):
        span = m.group(0).strip()
        words = span.split()
        while words and words[0].lower() in GENERIC_CAPS:
            words.pop(0)
        while words and words[-1].lower() in {"of", "the", "in", "for", "and"}:
            words.pop()
        if not words:
            continue
        cleaned = " ".join(words)
        ne = norm_entity(cleaned)
        if len(ne) < 2 or ne in GENERIC_CAPS:
            continue
        if not is_question and len(words) == 1 and len(ne) <= 3:
            continue
        if ne not in seen:
            seen.add(ne)
            found.append(cleaned)
    return found


def is_comparison_query(question: str, q_anchors: List[str]) -> bool:
    ql = question.lower()
    if len(q_anchors) >= 2:
        for cue in COMPARISON_CUES:
            if f" {cue} " in f" {ql} " or ql.startswith(cue + " "):
                return True
        if " and " in ql and ql.startswith(("are ", "were ", "do ", "did ")):
            return True
    return False


def title_matches_entity(title_norm: str, ent_norm: str) -> bool:
    if not title_norm or not ent_norm:
        return False
    if title_norm == ent_norm:
        return True
    if len(ent_norm) >= 4 and (ent_norm in title_norm or title_norm in ent_norm):
        t_toks = set(title_norm.split())
        e_toks = set(ent_norm.split())
        overlap = len(t_toks & e_toks)
        if overlap >= min(len(t_toks), len(e_toks)) and overlap >= 1:
            return True
    return False


class CorpusEntityStats:
    """Lightweight precomputed entity/token IDF statistics over the corpus (training-free)."""

    def __init__(self, docs: Sequence[Document]):
        self.n_docs = len(docs)
        self.doc_title_norm: List[str] = [norm_entity(d.title) for d in docs]
        self.doc_entities: List[List[str]] = []
        self.doc_entities_norm: List[Set[str]] = []
        df_ent = Counter()
        for doc in docs:
            ents = extract_entities(" ".join(doc.sentences), is_question=False)
            self.doc_entities.append(ents)
            norms = {norm_entity(e) for e in ents}
            self.doc_entities_norm.append(norms)
            for ne in norms:
                df_ent[ne] += 1
        self.ent_idf: Dict[str, float] = {
            ne: math.log((self.n_docs + 1.0) / (cnt + 1.0)) + 1.0
            for ne, cnt in df_ent.items()
        }
        self.title_norm_set: Set[str] = set(self.doc_title_norm)

    def get_idf(self, ent_norm: str) -> float:
        return self.ent_idf.get(ent_norm, math.log(self.n_docs + 1.0) + 1.0)


@dataclass
class RetrievalTrace:
    final_doc_ids: List[int]
    hops_used: int
    stopped_early: bool
    step_doc_sets: List[List[int]] = field(default_factory=list)
    step_queries: List[str] = field(default_factory=list)
    step_coverage: List[float] = field(default_factory=list)
    step_gain: List[float] = field(default_factory=list)
    selected_bridges: List[str] = field(default_factory=list)


def _merge_ranked(
    pool_scores: Dict[int, float],
    new_results: List[Tuple[int, float]],
    step_weight: float = 1.0,
) -> List[Tuple[int, float]]:
    """Fair rank-based cross-hop RRF fusion so strong follow-up hop docs enter top-K."""
    if not new_results:
        return sorted(pool_scores.items(), key=lambda x: -x[1])
    for rank, (doc_id, _) in enumerate(new_results, start=1):
        rrf_s = step_weight / (10.0 + rank)
        pool_scores[doc_id] = pool_scores.get(doc_id, 0.0) + rrf_s
    return sorted(pool_scores.items(), key=lambda x: -x[1])


def run_single_hop(question: str, retriever, top_k: int = 5) -> RetrievalTrace:
    res = retriever.retrieve(question, top_k=top_k)
    doc_ids = [d for d, _ in res]
    return RetrievalTrace(
        final_doc_ids=doc_ids[:top_k],
        hops_used=1,
        stopped_early=False,
        step_doc_sets=[doc_ids[:top_k]],
        step_queries=[question],
    )


def run_prf_iter(
    question: str,
    retriever,
    docs: Sequence[Document],
    t_max: int = 3,
    top_k: int = 5,
    per_hop_k: int = 5,
) -> RetrievalTrace:
    """Fixed-budget Pseudo-Relevance Feedback (PRF) iterative expansion."""
    pool_scores: Dict[int, float] = {}
    step_sets: List[List[int]] = []
    step_queries: List[str] = []
    q_cur = question
    q_toks_seen = set(tokenize(question))

    for t in range(1, t_max + 1):
        step_queries.append(q_cur)
        res = retriever.retrieve(q_cur, top_k=per_hop_k)
        ranked = _merge_ranked(pool_scores, res, step_weight=1.0 if t == 1 else 0.90)
        step_sets.append([d for d, _ in ranked[:top_k]])
        if t < t_max and res:
            tf = Counter()
            for doc_id, _ in res[:2]:
                for tok in tokenize(docs[doc_id].text):
                    if tok not in q_toks_seen:
                        tf[tok] += 1
            exp_terms = [w for w, _ in tf.most_common(6)]
            q_toks_seen.update(exp_terms)
            q_cur = " ".join(exp_terms) + " " + question

    final_ids = [d for d, _ in sorted(pool_scores.items(), key=lambda x: -x[1])[:top_k]]
    return RetrievalTrace(
        final_doc_ids=final_ids,
        hops_used=t_max,
        stopped_early=False,
        step_doc_sets=step_sets,
        step_queries=step_queries,
    )


def run_entity_iter_fixed(
    question: str,
    retriever,
    docs: Sequence[Document],
    stats: CorpusEntityStats,
    t_max: int = 3,
    top_k: int = 5,
    per_hop_k: int = 5,
) -> RetrievalTrace:
    """Fixed-budget IRCoT-style naive entity expansion without bridge-salience or stopping."""
    pool_scores: Dict[int, float] = {}
    step_sets: List[List[int]] = []
    step_queries: List[str] = []
    used_ents: Set[str] = {norm_entity(e) for e in extract_entities(question, is_question=True)}
    q_cur = question

    for t in range(1, t_max + 1):
        step_queries.append(q_cur)
        res = retriever.retrieve(q_cur, top_k=per_hop_k)
        ranked = _merge_ranked(pool_scores, res, step_weight=1.0 if t == 1 else 0.92)
        step_sets.append([d for d, _ in ranked[:top_k]])
        if t < t_max and res:
            next_ent = None
            for doc_id, _ in res[:2]:
                for ent in stats.doc_entities[doc_id]:
                    ne = norm_entity(ent)
                    if ne not in used_ents:
                        next_ent = ent
                        used_ents.add(ne)
                        break
                if next_ent:
                    break
            q_cur = f"{next_ent} {next_ent} {question}" if next_ent else question

    final_ids = [d for d, _ in sorted(pool_scores.items(), key=lambda x: -x[1])[:top_k]]
    return RetrievalTrace(
        final_doc_ids=final_ids,
        hops_used=t_max,
        stopped_early=False,
        step_doc_sets=step_sets,
        step_queries=step_queries,
    )


def run_score_thresh_stop(
    question: str,
    retriever,
    docs: Sequence[Document],
    stats: CorpusEntityStats,
    t_max: int = 3,
    top_k: int = 5,
    per_hop_k: int = 5,
    score_thresh: float = 1.25,
) -> RetrievalTrace:
    """Adaptive stopping based on scale-invariant z-score of top-1 retrieval score."""
    pool_scores: Dict[int, float] = {}
    step_sets: List[List[int]] = []
    step_queries: List[str] = []
    used_ents: Set[str] = {norm_entity(e) for e in extract_entities(question, is_question=True)}
    q_cur = question
    stopped_early = False
    hops = t_max

    for t in range(1, t_max + 1):
        step_queries.append(q_cur)
        res = retriever.retrieve(q_cur, top_k=per_hop_k)
        ranked = _merge_ranked(pool_scores, res, step_weight=1.0 if t == 1 else 0.92)
        step_sets.append([d for d, _ in ranked[:top_k]])

        if len(res) >= 3:
            vals = np.array([s for _, s in res], dtype=np.float64)
            z_top1 = float((vals[0] - vals.mean()) / (vals.std() + 1e-12))
        else:
            z_top1 = 2.0

        if t < t_max and z_top1 >= score_thresh:
            hops = t
            stopped_early = True
            break

        if t < t_max and res:
            next_ent = None
            for doc_id, _ in res[:2]:
                for ent in stats.doc_entities[doc_id]:
                    ne = norm_entity(ent)
                    if ne not in used_ents:
                        next_ent = ent
                        used_ents.add(ne)
                        break
                if next_ent:
                    break
            q_cur = f"{next_ent} {next_ent} {question}" if next_ent else question

    final_ids = [d for d, _ in sorted(pool_scores.items(), key=lambda x: -x[1])[:top_k]]
    return RetrievalTrace(
        final_doc_ids=final_ids,
        hops_used=hops,
        stopped_early=stopped_early,
        step_doc_sets=step_sets,
        step_queries=step_queries,
    )


def run_margin_drop_stop(
    question: str,
    retriever,
    docs: Sequence[Document],
    stats: CorpusEntityStats,
    t_max: int = 3,
    top_k: int = 5,
    per_hop_k: int = 5,
    gain_eps: float = 0.40,
) -> RetrievalTrace:
    """Adaptive stopping when new-document fraction in top-k drops below threshold."""
    pool_scores: Dict[int, float] = {}
    seen_docs: Set[int] = set()
    step_sets: List[List[int]] = []
    step_queries: List[str] = []
    used_ents: Set[str] = {norm_entity(e) for e in extract_entities(question, is_question=True)}
    q_cur = question
    stopped_early = False
    hops = t_max

    for t in range(1, t_max + 1):
        step_queries.append(q_cur)
        res = retriever.retrieve(q_cur, top_k=per_hop_k)
        new_docs = [d for d, _ in res if d not in seen_docs]
        novelty_ratio = len(new_docs) / max(len(res), 1)
        seen_docs.update(d for d, _ in res)
        ranked = _merge_ranked(pool_scores, res, step_weight=1.0 if t == 1 else 0.92)
        step_sets.append([d for d, _ in ranked[:top_k]])

        if t >= 2 and t < t_max and novelty_ratio <= gain_eps:
            hops = t
            stopped_early = True
            break

        if t < t_max and res:
            next_ent = None
            for doc_id, _ in res[:2]:
                for ent in stats.doc_entities[doc_id]:
                    ne = norm_entity(ent)
                    if ne not in used_ents:
                        next_ent = ent
                        used_ents.add(ne)
                        break
                if next_ent:
                    break
            q_cur = f"{next_ent} {next_ent} {question}" if next_ent else question

    final_ids = [d for d, _ in sorted(pool_scores.items(), key=lambda x: -x[1])[:top_k]]
    return RetrievalTrace(
        final_doc_ids=final_ids,
        hops_used=hops,
        stopped_early=stopped_early,
        step_doc_sets=step_sets,
        step_queries=step_queries,
    )


def run_besa_rag(
    question: str,
    retriever,
    docs: Sequence[Document],
    stats: CorpusEntityStats,
    t_max: int = 3,
    top_k: int = 5,
    per_hop_k: int = 5,
    tau_cov: float = 0.80,
    eps_gain: float = 0.25,
    alpha_cov: float = 0.50,
    use_bridge_salience: bool = True,
    use_struct_gate: bool = True,
    use_gain_gate: bool = True,
    use_graph_pruning: bool = True,
) -> RetrievalTrace:
    """BESA-RAG: Bridge-Grounded Evidence Sufficiency and Adaptive Stopping."""
    q_anchors_raw = extract_entities(question, is_question=True)
    q_anchors_norm = [norm_entity(e) for e in q_anchors_raw]
    q_anchor_set = set(q_anchors_norm)
    q_tokens = set(tokenize(question))
    comp_mode = is_comparison_query(question, q_anchors_raw)

    pool_scores: Dict[int, float] = {}
    hop_origin: Dict[int, int] = {}
    queried_ents: Set[str] = set()

    step_sets: List[List[int]] = []
    step_queries: List[str] = []
    step_coverage: List[float] = []
    step_gain: List[float] = []
    selected_bridges: List[str] = []

    covered_q_tokens_prev: Set[str] = set()
    q_cur = question
    stopped_early = False
    hops = t_max

    def _compute_graph_state() -> Tuple[float, Set[int], Set[int], List[Tuple[int, str, int]]]:
        retrieved_ids = list(pool_scores.keys())
        anchor_docs: Set[int] = set()
        covered_anchors: Set[str] = set()

        for d_id in retrieved_ids:
            tn = stats.doc_title_norm[d_id]
            for a in q_anchors_norm:
                if title_matches_entity(tn, a):
                    anchor_docs.add(d_id)
                    covered_anchors.add(a)

        if not anchor_docs and retrieved_ids:
            top_h1 = max(retrieved_ids, key=lambda d: pool_scores[d])
            anchor_docs.add(top_h1)

        cov_anchor = (
            len(covered_anchors) / max(len(q_anchors_norm), 1)
            if q_anchors_norm
            else (1.0 if anchor_docs else 0.0)
        )

        edges: List[Tuple[int, str, int]] = []
        bridge_docs: Set[int] = set()
        for src in anchor_docs:
            src_ents = stats.doc_entities_norm[src]
            for dst in retrieved_ids:
                if dst == src:
                    continue
                dst_tn = stats.doc_title_norm[dst]
                if dst_tn in src_ents:
                    edges.append((src, dst_tn, dst))
                    bridge_docs.add(dst)
                else:
                    for ent_n in src_ents:
                        if len(ent_n) >= 5 and title_matches_entity(dst_tn, ent_n):
                            edges.append((src, ent_n, dst))
                            bridge_docs.add(dst)
                            break

        if comp_mode:
            cov_struct = min(1.0, len(covered_anchors) / max(len(q_anchors_norm), 2))
        else:
            cov_bridge = min(1.0, 0.75 + 0.25 * min(len(bridge_docs) - 1, 1)) if len(bridge_docs) >= 1 else 0.0
            cov_struct = alpha_cov * cov_anchor + (1.0 - alpha_cov) * cov_bridge

        return cov_struct, anchor_docs, bridge_docs, edges

    def _prune_context(
        anchor_docs: Set[int],
        bridge_docs: Set[int],
        edges: List[Tuple[int, str, int]],
    ) -> List[int]:
        if not use_graph_pruning:
            return [d for d, _ in sorted(pool_scores.items(), key=lambda x: -x[1])[:top_k]]

        max_pool = max(pool_scores.values()) + 1e-12 if pool_scores else 1.0
        edge_deg = Counter()
        for src, _, dst in edges:
            edge_deg[src] += 1
            edge_deg[dst] += 1

        rescored: List[Tuple[int, float]] = []
        for d_id, base_s in pool_scores.items():
            norm_base = base_s / max_pool
            bonus = 0.0
            if d_id in anchor_docs:
                bonus += 0.35
            if d_id in bridge_docs:
                bonus += 0.40
            if edge_deg[d_id] > 0:
                bonus += 0.12 * min(edge_deg[d_id], 3)
            d_toks = set(tokenize(docs[d_id].text))
            q_ov = len(q_tokens & d_toks) / max(len(q_tokens), 1)
            bonus += 0.20 * q_ov
            rescored.append((d_id, norm_base + bonus))

        rescored.sort(key=lambda x: -x[1])
        return [d for d, _ in rescored[:top_k]]

    for t in range(1, t_max + 1):
        step_queries.append(q_cur)
        res = retriever.retrieve(q_cur, top_k=per_hop_k)
        step_w = 1.0 if t == 1 else 0.92
        _merge_ranked(pool_scores, res, step_weight=step_w)
        for d_id, _ in res:
            if d_id not in hop_origin:
                hop_origin[d_id] = t

        cov_t, anchor_docs, bridge_docs, edges = _compute_graph_state()

        cur_q_tokens = set(covered_q_tokens_prev)
        for d_id, _ in res:
            cur_q_tokens.update(q_tokens & set(tokenize(docs[d_id].text)))
        new_tok_gain = len(cur_q_tokens - covered_q_tokens_prev) / max(len(q_tokens), 1)
        new_bridge_gain = 0.5 if (len(bridge_docs) > 0 and t > 1 and any(hop_origin.get(b) == t for b in bridge_docs)) else 0.0
        delta_i = new_tok_gain + new_bridge_gain
        covered_q_tokens_prev = cur_q_tokens

        step_coverage.append(cov_t)
        step_gain.append(delta_i)
        cur_pruned = _prune_context(anchor_docs, bridge_docs, edges)
        step_sets.append(cur_pruned)

        # Dual-Criterion Evidence Sufficiency Gate
        if t < t_max:
            struct_ok = (cov_t >= tau_cov) if use_struct_gate else True
            gain_ok = (delta_i <= eps_gain) if use_gain_gate else True
            if use_struct_gate and use_gain_gate:
                if t == 1 and comp_mode and cov_t >= 0.99:
                    should_stop = True
                else:
                    should_stop = struct_ok and (t >= 2) and gain_ok
            elif use_struct_gate and not use_gain_gate:
                should_stop = cov_t >= tau_cov
            elif not use_struct_gate and use_gain_gate:
                should_stop = (t >= 2) and (delta_i <= eps_gain)
            else:
                should_stop = False

            if should_stop:
                hops = t
                stopped_early = True
                break

        if t < t_max:
            retrieved_titles_norm = {stats.doc_title_norm[d] for d in pool_scores}

            uncovered_anchor = None
            for raw_a, norm_a in zip(q_anchors_raw, q_anchors_norm):
                if norm_a not in queried_ents and not any(title_matches_entity(tn, norm_a) for tn in retrieved_titles_norm):
                    uncovered_anchor = (raw_a, norm_a)
                    break

            if uncovered_anchor is not None:
                raw_a, norm_a = uncovered_anchor
                queried_ents.add(norm_a)
                selected_bridges.append(raw_a)
                q_cur = f"{raw_a} {raw_a} " + " ".join(sorted(q_tokens - set(tokenize(raw_a))))
            else:
                cand_scores: Dict[str, Tuple[float, str]] = {}
                top_pool = sorted(pool_scores.items(), key=lambda x: -x[1])[:4]
                for d_id, d_sc in top_pool:
                    anchor_boost = 1.4 if d_id in anchor_docs else 0.7
                    for ent_raw in stats.doc_entities[d_id]:
                        ne = norm_entity(ent_raw)
                        if ne in q_anchor_set or ne in queried_ents:
                            continue
                        if any(title_matches_entity(tn, ne) for tn in retrieved_titles_norm):
                            continue
                        if use_bridge_salience:
                            idf_w = stats.get_idf(ne)
                            title_prior = 1.8 if ne in stats.title_norm_set else 0.6
                            len_prior = 1.25 if len(ne.split()) >= 2 else 0.85
                            sc = d_sc * anchor_boost * idf_w * title_prior * len_prior
                        else:
                            sc = d_sc
                        prev_sc = cand_scores[ne][0] if ne in cand_scores else 0.0
                        cand_scores[ne] = (prev_sc + sc, ent_raw)

                if cand_scores:
                    best_ne, (_, best_raw) = max(cand_scores.items(), key=lambda x: x[1][0])
                    queried_ents.add(best_ne)
                    selected_bridges.append(best_raw)
                    anchor_toks = set()
                    for a in q_anchors_raw:
                        anchor_toks.update(tokenize(a))
                    residual = [w for w in tokenize(question) if w not in anchor_toks]
                    q_cur = f"{best_raw} {best_raw} " + " ".join(residual[:6])
                else:
                    if use_struct_gate or use_gain_gate:
                        hops = t
                        stopped_early = True
                        break
                    q_cur = question

    _, anchor_docs, bridge_docs, edges = _compute_graph_state()
    final_ids = _prune_context(anchor_docs, bridge_docs, edges)
    return RetrievalTrace(
        final_doc_ids=final_ids,
        hops_used=hops,
        stopped_early=stopped_early,
        step_doc_sets=step_sets,
        step_queries=step_queries,
        step_coverage=step_coverage,
        step_gain=step_gain,
        selected_bridges=selected_bridges,
    )
