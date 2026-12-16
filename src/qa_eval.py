"""Evaluation metrics: Supporting-Fact retrieval, Stopping Calibration, Extractive QA, and Bootstrap CIs."""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np

from corpus import Document, QAItem, normalize_answer, tokenize
from besa_rag import RetrievalTrace, extract_entities, norm_entity


def token_f1(pred: str, gold: str) -> Tuple[float, float]:
    p_norm = normalize_answer(pred)
    g_norm = normalize_answer(gold)
    em = 1.0 if p_norm == g_norm else 0.0
    p_toks = p_norm.split()
    g_toks = g_norm.split()
    if not p_toks or not g_toks:
        return em, float(p_toks == g_toks)
    common = Counter(p_toks) & Counter(g_toks)
    n_same = sum(common.values())
    if n_same == 0:
        return em, 0.0
    prec = n_same / len(p_toks)
    rec = n_same / len(g_toks)
    return em, 2.0 * prec * rec / (prec + rec)


def extractive_evidence_reader(
    question: str,
    retrieved_docs: Sequence[Document],
) -> str:
    """
    Deterministic, training-free evidence-grounded extractive QA reader.
    Evaluates downstream answerability strictly from the retrieved top-K context:
    - For yes/no comparison questions, compares shared attributes across top-2 docs.
    - For factoid questions, extracts the highest-scoring candidate entity/year/number span
      from the most query-aligned sentence(s) that does not merely echo a question anchor.
    """
    ql = question.lower().strip()
    if not retrieved_docs:
        return ""

    # 1. Yes/No comparison questions
    if ql.startswith(("are ", "were ", "is ", "was ", "do ", "does ", "did ")):
        if len(retrieved_docs) >= 2:
            t1 = set(tokenize(" ".join(retrieved_docs[0].sentences)))
            t2 = set(tokenize(" ".join(retrieved_docs[1].sentences)))
            # Check attribute overlap (nationality, profession, genre, etc.)
            shared = t1 & t2 - set(tokenize(question))
            return "yes" if len(shared) >= 2 else "no"
        return "no"

    q_toks = set(tokenize(question))
    q_ents = {norm_entity(e) for e in extract_entities(question, is_question=True)}

    # Rank sentences across retrieved docs by query-token overlap + bridge doc bonus
    best_sents: List[Tuple[float, str, str]] = []
    for rank, doc in enumerate(retrieved_docs):
        doc_w = 1.0 / (1.0 + 0.15 * rank)
        for sent in doc.sentences:
            s_toks = set(tokenize(sent))
            ov = len(q_toks & s_toks) / max(len(q_toks), 1)
            best_sents.append((ov * doc_w, sent, doc.title))
    best_sents.sort(key=lambda x: -x[0])

    # Year / date question
    if any(w in ql for w in ("what year", "when was", "when did", "born", "died", "released")):
        for _, sent, _ in best_sents[:5]:
            yrs = re.findall(r"\b(1[6-9]\d{2}|20[0-2]\d)\b", sent)
            if yrs:
                return yrs[0]

    # Candidate entity extraction from top sentences (preferring entities not already in question)
    cand_scores: Counter = Counter()
    for sc, sent, title in best_sents[:4]:
        for ent in extract_entities(sent, is_question=False):
            ne = norm_entity(ent)
            if ne and ne not in q_ents:
                cand_scores[ent] += sc + 0.1
        # Also consider the title of a non-anchor retrieved doc (classic bridge answer!)
        tn = norm_entity(title)
        if tn and tn not in q_ents:
            cand_scores[title] += sc * 0.85

    if cand_scores:
        return cand_scores.most_common(1)[0][0]
    return retrieved_docs[0].title


def evaluate_item(
    item: QAItem,
    trace: RetrievalTrace,
    docs: Sequence[Document],
    title_to_id: Dict[str, int],
    t_max: int = 3,
) -> Dict[str, float]:
    gold_ids = [title_to_id[t] for t in item.gold_titles if t in title_to_id]
    gold_set = set(gold_ids)
    n_gold = max(len(gold_set), 1)

    top5 = trace.final_doc_ids[:5]
    top2 = trace.final_doc_ids[:2]
    top5_set = set(top5)
    top2_set = set(top2)

    hits5 = len(gold_set & top5_set)
    hits2 = len(gold_set & top2_set)

    full_sf5 = 1.0 if hits5 == len(gold_set) else 0.0
    full_sf2 = 1.0 if hits2 == len(gold_set) else 0.0
    sf_rec5 = hits5 / n_gold
    sf_prec5 = hits5 / max(len(top5), 1)
    sf_f15 = (2 * sf_prec5 * sf_rec5 / (sf_prec5 + sf_rec5)) if (sf_prec5 + sf_rec5) > 0 else 0.0

    # MRR-All: reciprocal rank of the LAST gold supporting doc in top5 (0 if any missing)
    if full_sf5 > 0.5:
        ranks = [top5.index(g) + 1 for g in gold_set]
        mrr_all = 1.0 / max(ranks)
    else:
        mrr_all = 0.0

    # Stopping calibration metrics: find earliest step t* where all gold docs were present
    first_full_step = None
    for idx, step_docs in enumerate(trace.step_doc_sets, start=1):
        if gold_set.issubset(set(step_docs)):
            first_full_step = idx
            break

    hops = trace.hops_used
    # Premature Stop Rate (PSR): stopped before t_max while still missing gold SF
    psr = 1.0 if (trace.stopped_early and full_sf5 < 0.5) else 0.0
    # Over-Retrieval Rate (ORR): continued retrieving after all gold SF were already found
    orr = 1.0 if (first_full_step is not None and hops > first_full_step) else 0.0
    # Optimal Stop Rate (OSR): stopped at exact first_full_step (or ran full budget when not found)
    osr = 1.0 if (first_full_step is not None and hops == first_full_step) else 0.0

    # Downstream Answer Presence & Extractive QA
    ret_docs = [docs[d] for d in top5]
    ctx_norm = normalize_answer(" ".join(d.text for d in ret_docs))
    ans_norm = normalize_answer(item.answer)
    ans_in_ctx = 1.0 if (ans_norm and ans_norm in ctx_norm) else 0.0
    pred = extractive_evidence_reader(item.question, ret_docs)
    qa_em, qa_f1 = token_f1(pred, item.answer)

    return {
        "full_sf5": full_sf5,
        "full_sf2": full_sf2,
        "sf_rec5": sf_rec5,
        "sf_f15": sf_f15,
        "mrr_all": mrr_all,
        "hops": float(hops),
        "psr": psr,
        "orr": orr,
        "osr": osr,
        "ans_in_ctx": ans_in_ctx,
        "qa_em": qa_em,
        "qa_f1": qa_f1,
    }


def aggregate_metrics(per_item: Sequence[Dict[str, float]], t_max: int = 3) -> Dict[str, float]:
    keys = list(per_item[0].keys())
    agg = {k: float(np.mean([r[k] for r in per_item])) for k in keys}
    # Stopping Efficiency Index (SEI): harmonic mean of Full-SF@5 and hop savings
    hop_save = 1.0 - (agg["hops"] - 1.0) / max(t_max - 1.0, 1.0)
    f = agg["full_sf5"]
    agg["sei"] = (2.0 * f * hop_save / (f + hop_save)) if (f + hop_save) > 0 else 0.0
    return agg


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """95% paired bootstrap CI for mean(vals_a - vals_b)."""
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)
