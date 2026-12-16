"""Full reproducible experiment suite for BESA-RAG on HotpotQA and 2WikiMultiHopQA."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from besa_rag import (
    CorpusEntityStats,
    RetrievalTrace,
    run_besa_rag,
    run_entity_iter_fixed,
    run_margin_drop_stop,
    run_prf_iter,
    run_score_thresh_stop,
    run_single_hop,
)
from corpus import (
    Document,
    FastBM25,
    FastDenseLSA,
    HybridRRFRetriever,
    QAItem,
    load_benchmark,
)
from qa_eval import aggregate_metrics, evaluate_item, paired_bootstrap_ci


def run_method_over_items(
    method_name: str,
    items: Sequence[QAItem],
    bm25: FastBM25,
    dense: FastDenseLSA,
    hybrid: HybridRRFRetriever,
    docs: Sequence[Document],
    stats: CorpusEntityStats,
    title_to_id: Dict[str, int],
    t_max: int = 3,
    retriever_mode: str = "hybrid",
    tau_cov: float = 0.80,
    eps_gain: float = 0.25,
) -> Tuple[Dict[str, float], List[Dict[str, float]], List[RetrievalTrace]]:
    ret = {"bm25": bm25, "dense": dense, "hybrid": hybrid}[retriever_mode]
    per_item: List[Dict[str, float]] = []
    traces: List[RetrievalTrace] = []

    for item in items:
        if method_name == "Single-Hop BM25":
            tr = run_single_hop(item.question, bm25, top_k=5)
        elif method_name == "Single-Hop Dense":
            tr = run_single_hop(item.question, dense, top_k=5)
        elif method_name == "Single-Hop Hybrid":
            tr = run_single_hop(item.question, hybrid, top_k=5)
        elif method_name == "PRF-Iter":
            tr = run_prf_iter(item.question, ret, docs, t_max=t_max, top_k=5)
        elif method_name == "Entity-Iter (Fixed)":
            tr = run_entity_iter_fixed(item.question, ret, docs, stats, t_max=t_max, top_k=5)
        elif method_name == "Score-Thresh Stop":
            tr = run_score_thresh_stop(item.question, ret, docs, stats, t_max=t_max, top_k=5, score_thresh=1.25)
        elif method_name == "Margin-Drop Stop":
            tr = run_margin_drop_stop(item.question, ret, docs, stats, t_max=t_max, top_k=5, gain_eps=0.40)
        elif method_name == "BESA-RAG":
            tr = run_besa_rag(
                item.question, ret, docs, stats, t_max=t_max, top_k=5,
                tau_cov=tau_cov, eps_gain=eps_gain,
            )
        elif method_name == "BESA w/o BridgeSalience":
            tr = run_besa_rag(
                item.question, ret, docs, stats, t_max=t_max, top_k=5,
                tau_cov=tau_cov, eps_gain=eps_gain, use_bridge_salience=False,
            )
        elif method_name == "BESA w/o StructGate":
            tr = run_besa_rag(
                item.question, ret, docs, stats, t_max=t_max, top_k=5,
                tau_cov=tau_cov, eps_gain=eps_gain, use_struct_gate=False,
            )
        elif method_name == "BESA w/o GainGate":
            tr = run_besa_rag(
                item.question, ret, docs, stats, t_max=t_max, top_k=5,
                tau_cov=tau_cov, eps_gain=eps_gain, use_gain_gate=False,
            )
        elif method_name == "BESA w/o GraphPruning":
            tr = run_besa_rag(
                item.question, ret, docs, stats, t_max=t_max, top_k=5,
                tau_cov=tau_cov, eps_gain=eps_gain, use_graph_pruning=False,
            )
        else:
            raise ValueError(f"Unknown method: {method_name}")

        traces.append(tr)
        per_item.append(evaluate_item(item, tr, docs, title_to_id, t_max=t_max))

    agg = aggregate_metrics(per_item, t_max=t_max)
    return agg, per_item, traces


def evaluate_dataset(
    name: str,
    path: Path,
    n_dev: int,
    n_test: int,
    seed: int = 42,
) -> Dict:
    t0 = time.time()
    print(f"\n=== Loading {name} from {path} ===")
    dev_items, test_items, docs, title_to_id = load_benchmark(
        path, name, n_dev=n_dev, n_test=n_test, seed=seed
    )
    print(
        f"Loaded {name}: {len(dev_items)} dev, {len(test_items)} test, "
        f"{len(docs)} unique Wikipedia paragraphs in shared open pool."
    )

    bm25 = FastBM25(docs)
    dense = FastDenseLSA(docs, dim=192)
    hybrid = HybridRRFRetriever(bm25, dense, rrf_k=60, w_bm25=0.80)
    stats = CorpusEntityStats(docs)
    print(f"Index built in {time.time() - t0:.1f}s.")

    main_methods = [
        "Single-Hop BM25",
        "Single-Hop Dense",
        "Single-Hop Hybrid",
        "PRF-Iter",
        "Entity-Iter (Fixed)",
        "Score-Thresh Stop",
        "Margin-Drop Stop",
        "BESA-RAG",
    ]
    main_results = {}
    main_per_item = {}
    main_traces = {}
    for m in main_methods:
        tm = time.time()
        agg, pi, trs = run_method_over_items(
            m, test_items, bm25, dense, hybrid, docs, stats, title_to_id,
            t_max=3, retriever_mode="hybrid",
        )
        main_results[m] = agg
        main_per_item[m] = pi
        main_traces[m] = trs
        print(
            f"[{name} | Hybrid] {m:22s} | Full-SF@5={agg['full_sf5']*100:5.2f}% "
            f"| Full-SF@2={agg['full_sf2']*100:5.2f}% | SF-F1={agg['sf_f15']*100:5.2f}% "
            f"| Hops={agg['hops']:.2f} | PSR={agg['psr']*100:5.2f}% | ORR={agg['orr']*100:5.2f}% "
            f"| AnsInCtx={agg['ans_in_ctx']*100:5.2f}% | QA-F1={agg['qa_f1']*100:5.2f}% ({time.time()-tm:.1f}s)"
        )

    # Cross-retriever generalization: BM25-only
    bm25_methods = ["Single-Hop BM25", "Entity-Iter (Fixed)", "Score-Thresh Stop", "Margin-Drop Stop", "BESA-RAG"]
    bm25_results = {}
    for m in bm25_methods:
        agg, _, _ = run_method_over_items(
            m, test_items, bm25, dense, hybrid, docs, stats, title_to_id,
            t_max=3, retriever_mode="bm25",
        )
        bm25_results[m] = agg

    # Component Ablation (Hybrid-RRF, t_max=3)
    ablation_methods = [
        "BESA-RAG",
        "BESA w/o BridgeSalience",
        "BESA w/o StructGate",
        "BESA w/o GainGate",
        "BESA w/o GraphPruning",
    ]
    ablation_results = {"BESA-RAG": main_results["BESA-RAG"]}
    for m in ablation_methods[1:]:
        agg, _, _ = run_method_over_items(
            m, test_items, bm25, dense, hybrid, docs, stats, title_to_id,
            t_max=3, retriever_mode="hybrid",
        )
        ablation_results[m] = agg
        print(
            f"[{name} | Ablation] {m:24s} | Full-SF@5={agg['full_sf5']*100:5.2f}% "
            f"| Full-SF@2={agg['full_sf2']*100:5.2f}% | Hops={agg['hops']:.2f} "
            f"| PSR={agg['psr']*100:5.2f}% | ORR={agg['orr']*100:5.2f}%"
        )

    # Budget Pareto Sweep: T_max in {1, 2, 3, 4, 5}
    pareto_methods = ["Entity-Iter (Fixed)", "Score-Thresh Stop", "Margin-Drop Stop", "BESA-RAG"]
    pareto_results: Dict[str, Dict[str, Dict[str, float]]] = {m: {} for m in pareto_methods}
    for tmax in [1, 2, 3, 4, 5]:
        for m in pareto_methods:
            if tmax == 3 and m in main_results:
                pareto_results[m][str(tmax)] = main_results[m]
            else:
                agg, _, _ = run_method_over_items(
                    m, test_items, bm25, dense, hybrid, docs, stats, title_to_id,
                    t_max=tmax, retriever_mode="hybrid",
                )
                pareto_results[m][str(tmax)] = agg

    # Hyperparameter Sensitivity Grid on dev split (tau_cov x eps_gain)
    tau_grid = [0.40, 0.60, 0.80, 1.00]
    eps_grid = [0.05, 0.15, 0.25, 0.40]
    sensitivity_grid = {}
    for tau in tau_grid:
        for eps in eps_grid:
            agg, _, _ = run_method_over_items(
                "BESA-RAG", dev_items, bm25, dense, hybrid, docs, stats, title_to_id,
                t_max=3, retriever_mode="hybrid", tau_cov=tau, eps_gain=eps,
            )
            sensitivity_grid[f"tau={tau:.2f}_eps={eps:.2f}"] = {
                "tau_cov": tau,
                "eps_gain": eps,
                "full_sf5": agg["full_sf5"],
                "hops": agg["hops"],
                "sei": agg["sei"],
                "psr": agg["psr"],
                "orr": agg["orr"],
            }

    # Per-category breakdown
    by_cat_idx: Dict[str, List[int]] = defaultdict(list)
    for idx, it in enumerate(test_items):
        by_cat_idx[it.qtype].append(idx)

    category_breakdown = {}
    for cat, idxs in sorted(by_cat_idx.items()):
        category_breakdown[cat] = {"count": len(idxs)}
        for m in ["Single-Hop Hybrid", "Entity-Iter (Fixed)", "Score-Thresh Stop", "Margin-Drop Stop", "BESA-RAG"]:
            sub = [main_per_item[m][i] for i in idxs]
            category_breakdown[cat][m] = aggregate_metrics(sub, t_max=3)

    # Paired Bootstrap 95% CIs
    bootstrap_cis = {}
    for base in ["Single-Hop Hybrid", "Entity-Iter (Fixed)", "Score-Thresh Stop", "Margin-Drop Stop"]:
        bootstrap_cis[base] = {}
        for metric in ["full_sf5", "full_sf2", "hops", "psr", "orr", "ans_in_ctx", "qa_f1"]:
            va = [r[metric] for r in main_per_item["BESA-RAG"]]
            vb = [r[metric] for r in main_per_item[base]]
            diff, lo, hi = paired_bootstrap_ci(va, vb, n_boot=10000, seed=seed)
            bootstrap_cis[base][metric] = {"diff": diff, "ci_lo": lo, "ci_hi": hi}

    # Qualitative Case Studies
    case_studies = []
    for idx, it in enumerate(test_items):
        b_ok = main_per_item["BESA-RAG"][idx]["full_sf5"] == 1.0
        s_fail = main_per_item["Single-Hop Hybrid"][idx]["full_sf5"] == 0.0
        st_premature = main_per_item["Score-Thresh Stop"][idx]["psr"] == 1.0
        if b_ok and s_fail and st_premature and len(case_studies) < 3:
            tr_b = main_traces["BESA-RAG"][idx]
            tr_st = main_traces["Score-Thresh Stop"][idx]
            tr_fx = main_traces["Entity-Iter (Fixed)"][idx]
            case_studies.append({
                "qid": it.qid,
                "qtype": it.qtype,
                "question": it.question,
                "answer": it.answer,
                "gold_titles": it.gold_titles,
                "besa_hops": tr_b.hops_used,
                "besa_bridges": tr_b.selected_bridges,
                "besa_coverage": tr_b.step_coverage,
                "besa_gain": tr_b.step_gain,
                "besa_top5_titles": [docs[d].title for d in tr_b.final_doc_ids[:5]],
                "score_thresh_hops": tr_st.hops_used,
                "score_thresh_top5_titles": [docs[d].title for d in tr_st.final_doc_ids[:5]],
                "fixed_iter_hops": tr_fx.hops_used,
                "fixed_iter_top5_titles": [docs[d].title for d in tr_fx.final_doc_ids[:5]],
            })
        if len(case_studies) >= 3:
            break

    for idx, it in enumerate(test_items):
        if it.qtype == "comparison":
            tr_b = main_traces["BESA-RAG"][idx]
            if tr_b.hops_used == 1 and main_per_item["BESA-RAG"][idx]["full_sf5"] == 1.0:
                case_studies.append({
                    "qid": it.qid,
                    "qtype": it.qtype,
                    "question": it.question,
                    "answer": it.answer,
                    "gold_titles": it.gold_titles,
                    "besa_hops": tr_b.hops_used,
                    "besa_bridges": tr_b.selected_bridges,
                    "besa_coverage": tr_b.step_coverage,
                    "besa_gain": tr_b.step_gain,
                    "besa_top5_titles": [docs[d].title for d in tr_b.final_doc_ids[:5]],
                    "note": "early_1hop_comparison_stop",
                })
                break

    return {
        "dataset": name,
        "n_dev": len(dev_items),
        "n_test": len(test_items),
        "n_corpus_docs": len(docs),
        "main_hybrid": main_results,
        "bm25_only": bm25_results,
        "ablation": ablation_results,
        "pareto": pareto_results,
        "sensitivity_dev": sensitivity_grid,
        "category_breakdown": category_breakdown,
        "bootstrap_cis": bootstrap_cis,
        "case_studies": case_studies,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run fast sanity check (100 test items)")
    parser.add_argument("--n-dev", type=int, default=200)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    n_dev = 50 if args.quick else args.n_dev
    n_test = 100 if args.quick else args.n_test

    all_res = {}
    for name, fname in [
        ("HotpotQA", "hotpot_dev_distractor_v1.json"),
        ("2WikiMultiHopQA", "2wiki_dev.json"),
    ]:
        all_res[name] = evaluate_dataset(name, data_dir / fname, n_dev=n_dev, n_test=n_test, seed=args.seed)

    out_name = "sanity_results.json" if args.quick else "experiment_results.json"
    out_path = res_dir / out_name
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
