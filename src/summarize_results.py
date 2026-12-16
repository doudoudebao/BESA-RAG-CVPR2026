"""Print concise summary tables from results/experiment_results.json for ARIS review & writing."""
import json
from pathlib import Path

p = Path(__file__).resolve().parent.parent / "results" / "experiment_results.json"
d = json.load(p.open("r", encoding="utf-8"))

for ds in ["HotpotQA", "2WikiMultiHopQA"]:
    x = d[ds]
    print(f"\n==================== {ds} (n_dev={x['n_dev']}, n_test={x['n_test']}, corpus={x['n_corpus_docs']}) ====================")
    print("--- BM25-ONLY ---")
    for m, r in x["bm25_only"].items():
        print(
            f"  {m:22s} | SF@5={r['full_sf5']*100:5.2f} | SF@2={r['full_sf2']*100:5.2f} | "
            f"SF-F1={r['sf_f15']*100:5.2f} | Hops={r['hops']:.2f} | PSR={r['psr']*100:5.2f} | "
            f"ORR={r['orr']*100:5.2f} | Ans={r['ans_in_ctx']*100:5.2f} | QAF1={r['qa_f1']*100:5.2f}"
        )
    print("--- BOOTSTRAP 95% CIs (Hybrid, BESA-RAG minus Baseline) ---")
    for b, ms in x["bootstrap_cis"].items():
        c5 = ms["full_sf5"]
        ca = ms["ans_in_ctx"]
        ch = ms["hops"]
        print(
            f"  vs {b:20s} | dSF@5={c5['diff']*100:+6.2f}% [{c5['ci_lo']*100:+.2f}, {c5['ci_hi']*100:+.2f}] "
            f"| dAns={ca['diff']*100:+6.2f}% [{ca['ci_lo']*100:+.2f}, {ca['ci_hi']*100:+.2f}] "
            f"| dHops={ch['diff']:+.2f}"
        )
    print("--- CATEGORY BREAKDOWN (Hybrid) ---")
    for cat, vals in x["category_breakdown"].items():
        sh = vals["Single-Hop Hybrid"]["full_sf5"] * 100
        fx = vals["Entity-Iter (Fixed)"]["full_sf5"] * 100
        be = vals["BESA-RAG"]["full_sf5"] * 100
        bh = vals["BESA-RAG"]["hops"]
        print(f"  {cat:18s} (n={vals['count']:3d}) | SH={sh:5.1f}% | FX={fx:5.1f}% | BESA={be:5.1f}% (hops={bh:.2f})")
    print("--- CASE STUDIES ---")
    for cs in x["case_studies"]:
        print(f"  [{cs['qtype']}] Q: {cs['question']}")
        print(f"     Ans: {cs['answer']} | Gold: {cs['gold_titles']}")
        print(f"     BESA hops={cs['besa_hops']}, bridges={cs['besa_bridges']}, cov={[round(v,2) for v in cs['besa_coverage']]}, gain={[round(v,2) for v in cs['besa_gain']]}")
        if "score_thresh_hops" in cs:
            print(f"     Score-Thresh hops={cs['score_thresh_hops']}, top3={cs['score_thresh_top5_titles'][:3]}")
