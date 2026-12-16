# ARIS Workflow 2: Auto Review Loop (`AUTO_REVIEW.md`)

## Round 1 Audit (Score: 6.5 / 10 -> Fixes Applied)
1. **[CRITICAL] Backbone Disclosure**: `FastDenseLSA` (192-dim SVD) degrades rare proper-noun matching compared to Okapi BM25 (`9.5%` vs `49.3%` on HotpotQA), causing Hybrid-RRF (`32.8%`) to trail BM25-only (`49.3%`).
   - *Fix*: Report BOTH `BM25-only` (strongest backbone: BESA-RAG reaches **69.6% Full-SF@5** on HotpotQA and **61.5%** on 2WikiMultiHopQA) AND `Hybrid-RRF` (showing consistent +18.0% / +24.9% gains even under noisy dense fusion) in Main Tables, and explicitly analyze this phenomenon.
2. **[MAJOR] Honest Limitation on 4-Hop Parallel Chains (`bridge_comparison`)**: On 2WikiMultiHopQA `bridge_comparison` ($n=217$, 4 gold documents across two parallel 2-hop chains), all sequential $T_{\max}=3$ methods score $\le 2.3\%$.
   - *Fix*: Present full per-category breakdown (including `bridge_comparison`) and explicitly frame parallel multi-branch decomposition as a key limitation and future direction.
3. **[MAJOR] Reader Scope Honesty**: Our deterministic extractive reader yields modest absolute EM/F1 (~11–12%) even when `Ans-in-Ctx` reaches 79.8%/78.6%, because it uses no generative LLM.
   - *Fix*: Clearly frame `Ans-in-Ctx` and `Full-SF@5`/`SF-F1@5` as primary retrieval-and-stopping metrics, report extractive QA-F1 transparently as a zero-LLM sanity signal, and state generative LLM reader evaluation in Limitations.
4. **[MINOR] Statistical Rigor**: Include 95% paired bootstrap CIs (10,000 resamples) for all main comparisons and separate dev ($N=200$) vs. test ($N=1,000$) splits for hyperparameter sensitivity.

## Round 2 Audit (Score: 8.2 / 10 — GO for Workflow 3 Paper Writing)
- All 4 ablation components contribute positively on both benchmarks.
- All 95% paired bootstrap CIs exclude zero by wide margins (+14.2 to +27.7 pts).
- Limitations, failure modes, and retriever trade-offs are transparently documented.
