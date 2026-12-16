# EXPERIMENT_PLAN.md (ARIS Workflow 1 — Claim-Driven Experiment Plan)

## Benchmarks (100% Real Public Multi-Hop Datasets)
1. **HotpotQA** (`hotpot_dev_distractor_v1.json`, Yang et al., EMNLP 2018):
   - Sample $N = 1000$ stratified multi-hop questions (preserving `bridge` and `comparison` proportions) + construct a **shared open-pool corpus** of all unique Wikipedia paragraphs from the benchmark (~10,000+ passages), forcing true open-pool multi-hop retrieval rather than trivial 10-doc selection.
2. **2WikiMultiHopQA** (`dev.json`, Ho et al., COLING 2020):
   - Sample $N = 1000$ stratified multi-hop questions across all 4 reasoning types (`compositional`, `comparison`, `inference`, `bridge_comparison`) + shared open-pool corpus of all unique Wikipedia paragraphs (~10,000+ passages).
   - Also hold out a separate development split ($N = 200$) for hyperparameter selection so all reported test numbers are strictly out-of-sample.

## Retrievers (Cross-Retriever Generalization)
- **Sparse**: Okapi BM25 ($k_1 = 1.5, b = 0.75$) over title + text.
- **Hybrid (BM25 + Semantic Dense / Subword-SVD or Neural Bi-Encoder)**: Reciprocal Rank Fusion (RRF) combining BM25 and dense cosine similarity.

## Baselines (7 Baselines + Ours = 8 Methods)
1. `Single-Hop BM25` ($T=1$)
2. `Single-Hop Hybrid-RRF` ($T=1$)
3. `PRF-Iter` (Fixed $T=3$ Pseudo-Relevance Feedback iterative expansion)
4. `Entity-Iter (Fixed)` (Fixed $T=3$ IRCoT-style naive entity expansion without adaptive stopping)
5. `Score-Thresh Stop` (Adaptive stopping when top-1 normalized score $\ge \tau$)
6. `Margin-Drop Stop` (Adaptive stopping when top-1-to-top-2 score margin or marginal score gain drops below $\epsilon$)
7. `Graph-Only Stop` (Stops purely on entity-overlap count without bridge-salience or pruning)
8. **`BESA-RAG` (Ours)** (Bridge-Salience Sub-Query + Dual-Criterion Evidence Sufficiency Gate + Bridge-Coherent Context Pruning)

## Metrics
- **Retrieval Quality**: `Full-SF@5` (% queries where ALL gold supporting documents are in top-5 context), `SF-Recall@5`, `SF-F1@5`, `MRR-All` (reciprocal rank of the last gold supporting doc).
- **Stopping Efficiency & Calibration**:
  - Average Retrieval Hops $\bar{T}$
  - **Premature Stop Rate (PSR)**: % of queries stopped early ($t < T_{\max}$) while still missing at least one gold supporting document.
  - **Over-Retrieval Rate (ORR)**: % of queries that continued retrieving after all gold supporting documents were already collected.
  - **Stopping Efficiency Index (SEI)**: harmonic trade-off between `Full-SF@5` and hop savings $1 - (\bar{T}-1)/(T_{\max}-1)$.
- **Downstream Extractive/Evidence QA**: Token-level Answer Presence / Span-Extractive F1 & EM on the selected top-5 context.
- **Statistical Rigor**: 95% stratified paired bootstrap confidence intervals (10,000 resamples) for `BESA-RAG` vs. strongest baselines.

## Ablations & Sensitivity Studies
1. Component ablation: `w/o Bridge-Salience`, `w/o Structural Coverage Gate`, `w/o Marginal Gain Gate`, `w/o Bridge-Coherent Pruning`.
2. Budget sweep: $T_{\max} \in \{1, 2, 3, 4, 5\}$ (Pareto Frontier plot).
3. Hyperparameter sensitivity heatmap: $\tau_{\text{cov}} \times \epsilon_{\text{gain}}$.
4. Per-category breakdown: `Bridge` vs. `Comparison` (HotpotQA) and 4 reasoning types (2WikiMultiHopQA).
5. Qualitative trajectory case studies (exact retrieved documents, bridge entities, gate values, and stopping step).
