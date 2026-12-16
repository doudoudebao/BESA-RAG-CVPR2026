# NARRATIVE_REPORT.md (ARIS Workflow 3 Input)

## Title
**BESA-RAG: Bridge-Grounded Evidence Sufficiency and Adaptive Stopping for Training-Free Multi-Hop Agentic RAG**

## Core Research Question
In multi-hop Agentic RAG over large open-pool corpora, how can a **training-free, zero-LLM-judge** controller simultaneously:
1. Formulate drift-resistant bridge sub-queries without offline KG construction,
2. Halt adaptively without suffering from scalar-score *premature stopping* or fixed-hop *over-retrieval*, and
3. Prune accumulated passages to maximize multi-hop evidence coherence?

## Verified Quantitative Results (1,000 Test Queries per Benchmark, Open-Pool Wikipedia Corpora)
- **HotpotQA** ($N_{\text{dev}}=200, N_{\text{test}}=1,000$, 11,729 unique passages):
  - **BM25 backbone**: Single-Hop `49.30%` -> Entity-Iter (T=3) `54.60%` -> Score-Thresh `49.20%` (PSR `49.50%`) -> Margin-Drop `55.40%` (PSR `34.10%`) -> **BESA-RAG `69.60%`** Full-SF@5 (+20.30 pts over Single-Hop, +15.00 pts over Fixed Entity-Iter), `32.30%` Full-SF@2, `47.60%` SF-F1@5, `79.80%` Ans-in-Ctx, `2.64` avg hops, `4.50%` PSR.
  - **Hybrid-RRF backbone**: Single-Hop `32.80%` -> Entity-Iter (T=3) `33.80%` -> **BESA-RAG `50.80%`** (+18.00% [95% CI: +15.40, +20.70] vs Single-Hop; +17.00% [+14.20, +19.80] vs Fixed Entity-Iter), `2.73` hops, `5.00%` PSR.
- **2WikiMultiHopQA** ($N_{\text{dev}}=200, N_{\text{test}}=1,000$, 7,382 unique passages):
  - **BM25 backbone**: Single-Hop `34.30%` -> Entity-Iter (T=3) `42.60%` -> Score-Thresh `34.40%` (PSR `64.30%`) -> Margin-Drop `42.50%` (PSR `33.30%`) -> **BESA-RAG `61.50%`** Full-SF@5 (+27.20 pts over Single-Hop, +18.90 pts over Fixed Entity-Iter), `34.80%` Full-SF@2, `50.51%` SF-F1@5, `78.60%` Ans-in-Ctx (+24.60 pts), `2.21` avg hops (26.3% fewer hops than Fixed T=3), `20.10%` PSR.
  - **Hybrid-RRF backbone**: Single-Hop `18.90%` -> Entity-Iter (T=3) `20.50%` -> **BESA-RAG `43.80%`** (+24.90% [95% CI: +22.30, +27.70] vs Single-Hop; +23.30% [+20.60, +26.10] vs Fixed Entity-Iter), `2.52` hops, `17.00%` PSR.
- **Component Ablations (Hybrid-RRF, both datasets)**:
  - Removing Graph Pruning: `-11.6` (HotpotQA) / `-14.5` (2Wiki) pts Full-SF@5.
  - Removing Bridge-Salience: `-4.9` / `-12.3` pts.
  - Removing Structural Gate: `-4.4` / `-3.8` pts, and PSR jumps `5.0% -> 42.6%` / `17.0% -> 43.1%`.
  - Removing Marginal Gain Gate: `-2.0` / `-4.6` pts, and PSR jumps `5.0% -> 13.5%` / `17.0% -> 26.7%`.

## Figures (`paper/figures/`)
- `fig1_architecture.pdf`: System architecture & POMDP loop of BESA-RAG.
- `fig2_pareto.pdf`: Budget Pareto Frontier (Full-SF@5 vs. Average Hops across $T_{\max} \in \{1..5\}$).
- `fig3_stopping_category.pdf`: Stopping calibration (PSR vs. ORR) and per-category breakdown.
- `fig4_ablation_sensitivity.pdf`: Component ablation bar chart + dev-split $(\tau_{\text{cov}}, \epsilon_{\text{gain}})$ sensitivity heatmap.
