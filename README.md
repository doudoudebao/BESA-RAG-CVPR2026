# BESA-RAG: Bridge-Grounded Evidence Sufficiency and Adaptive Stopping for Training-Free Multi-Hop Agentic RAG

Official reproducible code, ARIS research workflow artifacts, and CVPR 2026 LaTeX paper built with **ARIS (Auto-Research-In-Sleep)**.

## Overview
**BESA-RAG** is a training-free, zero-LLM-judge controller for multi-hop Agentic RAG. At each retrieval hop, it maintains an online query-local entity-passage bipartite evidence graph and unifies three inspectable mechanisms:
1. **Bridge-Salience Sub-Query Formulation** — prioritizes uncovered corpus-grounded bridge entities anchored to high-scoring passages.
2. **Dual-Criterion Evidence Sufficiency Gate** — halts only when structural graph coverage $C(\mathcal{G}_t)$ and submodular marginal information gain $\Delta I_t$ indicate completion.
3. **Bridge-Coherent Context Pruning** — ranks accumulated passages by joint anchor-bridge chain coherence.

## Key Results (Open-Pool Retrieval, $N = 1{,}000$ Test Queries per Benchmark)

| Backbone | Method | HotpotQA Full-SF@5 | HotpotQA Hops | HotpotQA PSR | 2Wiki Full-SF@5 | 2Wiki Hops | 2Wiki PSR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 | Single-Hop BM25 | 49.30% | 1.00 | -- | 34.30% | 1.00 | -- |
| BM25 | Entity-Iter (Fixed, $T=3$) | 54.60% | 3.00 | 0.00% | 42.60% | 3.00 | 0.00% |
| BM25 | Score-Thresh Stop | 49.20% | 1.12 | 49.50% | 34.40% | 1.10 | 64.30% |
| BM25 | Margin-Drop Stop | 55.40% | 2.24 | 34.10% | 42.50% | 2.41 | 33.30% |
| BM25 | **BESA-RAG (Ours)** | **69.60%** | **2.64** | **4.50%** | **61.50%** | **2.21** | **20.10%** |
| Hybrid-RRF | Single-Hop Hybrid | 32.80% | 1.00 | -- | 18.90% | 1.00 | -- |
| Hybrid-RRF | Entity-Iter (Fixed, $T=3$) | 33.80% | 3.00 | 0.00% | 20.50% | 3.00 | 0.00% |
| Hybrid-RRF | **BESA-RAG (Ours)** | **50.80%** | **2.73** | **5.00%** | **43.80%** | **2.52** | **17.00%** |

## Repository Structure
```text
├── .agents/skills/        # Installed ARIS workflow skills (Antigravity integration)
├── idea-stage/            # ARIS Workflow 1: IDEA_REPORT.md
├── refine-logs/           # ARIS Workflow 1: FINAL_PROPOSAL.md, EXPERIMENT_PLAN.md
├── review-stage/          # ARIS Workflow 2: AUTO_REVIEW.md
├── src/
│   ├── corpus.py          # HotpotQA & 2WikiMultiHopQA loaders + BM25/Dense-LSA/Hybrid-RRF
│   ├── besa_rag.py        # BESA-RAG controller, 7 baselines, ablations, metrics, bootstrap CIs
│   ├── run_experiments.py # Full benchmark suite (main, cross-retriever, ablations, Pareto, sensitivity)
│   ├── summarize_results.py # Print formatted tables and CIs from results JSON
│   └── generate_figures.py  # Generate publication-quality PDF figures for CVPR paper
├── results/
│   └── experiment_results.json # Complete saved experimental results
├── paper/                 # Official CVPR 2026 LaTeX template + compiled main.pdf
├── NARRATIVE_REPORT.md    # ARIS Workflow 3 narrative report
└── requirements.txt
```

## Quick Start (Reproduce All Experiments & Figures)

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Download datasets** into `data/`:
   - HotpotQA (`dev_distractor_v1`): `data/hotpot_dev_distractor_v1.json`
   - 2WikiMultiHopQA (`dev`): `data/2wiki_dev.json`
3. **Run full benchmark suite** (~4 minutes on CPU):
   ```bash
   python src/run_experiments.py
   python src/summarize_results.py
   ```
4. **Regenerate all paper figures**:
   ```bash
   python src/generate_figures.py
   ```
5. **Compile CVPR 2026 PDF**:
   ```bash
   cd paper
   tectonic main.tex   # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
   ```
