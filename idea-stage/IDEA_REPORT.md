# IDEA_REPORT.md (ARIS Workflow 1 — Idea Discovery)

## 1. Research Direction
**Training-Free Adaptive Stopping and Bridge-Grounded Evidence Control in Multi-Hop Agentic RAG**

## 2. Literature Landscape Summary
- **Static & Single-Hop RAG**: BM25 (Robertson & Zaragoza, 2009), DPR (Karpukhin et al., 2020), and Hybrid RRF fail on multi-hop queries where the second-hop bridge document has low direct lexical/semantic overlap with the original question.
- **Iterative & Agentic RAG**: IRCoT (Trivedi et al., 2023), FLARE (Jiang et al., 2023), DRAGIN (Su et al., 2024), Self-RAG (Asai et al., 2024), Adaptive-RAG (Jeong et al., 2024), CRAG (Yan et al., 2024), Search-R1 (Jin et al., 2025), and Agentic RAG surveys (Singh et al., 2025).
- **Graph-Structured & Stopping-Aware RAG**: HippoRAG (Gutierrez et al., 2024) builds an offline KG via LLM extraction; Stop-RAG (2025) trains a value-based $Q(\lambda)$ stopping controller; S2G-RAG (2026) relies on per-hop LLM sufficiency judging.
- **Core Gap**: Existing adaptive stopping methods either (i) rely on uncalibrated retrieval scores that trigger *premature stopping* on multi-hop bridge queries when Hop-1 has a high score, (ii) require expensive task-specific RL/SFT training or offline LLM KG construction, or (iii) expand noisy distractor entities causing *semantic drift* and *context pollution*.

## 3. Ranked Candidate Ideas
1. **[Selected — Score 9.0/10] BESA-RAG: Bridge-Grounded Evidence Sufficiency & Adaptive Stopping**
   - Build a lightweight, **online query-local entity-passage bipartite evidence graph** during iterative retrieval.
   - Select next-hop sub-queries via **Bridge-Salience Scoring** (anchor-passage support × unresolved-title novelty × entity specificity).
   - Gate termination with a **Dual-Criterion Evidence Sufficiency Gate** (Structural Graph Coverage $C(\mathcal{G}_t) \ge \tau_{\text{cov}}$ AND Submodular Marginal Gain $\Delta I_t \le \epsilon_{\text{gain}}$).
   - Prune final context via **Bridge-Coherent Selection** to suppress distractors.
   - *Feasibility*: 100% training-free, zero offline KG, runs on standard public multi-hop benchmarks (HotpotQA, 2WikiMultiHopQA) over shared large-scale corpora with fast, deterministic, reproducible evaluation.
2. **[Runner-up — Score 7.5/10] Calibrated Conformal Stopping for Iterative RAG**
   - Uses split conformal prediction on retrieval score sequences. *Weakness*: still blind to structural missing hops when Hop-1 score is high; requires a held-out calibration split per domain.
3. **[Rejected — Score 6.0/10] RL-Trained Stop-RAG with Local 7B LLM**
   - *Weakness*: closely overlaps with Stop-RAG (2025) and Search-R1 (2025); prohibitive compute on a 6GB VRAM GPU.

## 4. Novelty & Feasibility Verification
- Distinct from HippoRAG (no offline KG, no corpus-wide LLM extraction).
- Distinct from Stop-RAG / Search-R1 / Self-RAG (completely training-free, inspectable, zero per-hop LLM judge calls).
- Directly testable on real public multi-hop benchmarks (**HotpotQA** and **2WikiMultiHopQA**) across both **BM25**, **TF-IDF/Dense**, and **Hybrid RRF** retrievers.
