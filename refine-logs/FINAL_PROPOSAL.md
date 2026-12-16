# FINAL_PROPOSAL.md (ARIS Workflow 1 — Refined Proposal)

## Title
**BESA-RAG: Bridge-Grounded Evidence Sufficiency and Adaptive Stopping for Training-Free Agentic Retrieval**

## Core Problem Statement
In multi-hop Agentic RAG over large passage corpora, an agent executes iterative retrieval rounds $t = 1, \dots, T_{\max}$ to collect a supporting evidence set $\mathcal{D}_t$ for a query $q$. Existing training-free controllers face a fundamental **Premature-Stop vs. Over-Retrieval Dilemma**:
- **Score-based stopping** halts prematurely on *bridge* questions because Hop-1 exhibits a high top-1 retrieval score even when the second-hop bridge document is absent.
- **Fixed-budget iterative retrieval** wastes retrieval hops on already-resolved queries (such as comparison or 1-hop-recoverable queries) and suffers from **semantic drift** when distractor entities are expanded.

## Proposed Method: BESA-RAG
We formalize training-free Agentic RAG control as a budget-constrained POMDP with an explicit, inspectable **online entity-passage bipartite evidence graph** $\mathcal{G}_t = (\mathcal{D}_t \cup \mathcal{E}_t, \mathcal{A}_t)$:

1. **Query Facet & Entity Anchoring**:
   Extract salient anchor entities/noun-phrase facets $\mathcal{Q}_0$ from $q$ and classify structural intent (multi-anchor comparison vs. single-anchor bridge/compositional) purely from lexical/syntactic cues (zero training).
2. **Bridge-Salience Guided Sub-Query Formulation**:
   At step $t$, identify candidate bridge entities $e \in \mathcal{E}_t \setminus \mathcal{Q}_0$ mentioned in high-scoring retrieved passages $d \in \mathcal{D}_t$ whose corresponding Wikipedia title has *not yet* been retrieved. Score each candidate by:
   $$S_{\text{bridge}}(e \mid \mathcal{G}_t) = \underbrace{\max_{d \in \mathcal{D}_t(e)} \tilde{r}(q, d)}_{\text{anchor support}} \cdot \underbrace{\text{idf}_{\text{corpus}}(e)}_{\text{specificity}} \cdot \underbrace{(1 + \lambda_c \cdot \text{deg}_{\mathcal{D}_t}(e))}_{\text{cross-passage centrality}} \cdot \mathbb{I}[e \notin \mathcal{T}(\mathcal{D}_t)]$$
   Formulate sub-query $q_{t+1}$ combining the top unresolved bridge entity $e^*$ with residual uncovered query terms $q \setminus \text{covered}(\mathcal{D}_t)$.
3. **Dual-Criterion Evidence Sufficiency Gate**:
   - **Structural Coverage** $C(\mathcal{G}_t) \in [0, 1]$: measures whether all query anchors are covered by retrieved passage titles/text AND (for bridge queries) whether at least one high-salience bridge entity extracted from an anchor passage has been resolved to a retrieved target passage forming a connected 2-hop evidence path.
   - **Submodular Marginal Gain** $\Delta I_t = I(\mathcal{D}_t) - I(\mathcal{D}_{t-1})$, where $I(\mathcal{D}) = \sum_{u \in \mathcal{U}(q)} w_u \left(1 - \prod_{d \in \mathcal{D}} (1 - p(u \mid d))\right)$ measures diminishing-returns coverage over query + bridge facets.
   - **Stop Rule**: Terminate at step $t$ iff $C(\mathcal{G}_t) \ge \tau_{\text{cov}}$ AND ($t \ge t_{\min}(\text{intent})$ or $\Delta I_t \le \epsilon_{\text{gain}}$), or when $t = T_{\max}$.
4. **Bridge-Coherent Context Pruning**:
   Rank retrieved passages in $\mathcal{D}_T$ by a joint score combining query relevance, anchor coverage, and bridge-path membership in $\mathcal{G}_T$, retaining top-$K_{\text{ctx}}$ passages to maximize Full Supporting-Fact Recall (`Full-SF@K`) and Supporting-Fact F1 (`SF-F1`) while rejecting distractors.

## Claims-Evidence Contract
- **Claim 1**: Score-threshold stopping suffers severe Premature Stop Rate (PSR) on multi-hop bridge queries, whereas fixed-hop iterative expansion incurs high Over-Retrieval Rate (ORR) and drift.
- **Claim 2**: `BESA-RAG` achieves a strictly superior Pareto frontier of Full Supporting-Fact Recall (`Full-SF@5`), Supporting-Fact F1 (`SF-F1`), and Answerability/QA F1 vs. Average Retrieval Hops ($\bar{T}$) on both **HotpotQA** and **2WikiMultiHopQA** over large shared open-pool corpora.
- **Claim 3**: Every component (Bridge-Salience Sub-Query, Structural Coverage Gate, Marginal Gain Gate, and Bridge-Coherent Pruning) contributes measurably in controlled ablations, and gains generalize across both sparse (BM25) and hybrid (BM25 + Dense/TF-IDF) retrievers.
