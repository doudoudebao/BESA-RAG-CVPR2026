"""Generate publication-quality, colorblind-safe CVPR figures from results/experiment_results.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# CVPR-friendly typography & crisp vector PDF styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_GRAY = "#666666"


def draw_fig1_architecture(out_dir: Path) -> None:
    """Figure 1: Problem Motivation & BESA-RAG Architecture Overview."""
    fig, ax = plt.subplots(figsize=(7.2, 2.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 38)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F5F7FA", ec="#2B3A4A", lw=1.1, fs=7.8, bold=False, tc="#111111"):
        p = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.4,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", color=tc, linespacing=1.18
        )

    def arrow(x1, y1, x2, y2, color="#333333", lw=1.1, ls="-", rad=0.0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color=color, lw=lw, ls=ls,
                            connectionstyle=f"arc3,rad={rad}")
        )

    # Panel A: Prior Failure Modes
    ax.add_patch(patches.FancyBboxPatch(
        (0.8, 1.2), 30.5, 35.5, boxstyle="round,pad=0.3,rounding_size=1.2",
        facecolor="#FFF8F5", edgecolor="#D55E00", linewidth=0.9, linestyle="--"
    ))
    ax.text(16.0, 34.9, "(a) Failure Modes of Heuristic Control", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#A04000")

    box(2.5, 22.0, 27.0, 9.8,
        "Score-Thresh Stopping\nHigh Hop-1 anchor score\n$\\Rightarrow$ Premature Stop (miss Hop-2)",
        fc="#FDECE6", ec=C_ORANGE, lw=0.9, fs=7.2)
    box(2.5, 9.5, 27.0, 9.8,
        "Fixed-Hop Iterative RAG\nUnconstrained expansion\n$\\Rightarrow$ Over-Retrieval & Drift",
        fc="#FFF3E0", ec=C_YELLOW, lw=0.9, fs=7.2)
    ax.text(16.0, 4.7, "Scalar scores cannot detect\nmissing bridge hops!",
            ha="center", va="center", fontsize=7.3, style="italic", color="#7A2E00")

    # Panel B: BESA-RAG Architecture
    ax.add_patch(patches.FancyBboxPatch(
        (33.2, 1.2), 66.0, 35.5, boxstyle="round,pad=0.3,rounding_size=1.2",
        facecolor="#F4F9FD", edgecolor=C_BLUE, linewidth=1.0
    ))
    ax.text(66.2, 34.9, "(b) BESA-RAG: Training-Free Bridge-Grounded Evidence Control",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="#004C78")

    # Nodes inside Panel B
    box(35.0, 23.0, 14.5, 8.8, "Query $q_0$\nAnchor Extraction\n$\\mathcal{Q}_0$, Type Cue",
        fc="#E6F2FA", ec=C_BLUE, fs=7.3, bold=False)
    box(53.0, 23.0, 17.5, 8.8, "Retriever (Hop $t$)\nBM25 / Dense / RRF\nPool $\\mathcal{D}_t$",
        fc="#FFFFFF", ec="#2B3A4A", fs=7.3)
    box(74.0, 23.0, 23.2, 8.8, "Online Evidence Graph $\\mathcal{G}_t$\nAnchors $\\mathcal{D}_t^{\\mathrm{anc}}$, Bridge Edges,\nCoverage $C(\\mathcal{G}_t)$ & Gain $\\Delta I_t$",
        fc="#E8F5E9", ec=C_GREEN, fs=7.2, bold=True)

    # Gate diamond-like box
    box(74.0, 10.2, 23.2, 8.5, "Dual-Criterion Gate\n$C(\\mathcal{G}_t) \\geq \\tau_{\\mathrm{cov}}$  AND  $\\Delta I_t \\leq \\epsilon_{\\mathrm{gain}}$\n(or 1-Hop Comp. Complete)",
        fc="#FFF8E1", ec=C_YELLOW, lw=1.1, fs=7.1, bold=True)

    # Continue branch -> Bridge-Salience
    box(35.0, 10.2, 35.5, 8.5, "Bridge-Salience Sub-Query Formulation\n$S_{\\mathrm{bridge}}(e) = s_{\\mathrm{anc}} \\cdot \\mathrm{IDF}(e) \\cdot \\mathrm{Novelty}(e) \\cdot \\mathrm{TitlePrior}(e)$\nNext query $q_{t+1} = \\langle e^*, \\text{residual predicates} \\rangle$",
        fc="#F3E5F5", ec=C_PURPLE, lw=1.0, fs=7.0)

    # Stop branch -> Pruning
    box(53.0, 2.2, 44.2, 5.4, "Bridge-Coherent Context Pruning $\\rightarrow$ Top-$K$ Context $\\rightarrow$ Reader",
        fc="#E0F2F1", ec=C_GREEN, lw=1.0, fs=7.4, bold=True)

    # Arrows
    arrow(49.5, 27.4, 53.0, 27.4)
    arrow(70.5, 27.4, 74.0, 27.4)
    arrow(85.6, 23.0, 85.6, 18.7)
    # Gate -> Continue (No)
    arrow(74.0, 14.4, 70.5, 14.4, color=C_PURPLE, lw=1.2)
    ax.text(72.3, 16.0, "No", ha="center", va="center", fontsize=6.8, color=C_PURPLE, fontweight="bold")
    # Bridge-Salience -> Retriever
    arrow(57.5, 18.7, 61.5, 23.0, color=C_PURPLE, lw=1.2)
    ax.text(55.5, 20.8, "$q_{t+1}$", ha="center", va="center", fontsize=7.2, color=C_PURPLE, fontweight="bold")
    # Gate -> Stop (Yes)
    arrow(85.6, 10.2, 85.6, 7.6, color=C_GREEN, lw=1.2)
    ax.text(88.2, 8.9, "Halt", ha="center", va="center", fontsize=6.8, color=C_GREEN, fontweight="bold")

    fig.tight_layout(pad=0.2)
    fig.savefig(out_dir / "fig1_architecture.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_fig2_pareto(res: dict, out_dir: Path) -> None:
    """Figure 2: Pareto Frontier (Full-SF@5 vs. Average Hops across T_max=1..5)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=False)
    styles = {
        "BESA-RAG": dict(color=C_BLUE, marker="o", ls="-", lw=2.0, ms=5.5, zorder=5),
        "Margin-Drop Stop": dict(color=C_GREEN, marker="s", ls="--", lw=1.5, ms=4.8, zorder=4),
        "Score-Thresh Stop": dict(color=C_ORANGE, marker="^", ls="-.", lw=1.5, ms=5.0, zorder=3),
        "Entity-Iter (Fixed)": dict(color=C_GRAY, marker="D", ls=":", lw=1.5, ms=4.5, zorder=2),
    }

    for ax, ds in zip(axes, ["HotpotQA", "2WikiMultiHopQA"]):
        pareto = res[ds]["pareto"]
        for m, st in styles.items():
            pts = pareto[m]
            xs = [pts[str(t)]["hops"] for t in [1, 2, 3, 4, 5]]
            ys = [pts[str(t)]["full_sf5"] * 100.0 for t in [1, 2, 3, 4, 5]]
            ax.plot(xs, ys, label=m, **st)
            if m == "BESA-RAG":
                for t_idx, (x, y) in enumerate(zip(xs, ys), start=1):
                    if t_idx in (2, 3, 5):
                        ax.annotate(f"$T={t_idx}$", (x, y), textcoords="offset points",
                                    xytext=(0, 6), ha="center", fontsize=7.0, color=C_BLUE)

        ax.set_title(f"{ds} (N={res[ds]['n_test']})", fontweight="bold")
        ax.set_xlabel("Average Retrieval Hops ($\\bar{T}$)")
        ax.set_ylabel("Full-SF@5 (%)")
        ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig2_pareto_frontier.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_fig3_stopping_and_categories(res: dict, out_dir: Path) -> None:
    """Figure 3: (a) Stopping Calibration (PSR vs ORR) and (b) Per-Category Breakdown."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left: PSR vs Full-SF@5 grouped bars across stopping methods on both datasets
    ax = axes[0]
    stop_methods = ["Entity-Iter (Fixed)", "Score-Thresh Stop", "Margin-Drop Stop", "BESA-RAG"]
    short_labels = ["Entity-Iter\n(Fixed)", "Score-Thresh\nStop", "Margin-Drop\nStop", "BESA-RAG\n(Ours)"]
    x = np.arange(len(stop_methods))
    w = 0.34

    hp_psr = [res["HotpotQA"]["main_hybrid"][m]["psr"] * 100 for m in stop_methods]
    wk_psr = [res["2WikiMultiHopQA"]["main_hybrid"][m]["psr"] * 100 for m in stop_methods]

    b1 = ax.bar(x - w / 2, hp_psr, w, label="HotpotQA", color=C_BLUE, edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + w / 2, wk_psr, w, label="2WikiMultiHopQA", color=C_ORANGE, hatch="//", edgecolor="black", linewidth=0.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h > 0.5:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5)

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7.5)
    ax.set_ylabel("Premature Stop Rate (PSR, % $\\downarrow$)")
    ax.set_title("(a) Premature Stopping Comparison", fontweight="bold")
    ax.set_ylim(0, max(max(hp_psr), max(wk_psr)) * 1.18 + 5)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Per-Category Full-SF@5 across both benchmarks
    ax2 = axes[1]
    cats = [
        ("HotpotQA", "bridge", "HP:\nBridge"),
        ("HotpotQA", "comparison", "HP:\nComp."),
        ("2WikiMultiHopQA", "compositional", "2W:\nCompos."),
        ("2WikiMultiHopQA", "comparison", "2W:\nComp."),
        ("2WikiMultiHopQA", "inference", "2W:\nInfer."),
        ("2WikiMultiHopQA", "bridge_comparison", "2W:\nBr-Comp"),
    ]
    xc = np.arange(len(cats))
    wc = 0.25
    v_sh = [res[d]["category_breakdown"][c]["Single-Hop Hybrid"]["full_sf5"] * 100 for d, c, _ in cats]
    v_fx = [res[d]["category_breakdown"][c]["Entity-Iter (Fixed)"]["full_sf5"] * 100 for d, c, _ in cats]
    v_be = [res[d]["category_breakdown"][c]["BESA-RAG"]["full_sf5"] * 100 for d, c, _ in cats]

    ax2.bar(xc - wc, v_sh, wc, label="Single-Hop Hybrid", color=C_GRAY, edgecolor="black", linewidth=0.5)
    ax2.bar(xc, v_fx, wc, label="Entity-Iter (Fixed)", color=C_YELLOW, hatch="..", edgecolor="black", linewidth=0.5)
    ax2.bar(xc + wc, v_be, wc, label="BESA-RAG (Ours)", color=C_BLUE, edgecolor="black", linewidth=0.5)

    ax2.set_xticks(xc)
    ax2.set_xticklabels([lbl for _, _, lbl in cats], fontsize=7.2)
    ax2.set_ylabel("Full-SF@5 (% $\\uparrow$)")
    ax2.set_title("(b) Per-Category Multi-Hop Recall", fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.2)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.6)
    fig.savefig(out_dir / "fig3_stopping_and_categories.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_fig4_ablation_sensitivity(res: dict, out_dir: Path) -> None:
    """Figure 4: (a) Component Ablation Bars and (b) Dev Sensitivity Heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Component Ablation
    ax = axes[0]
    abl_keys = [
        ("BESA-RAG", "Full\nBESA-RAG"),
        ("BESA w/o BridgeSalience", "w/o Bridge\nSalience"),
        ("BESA w/o StructGate", "w/o Struct.\nGate"),
        ("BESA w/o GainGate", "w/o Gain\nGate"),
        ("BESA w/o GraphPruning", "w/o Graph\nPruning"),
    ]
    x = np.arange(len(abl_keys))
    w = 0.35
    hp_v = [res["HotpotQA"]["ablation"][k]["full_sf5"] * 100 for k, _ in abl_keys]
    wk_v = [res["2WikiMultiHopQA"]["ablation"][k]["full_sf5"] * 100 for k, _ in abl_keys]

    b1 = ax.bar(x - w / 2, hp_v, w, label="HotpotQA", color=C_BLUE, edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + w / 2, wk_v, w, label="2WikiMultiHopQA", color=C_GREEN, hatch="//", edgecolor="black", linewidth=0.5)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=6.3)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in abl_keys], fontsize=7.0)
    ax.set_ylabel("Full-SF@5 (% $\\uparrow$)")
    ax.set_title("(a) Component Ablation Study", fontweight="bold")
    ax.set_ylim(0, max(max(hp_v), max(wk_v)) * 1.26 + 3)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="upper right", fontsize=7.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Dev Sensitivity Heatmap (HotpotQA dev: Full-SF@5 & avg hops)
    ax2 = axes[1]
    taus = [0.40, 0.60, 0.80, 1.00]
    epss = [0.05, 0.15, 0.25, 0.40]
    grid = res["HotpotQA"]["sensitivity_dev"]
    mat_sf = np.zeros((len(taus), len(epss)))
    mat_h = np.zeros((len(taus), len(epss)))
    for i, tau in enumerate(taus):
        for j, eps in enumerate(epss):
            cell = grid[f"tau={tau:.2f}_eps={eps:.2f}"]
            mat_sf[i, j] = cell["full_sf5"] * 100.0
            mat_h[i, j] = cell["hops"]

    im = ax2.imshow(mat_sf, cmap="YlGnBu", aspect="auto")
    ax2.set_xticks(range(len(epss)))
    ax2.set_xticklabels([f"{e:.2f}" for e in epss])
    ax2.set_yticks(range(len(taus)))
    ax2.set_yticklabels([f"{t:.2f}" for t in taus])
    ax2.set_xlabel("Marginal Gain Threshold $\\epsilon_{\\mathrm{gain}}$")
    ax2.set_ylabel("Coverage Threshold $\\tau_{\\mathrm{cov}}$")
    ax2.set_title("(b) Dev Sensitivity (Full-SF@5 / $\\bar{T}$)", fontweight="bold")

    mid = (mat_sf.min() + mat_sf.max()) / 2.0
    for i in range(len(taus)):
        for j in range(len(epss)):
            tc = "white" if mat_sf[i, j] > mid else "#111111"
            ax2.text(j, i, f"{mat_sf[i, j]:.1f}%\n({mat_h[i, j]:.2f}h)",
                     ha="center", va="center", fontsize=6.6, color=tc, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7)

    fig.tight_layout(pad=0.6)
    fig.savefig(out_dir / "fig4_ablation_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent.parent
    res_path = root / "results" / "experiment_results.json"
    out_dir = root / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    with res_path.open("r", encoding="utf-8") as f:
        res = json.load(f)

    draw_fig1_architecture(out_dir)
    draw_fig2_pareto(res, out_dir)
    draw_fig3_stopping_and_categories(res, out_dir)
    draw_fig4_ablation_sensitivity(res, out_dir)
    print(f"Generated 4 publication-quality PDF figures in {out_dir}")


if __name__ == "__main__":
    main()
