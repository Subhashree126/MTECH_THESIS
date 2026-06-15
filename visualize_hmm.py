"""
visualize_hmm.py
-----------------
Visualizes the trained HMM transition matrices and emission means to provide
interpretable protocol state transition analysis — addressing the explainability
gap in the proposed IDS.

Generates four plots:
    1. Normal HMM transition matrix heatmap
    2. All attack HMM transition matrices (grid)
    3. State emission profiles — what each state "looks like" in feature space
    4. Transition structure comparison — Normal vs each attack side-by-side

Usage:
    python visualize_hmm.py

    Plots are saved to outputs/results/hmm_visualizations/
    Run train.py first to generate the model files.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    MODEL_DIR,
    RESULTS_DIR,
    ATTACK_LABELS,
    NORMAL_LABEL,
    TRAIN_CSV,
    TEST_CSV,
    RF_CSV_FEATURES,
)
from preprocessing.feature_engineer import load_and_prepare
from models.hmm_model import PerClassHMMEnsemble

VIZ_DIR = os.path.join(RESULTS_DIR, "hmm_visualizations")


# ── Colour palette ────────────────────────────────────────────────────────────

NORMAL_COLOR = "#2196F3"   # blue
ATTACK_COLOR = "#F44336"   # red
CMAP_TRANS   = "Blues"
CMAP_DIFF    = "RdBu_r"

ATTACK_COLORS = {
    "COLD_RESTART":        "#E53935",
    "WARM_RESTART":        "#FB8C00",
    "DISABLE_UNSOLICITED": "#8E24AA",
    "INIT_DATA":           "#00897B",
    "STOP_APP":            "#D81B60",
    "DNP3_ENUMERATE":      "#1E88E5",
    "DNP3_INFO":           "#43A047",
    "REPLAY":              "#6D4C41",
}


# ── Helper: draw one transition matrix heatmap ────────────────────────────────

def draw_transmat(
    ax:        plt.Axes,
    transmat:  np.ndarray,
    title:     str,
    cmap:      str = CMAP_TRANS,
    vmin:      float = 0.0,
    vmax:      float = 1.0,
    annotate:  bool = True,
    fontsize:  int = 9,
) -> None:
    """Draw a transition matrix heatmap on the given Axes."""
    n = transmat.shape[0]
    im = ax.imshow(transmat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"S{i}" for i in range(n)], fontsize=fontsize)
    ax.set_yticklabels([f"S{i}" for i in range(n)], fontsize=fontsize)
    ax.set_xlabel("To State", fontsize=fontsize)
    ax.set_ylabel("From State", fontsize=fontsize)
    ax.set_title(title, fontsize=fontsize + 1, fontweight="bold", pad=6)

    if annotate:
        for i in range(n):
            for j in range(n):
                val = transmat[i, j]
                color = "white" if val > 0.6 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=fontsize - 1, color=color, fontweight="bold")

    return im


# ── Plot 1: Normal HMM transition matrix ─────────────────────────────────────

def plot_normal_transmat(ensemble: PerClassHMMEnsemble, save_dir: str) -> None:
    """
    Plot the Normal HMM transition matrix with state interpretation annotations.
    The Normal HMM captures the expected DNP3 polling cycle:
      S0/S1 = steady READ/RESPONSE polling states
      S2/S3 = transient states (session setup, unsolicited reporting)
    """
    model    = ensemble.normal_hmm
    transmat = model.transmat_
    n        = model.n_components

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Normal DNP3 HMM — Transition Matrix\n"
        "Learned from NORMAL class flows (READ/RESPONSE polling cycles)",
        fontsize=13, fontweight="bold", y=1.02,
    )

    # Left: raw heatmap
    draw_transmat(axes[0], transmat, "Transition Probabilities", cmap=CMAP_TRANS)

    # Right: annotated graph-style view
    ax2 = axes[1]
    ax2.set_xlim(-0.5, n - 0.5)
    ax2.set_ylim(-0.5, n - 0.5)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_title("State Transition Graph (thickness = probability)",
                  fontsize=10, fontweight="bold")

    # Draw state circles
    state_positions = {
        0: (0.2, 0.7), 1: (0.8, 0.7),
        2: (0.2, 0.2), 3: (0.8, 0.2),
    }
    state_labels = {
        0: "S0\n(Read/Poll\nState A)",
        1: "S1\n(Read/Poll\nState B)",
        2: "S2\n(Session\nSetup)",
        3: "S3\n(Transient)",
    }

    for si, (px, py) in state_positions.items():
        circle = plt.Circle((px * 3.5, py * 3.5), 0.35,
                             color=NORMAL_COLOR, alpha=0.85, zorder=3)
        ax2.add_patch(circle)
        ax2.text(px * 3.5, py * 3.5, state_labels.get(si, f"S{si}"),
                 ha="center", va="center", fontsize=7.5,
                 color="white", fontweight="bold", zorder=4)

    # Draw transitions (self-loops and cross-state)
    for i in range(n):
        for j in range(n):
            prob = transmat[i, j]
            if prob < 0.01:
                continue
            xi, yi = [c * 3.5 for c in state_positions[i]]
            xj, yj = [c * 3.5 for c in state_positions[j]]
            lw = prob * 5
            if i == j:
                # Self-loop annotation
                ax2.annotate(
                    f"{prob:.2f}",
                    xy=(xi, yi + 0.4),
                    fontsize=7, ha="center", color="gray",
                    style="italic",
                )
            else:
                ax2.annotate(
                    "", xy=(xj, yj), xytext=(xi, yi),
                    arrowprops=dict(
                        arrowstyle="->",
                        color=NORMAL_COLOR,
                        lw=lw,
                        connectionstyle="arc3,rad=0.15",
                    ),
                )
                mx, my = (xi + xj) / 2, (yi + yj) / 2
                ax2.text(mx, my + 0.1, f"{prob:.2f}",
                         fontsize=7, ha="center", color="navy")

    # Startprob annotation
    start_str = "  ".join(
        f"S{i}:{p:.2f}" for i, p in enumerate(model.startprob_)
    )
    fig.text(0.5, -0.02,
             f"Initial state distribution: {start_str}",
             ha="center", fontsize=9, color="gray")

    plt.tight_layout()
    path = os.path.join(save_dir, "01_normal_hmm_transmat.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved => {path}")


# ── Plot 2: All attack HMMs grid ──────────────────────────────────────────────

def plot_all_attack_transmats(ensemble: PerClassHMMEnsemble, save_dir: str) -> None:
    """
    Plot transition matrices for all attack-class HMMs in a grid.
    Side-by-side with the Normal HMM for visual comparison.
    """
    labels  = [l for l in ATTACK_LABELS if l in ensemble.attack_hmms]
    n_plots = len(labels)
    ncols   = 4
    nrows   = (n_plots + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols * 3.5, nrows * 3.5))
    axes = axes.flatten()
    fig.suptitle(
        "Attack-Class HMM Transition Matrices\n"
        "Each HMM learned from one specific attack class",
        fontsize=13, fontweight="bold",
    )

    for idx, label in enumerate(labels):
        model    = ensemble.attack_hmms[label]
        transmat = model.transmat_
        color    = ATTACK_COLORS.get(label, "#333333")

        # Custom colormap tinted by attack color
        im = draw_transmat(
            axes[idx], transmat,
            label.replace("_", " "),
            cmap="Oranges", vmin=0, vmax=1,
            annotate=True, fontsize=8,
        )
        axes[idx].set_title(
            label.replace("_", "\n"),
            fontsize=9, fontweight="bold", color=color,
        )

    # Hide unused axes
    for idx in range(len(labels), len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    path = os.path.join(save_dir, "02_attack_hmm_transmats.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved => {path}")


# ── Plot 3: Normal vs Attack transition difference matrices ───────────────────

def plot_transition_differences(ensemble: PerClassHMMEnsemble, save_dir: str) -> None:
    """
    For each attack HMM, plot the difference matrix (attack_transmat - normal_transmat).
    Matrices are zero-padded to match the Normal HMM's dimensions when sizes differ.

    Red = transition more probable in attack than normal (anomalous)
    Blue = transition less probable in attack than normal (suppressed)
    """
    normal_transmat = ensemble.normal_hmm.transmat_
    normal_n        = ensemble.normal_hmm.n_components
    labels          = [l for l in ATTACK_LABELS if l in ensemble.attack_hmms]

    ncols = 4
    nrows = (len(labels) + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols * 4, nrows * 3.5))
    axes = axes.flatten()

    fig.suptitle(
        "Transition Probability Difference: Attack HMM − Normal HMM\n"
        "Red = transition more common in attack | Blue = less common in attack\n"
        "(Attack HMMs padded to Normal HMM size where needed)",
        fontsize=11, fontweight="bold",
    )

    for idx, label in enumerate(labels):
        ax      = axes[idx]
        atk_mat = ensemble.attack_hmms[label].transmat_
        atk_n   = atk_mat.shape[0]

        # Pad attack transmat to normal_n × normal_n if smaller
        max_n   = max(normal_n, atk_n)
        padded_atk    = np.zeros((max_n, max_n))
        padded_normal = np.zeros((max_n, max_n))
        padded_atk[:atk_n, :atk_n]         = atk_mat
        padded_normal[:normal_n, :normal_n] = normal_transmat

        diff = padded_atk - padded_normal

        im = ax.imshow(diff, cmap=CMAP_DIFF, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(max_n))
        ax.set_yticks(range(max_n))
        ax.set_xticklabels([f"S{i}" for i in range(max_n)], fontsize=8)
        ax.set_yticklabels([f"S{i}" for i in range(max_n)], fontsize=8)
        ax.set_xlabel("To State", fontsize=8)
        ax.set_ylabel("From State", fontsize=8)
        ax.set_title(label.replace("_", "\n"), fontsize=9, fontweight="bold",
                     color=ATTACK_COLORS.get(label, "black"))

        for i in range(max_n):
            for j in range(max_n):
                val   = diff[i, j]
                color = "white" if abs(val) > 0.5 else "black"
                ax.text(j, i, f"{val:+.2f}", ha="center", va="center",
                        fontsize=7, color=color, fontweight="bold")

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for idx in range(len(labels), len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    path = os.path.join(save_dir, "03_transition_differences.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved => {path}")


# ── Plot 4: State emission profiles (top features per state) ──────────────────

def plot_emission_profiles(
    ensemble:     PerClassHMMEnsemble,
    feature_cols: list[str],
    save_dir:     str,
    top_n_feats:  int = 8,
) -> None:
    """
    For the Normal HMM, plot the mean emission values per hidden state
    for the top N most discriminative features.

    This reveals what each hidden state "looks like" in terms of protocol
    behavior — e.g. State 0 might be high-rate polling, State 2 might be
    low-rate session setup.
    """
    model       = ensemble.normal_hmm
    means       = model.means_          # shape (n_states, n_features)
    n_states, n_features = means.shape

    # Select features that vary most across states (high std across state means)
    state_std   = means.std(axis=0)
    top_indices = np.argsort(state_std)[::-1][:top_n_feats]
    top_names   = [
        feature_cols[i] if i < len(feature_cols) else f"feat_{i}"
        for i in top_indices
    ]
    top_means   = means[:, top_indices]

    fig, ax = plt.subplots(figsize=(12, 5))
    x       = np.arange(top_n_feats)
    width   = 0.8 / n_states
    colors  = plt.cm.Blues(np.linspace(0.35, 0.9, n_states))

    for s in range(n_states):
        bars = ax.bar(
            x + s * width, top_means[s],
            width, label=f"State {s}",
            color=colors[s], edgecolor="white", alpha=0.9,
        )

    ax.set_xticks(x + width * (n_states - 1) / 2)
    ax.set_xticklabels(
        [n.replace("_", "\n") for n in top_names],
        fontsize=8, rotation=15, ha="right",
    )
    ax.set_ylabel("Normalized Mean Emission Value", fontsize=10)
    ax.set_title(
        f"Normal HMM — State Emission Profiles\n"
        f"Top {top_n_feats} features with highest variance across states\n"
        "(Positive = above training mean, Negative = below training mean)",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=9, loc="upper right")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "04_normal_state_emission_profiles.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved => {path}")


# ── Plot 5: LLR score distributions per class ─────────────────────────────────

def plot_llr_distributions(
    ensemble:  PerClassHMMEnsemble,
    X_test:    np.ndarray,
    y_test_mc: "pd.Series",
    save_dir:  str,
) -> None:
    """
    For each attack HMM, plot the distribution of LLR scores for
    normal flows vs that attack class on the test set.

    Well-separated distributions confirm that the HMM score is discriminative.
    Overlapping distributions explain false positives/negatives.
    """
    labels     = [l for l in ATTACK_LABELS if l in ensemble.attack_hmms]
    y_test     = np.asarray(y_test_mc)
    llr_matrix = ensemble.score_all(X_test)    # (n_test, n_attack_classes)

    ncols = 4
    nrows = (len(labels) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols * 4, nrows * 3.5))
    axes = axes.flatten()

    fig.suptitle(
        "HMM Log-Likelihood Ratio Score Distributions\n"
        "LLR = log P(x | attack HMM) − log P(x | normal HMM)\n"
        "Positive LLR → classified as attack",
        fontsize=12, fontweight="bold",
    )

    for idx, label in enumerate(labels):
        ax       = axes[idx]
        col_idx  = ATTACK_LABELS.index(label)
        scores   = llr_matrix[:, col_idx]

        normal_scores = scores[y_test == NORMAL_LABEL]
        attack_scores = scores[y_test == label]

        # Clip for visualization
        clip_lo = np.percentile(scores, 1)
        clip_hi = np.percentile(scores, 99)
        bins    = np.linspace(clip_lo, clip_hi, 40)

        ax.hist(normal_scores.clip(clip_lo, clip_hi), bins=bins,
                alpha=0.6, color=NORMAL_COLOR, label="NORMAL",
                density=True, edgecolor="white")
        ax.hist(attack_scores.clip(clip_lo, clip_hi), bins=bins,
                alpha=0.6, color=ATTACK_COLORS.get(label, ATTACK_COLOR),
                label=label.replace("_", " "), density=True, edgecolor="white")

        # Threshold line
        thr = ensemble.thresholds.get(label, 0)
        thr_clipped = np.clip(thr, clip_lo, clip_hi)
        ax.axvline(thr_clipped, color="black", linestyle="--",
                   linewidth=1.5, label=f"Threshold")

        ax.set_title(label.replace("_", "\n"), fontsize=8, fontweight="bold",
                     color=ATTACK_COLORS.get(label, "black"))
        ax.set_xlabel("LLR Score", fontsize=7)
        ax.set_ylabel("Density", fontsize=7)
        ax.legend(fontsize=6)
        ax.tick_params(labelsize=7)

    for idx in range(len(labels), len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    path = os.path.join(save_dir, "05_llr_score_distributions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved => {path}")


# ── Plot 6: Startprob comparison across all HMMs ─────────────────────────────

def plot_startprob_comparison(ensemble: PerClassHMMEnsemble, save_dir: str) -> None:
    """
    Compare the initial state distribution (startprob_) across all HMMs.
    Different attack classes tend to start in different hidden states,
    reflecting distinct protocol initialization patterns.
    """
    all_labels  = [NORMAL_LABEL] + [l for l in ATTACK_LABELS
                                     if l in ensemble.attack_hmms]
    all_models  = [ensemble.normal_hmm] + [ensemble.attack_hmms[l]
                                            for l in all_labels[1:]]
    all_colors  = [NORMAL_COLOR] + [ATTACK_COLORS.get(l, "#333") for l in all_labels[1:]]

    # Pad startprobs to max n_states
    max_states   = max(m.n_components for m in all_models)
    startprobs   = np.zeros((len(all_models), max_states))
    for i, m in enumerate(all_models):
        startprobs[i, :m.n_components] = m.startprob_

    fig, ax = plt.subplots(figsize=(12, 5))
    x       = np.arange(max_states)
    width   = 0.7 / len(all_labels)

    for i, (label, color) in enumerate(zip(all_labels, all_colors)):
        ax.bar(x + i * width, startprobs[i], width,
               label=label.replace("_", " "),
               color=color, alpha=0.85, edgecolor="white")

    ax.set_xticks(x + width * (len(all_labels) - 1) / 2)
    ax.set_xticklabels([f"State {i}" for i in range(max_states)], fontsize=10)
    ax.set_ylabel("Initial State Probability", fontsize=11)
    ax.set_title(
        "Initial State Distribution Comparison Across All HMMs\n"
        "Different attack classes initialize in different protocol states",
        fontsize=12, fontweight="bold",
    )
    ax.legend(fontsize=7, loc="upper right", ncol=3)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.1)

    plt.tight_layout()
    path = os.path.join(save_dir, "06_startprob_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved => {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(VIZ_DIR, exist_ok=True)

    print("=" * 60)
    print("  DNP3 HMM IDS — Transition Matrix Visualizer")
    print("=" * 60)

    # Load ensemble
    print("\n  Loading trained HMM ensemble...")
    ensemble = PerClassHMMEnsemble.load(
        os.path.join(MODEL_DIR, "hmm_ensemble.pkl")
    )

    # Load meta for feature names
    with open(os.path.join(MODEL_DIR, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    feature_cols = meta["feature_cols"]

    # Load test data for LLR distribution plots
    print("  Loading test data for LLR distribution plots...")
    (_, X_test, _, _, _, y_test_mc, _, _) = load_and_prepare(
        train_csv    = TRAIN_CSV,
        test_csv     = TEST_CSV,
        feature_cols = feature_cols,
    )

    # ── Generate all plots ────────────────────────────────────────────────────
    print(f"\n  Generating visualizations => {VIZ_DIR}\n")

    print("  [1/6] Normal HMM transition matrix...")
    plot_normal_transmat(ensemble, VIZ_DIR)

    print("  [2/6] All attack HMM transition matrices...")
    plot_all_attack_transmats(ensemble, VIZ_DIR)

    print("  [3/6] Transition difference matrices (Attack − Normal)...")
    plot_transition_differences(ensemble, VIZ_DIR)

    print("  [4/6] Normal HMM state emission profiles...")
    plot_emission_profiles(ensemble, feature_cols, VIZ_DIR, top_n_feats=8)

    print("  [5/6] LLR score distributions per attack class...")
    plot_llr_distributions(ensemble, X_test, y_test_mc, VIZ_DIR)

    print("  [6/6] Initial state distribution comparison...")
    plot_startprob_comparison(ensemble, VIZ_DIR)

    print(f"\n{'='*60}")
    print(f"  All 6 visualizations saved to: {VIZ_DIR}")
    print(f"{'='*60}")
    print("""
  Interpretation guide:
  ─────────────────────────────────────────────────────────
  Plot 1  Normal HMM transmat: shows the steady READ/RESPONSE
          polling cycle the protocol follows under normal operation.
          High diagonal values = strong self-loop (stable states).

  Plot 2  Attack HMMs: each attack class has a distinct transition
          structure. WARM_RESTART shows near-absorbing state (S2→S2=0.99).
          DNP3_INFO shows strong pull toward State 1.

  Plot 3  Difference matrices: Red cells = transitions MORE probable
          in attack than normal. These are the anomalous transitions
          the HMM detects. Blue = suppressed normal transitions.

  Plot 4  Emission profiles: each hidden state has a characteristic
          feature profile. State 0/1 capture normal polling;
          higher states capture edge-case flows.

  Plot 5  LLR distributions: well-separated = easy to detect (REPLAY,
          DNP3_ENUMERATE). Overlapping = harder (COLD_RESTART group).
          The threshold line shows where the decision boundary sits.

  Plot 6  Startprob: different attack classes begin in different states,
          reflecting distinct session initialization behaviors.
  ─────────────────────────────────────────────────────────
""")


if __name__ == "__main__":
    main()
