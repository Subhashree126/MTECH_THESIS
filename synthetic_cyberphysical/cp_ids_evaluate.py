"""
cp_ids_evaluate.py
-------------------
Evaluates the trained Dual-HMM + RF Cyber-Physical IDS on the held-out test set.

Also runs three ablation experiments to demonstrate the value of each component:
  A. Physical HMM only   (no cyber features, no cyber HMM)
  B. Cyber HMM only      (no physical features, no physical HMM)
  C. Full dual-HMM + RF  (the proposed system)

This directly supports the thesis claim:
  "Physical anomalies and cyber anomalies provide complementary detection
   signals; attacks invisible in one domain alone are detectable in the
   combined cyber-physical representation."

Input : outputs/cp_models/  (from cp_ids_train.py)
Output: outputs/cp_results/
          cp_binary_metrics.csv
          cp_perclass_rates.csv
          cp_feature_importance.csv
          cp_confusion_matrix.png
          cp_perclass_rates.png
          cp_ablation.png
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.hmm_model import PerClassHMMEnsemble
from models.rf_classifier import HybridRFClassifier

MODEL_DIR   = "outputs/cp_models"
RESULTS_DIR = "outputs/cp_results"
NORMAL_LABEL = "NORMAL"


def load_artefacts():
    phys_hmm = PerClassHMMEnsemble.load(
        os.path.join(MODEL_DIR, "physical_hmm.pkl"))
    cyber_hmm = PerClassHMMEnsemble.load(
        os.path.join(MODEL_DIR, "cyber_hmm.pkl"))
    rf_clf = HybridRFClassifier.load(
        os.path.join(MODEL_DIR, "rf_classifier.pkl"))
    with open(os.path.join(MODEL_DIR, "scalers.pkl"), "rb") as f:
        scalers = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    return phys_hmm, cyber_hmm, rf_clf, scalers, meta


def binary_metrics(y_true, y_pred, y_proba=None):
    p  = precision_score(y_true, y_pred, zero_division=0)
    r  = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_proba) if y_proba is not None else float("nan")
    except Exception:
        auc = float("nan")
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    norm_acc = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f1, "auc": auc,
            "normal_acc": norm_acc,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def print_metrics(name, m):
    print(f"\n  {'='*45}")
    print(f"  {name}")
    print(f"  {'='*45}")
    print(f"  Precision       : {m['precision']:.4f}")
    print(f"  Recall          : {m['recall']:.4f}")
    print(f"  F1 Score        : {m['f1']:.4f}")
    print(f"  ROC-AUC         : {m['auc']:.4f}")
    print(f"  Normal Accuracy : {m['normal_acc']:.4f}")
    print(f"  FN={m['fn']}  FP={m['fp']}")


def plot_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Attack"])
    ax.set_yticklabels(["Normal", "Attack"])
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    ax.set_title("Confusion Matrix — CP-IDS", fontsize=12, fontweight="bold")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=16, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved => {save_path}")


def plot_ablation(results: dict, save_path: str):
    """Bar chart comparing F1, Recall, Normal Acc across ablation configs."""
    configs = list(results.keys())
    metrics_to_plot = ["f1", "recall", "normal_acc"]
    labels_map = {"f1": "F1", "recall": "Recall", "normal_acc": "Normal Acc"}
    colors = ["#2196F3", "#4CAF50", "#FF9800"]

    x     = np.arange(len(configs))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (metric, color) in enumerate(zip(metrics_to_plot, colors)):
        vals = [results[c][metric] for c in configs]
        ax.bar(x + i * width, vals, width, label=labels_map[metric],
               color=color, alpha=0.85, edgecolor="white")

    ax.set_xticks(x + width)
    ax.set_xticklabels(configs, fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Ablation Study — Dual HMM + RF Cyber-Physical IDS",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # Annotate FN count
    for i, c in enumerate(configs):
        fn = results[c]["fn"]
        ax.text(x[i] + width, 1.04, f"FN={fn}",
                ha="center", fontsize=9, fontweight="bold",
                color="red" if fn > 0 else "green")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved => {save_path}")


def plot_perclass(y_true_mc, y_pred_mc, attack_labels, save_path):
    rates = {}
    for label in attack_labels:
        mask = y_true_mc == label
        if mask.sum() == 0:
            continue
        if label == NORMAL_LABEL:
            rate = float((y_pred_mc[mask] == NORMAL_LABEL).mean())
        else:
            rate = float((y_pred_mc[mask] != NORMAL_LABEL).mean())
        rates[label] = rate

    labels = [l for l in rates if l != NORMAL_LABEL]
    vals   = [rates[l] for l in labels]
    norm   = rates.get(NORMAL_LABEL, 0.0)
    colors = ["seagreen" if v >= 0.9 else "tomato" for v in vals]

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(labels, vals, color=colors, alpha=0.85, edgecolor="white")
    ax.axhline(norm, color="steelblue", linestyle=":",
               linewidth=1.5, label=f"Normal accuracy: {norm:.1%}")
    ax.axhline(0.9, color="orange", linestyle="--",
               linewidth=1.5, label="90% threshold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Detection Rate", fontsize=12)
    ax.set_title("Per-Class Detection Rate — Dual HMM + RF CP-IDS",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.1%}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved => {save_path}")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("  Cyber-Physical IDS — Evaluation")
    print("=" * 60)

    # ── Load ──────────────────────────────────────────────────────────────────
    print("\n[Step 1] Loading trained models...")
    phys_hmm, cyber_hmm, rf_clf, scalers, meta = load_artefacts()

    X_test    = meta["X_test_combined"]
    y_bin     = meta["y_bin_test"]
    y_mc      = meta["y_mc_test"]
    n_phys    = len(meta["phys_cols"])
    n_cyber   = len(meta["cyber_cols"])
    n_phys_sc = len(meta["phys_score_names"])   # = n_attack_classes
    n_cyber_sc= len(meta["cyber_score_names"])

    # Column slices in combined matrix
    # [phys | cyber | phys_llr | cyber_llr]
    sl_phys      = slice(0,                  n_phys)
    sl_cyber     = slice(n_phys,             n_phys + n_cyber)
    sl_phys_llr  = slice(n_phys + n_cyber,   n_phys + n_cyber + n_phys_sc)
    sl_cyber_llr = slice(n_phys + n_cyber + n_phys_sc,
                         n_phys + n_cyber + n_phys_sc + n_cyber_sc)

    # ── Full system evaluation ─────────────────────────────────────────────────
    print("\n[Step 2] Full system evaluation...")
    bin_preds  = rf_clf.predict_binary(X_test)
    mc_preds   = rf_clf.predict_multiclass(X_test)
    bin_proba  = rf_clf.predict_proba_binary(X_test)

    full_metrics = binary_metrics(y_bin, bin_preds, bin_proba)
    print_metrics("Full Dual-HMM + RF System", full_metrics)

    # ── Ablation A: Physical HMM + RF only ────────────────────────────────────
    print("\n[Step 3] Ablation A — Physical domain only...")
    # Use only physical features + physical LLR scores
    X_ablation_phys = np.hstack([
        X_test[:, sl_phys],
        X_test[:, sl_phys_llr],
    ])
    # Pad to full combined width with zeros for missing cyber columns
    X_padded = np.zeros_like(X_test)
    X_padded[:, sl_phys]     = X_test[:, sl_phys]
    X_padded[:, sl_phys_llr] = X_test[:, sl_phys_llr]
    preds_a  = rf_clf.predict_binary(X_padded)
    proba_a  = rf_clf.predict_proba_binary(X_padded)
    metrics_a = binary_metrics(y_bin, preds_a, proba_a)
    print_metrics("Ablation A: Physical domain only", metrics_a)

    # ── Ablation B: Cyber HMM + RF only ───────────────────────────────────────
    print("\n[Step 4] Ablation B — Cyber domain only...")
    X_padded = np.zeros_like(X_test)
    X_padded[:, sl_cyber]     = X_test[:, sl_cyber]
    X_padded[:, sl_cyber_llr] = X_test[:, sl_cyber_llr]
    preds_b  = rf_clf.predict_binary(X_padded)
    proba_b  = rf_clf.predict_proba_binary(X_padded)
    metrics_b = binary_metrics(y_bin, preds_b, proba_b)
    print_metrics("Ablation B: Cyber domain only", metrics_b)

    # ── Per-class rates ────────────────────────────────────────────────────────
    print("\n[Step 5] Per-class detection rates...")
    all_labels = [NORMAL_LABEL] + [
        l for l in np.unique(y_mc) if l != NORMAL_LABEL
    ]
    rows = []
    print(f"\n  {'Label':<28} {'N':>5}  {'Detected':>8}  {'Rate':>7}  {'Type'}")
    print(f"  {'-'*58}")
    for label in all_labels:
        mask = y_mc == label
        n    = int(mask.sum())
        if n == 0:
            continue
        is_atk = label != NORMAL_LABEL
        correct = int((mc_preds[mask] != NORMAL_LABEL).sum()) if is_atk \
                  else int((mc_preds[mask] == NORMAL_LABEL).sum())
        rate = correct / n
        kind = "ATTACK" if is_atk else "NORMAL"
        ok   = "✓" if rate >= 0.9 else ("~" if rate >= 0.7 else "✗")
        print(f"  {label:<28} {n:>5}  {correct:>8}  {rate:>6.1%}  {kind} {ok}")
        rows.append({"label": label, "n": n, "correct": correct,
                     "rate": round(rate, 4), "type": kind})

    rates_df = pd.DataFrame(rows)

    # ── Save results ──────────────────────────────────────────────────────────
    print("\n[Step 6] Saving results...")
    pd.DataFrame([full_metrics]).to_csv(
        os.path.join(RESULTS_DIR, "cp_binary_metrics.csv"), index=False)
    rates_df.to_csv(
        os.path.join(RESULTS_DIR, "cp_perclass_rates.csv"), index=False)
    rf_clf.feature_importances(top_n=30).to_csv(
        os.path.join(RESULTS_DIR, "cp_feature_importance.csv"), index=False)

    print(f"\n[Step 7] Generating plots...")
    plot_confusion_matrix(y_bin, bin_preds,
        os.path.join(RESULTS_DIR, "cp_confusion_matrix.png"))

    plot_perclass(y_mc, mc_preds, all_labels,
        os.path.join(RESULTS_DIR, "cp_perclass_rates.png"))

    ablation_results = {
        "Physical\nonly":     metrics_a,
        "Cyber\nonly":        metrics_b,
        "Dual HMM\n+ RF":     full_metrics,
    }
    plot_ablation(ablation_results,
        os.path.join(RESULTS_DIR, "cp_ablation.png"))

    # ── Multi-class report ────────────────────────────────────────────────────
    print("\n[Step 8] Multi-class classification report:")
    print(classification_report(y_mc, mc_preds, zero_division=0))

    # ── Final summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  FINAL RESULTS — Dual HMM + RF Cyber-Physical IDS")
    print("=" * 60)
    print(f"  Precision       : {full_metrics['precision']:.4f}")
    print(f"  Recall          : {full_metrics['recall']:.4f}")
    print(f"  F1 Score        : {full_metrics['f1']:.4f}")
    print(f"  ROC-AUC         : {full_metrics['auc']:.4f}")
    print(f"  Normal Accuracy : {full_metrics['normal_acc']:.4f}")
    print(f"  False Negatives : {full_metrics['fn']}")
    print(f"  False Positives : {full_metrics['fp']}")
    print(f"\n  Ablation comparison:")
    print(f"  {'Config':<25} {'F1':>7}  {'Recall':>7}  {'FN':>5}")
    print(f"  {'-'*48}")
    for name, m in ablation_results.items():
        print(f"  {name.replace(chr(10),' '):<25} {m['f1']:>7.4f}  "
              f"{m['recall']:>7.4f}  {m['fn']:>5}")
    print("=" * 60)


if __name__ == "__main__":
    main()
