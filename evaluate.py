"""
evaluate.py
------------
Evaluation pipeline for the trained Hybrid HMM + RF IDS.

Loads the trained models from outputs/models/, runs inference on the
balanced test set, and computes:
    - Binary detection metrics (Precision, Recall, F1, ROC-AUC)
    - Confusion matrix
    - Per-class detection rates
    - Feature importance ranking
    - Saves all results to outputs/results/

Usage:
    python evaluate.py

    Results are saved to outputs/results/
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
from pathlib import Path
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    confusion_matrix, roc_auc_score, classification_report,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    TRAIN_CSV,
    TEST_CSV,
    MODEL_DIR,
    RESULTS_DIR,
    ATTACK_LABELS,
    NORMAL_LABEL,
)
from preprocessing.feature_engineer import load_and_prepare
from models.hmm_model import PerClassHMMEnsemble
from models.rf_classifier import HybridRFClassifier


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_models(model_dir: str) -> tuple:
    """
    Load all trained model artifacts from disk.

    Returns:
        (hmm_ensemble, rf_clf, scaler, meta)
    """
    hmm_ensemble = PerClassHMMEnsemble.load(
        os.path.join(model_dir, "hmm_ensemble.pkl")
    )
    rf_clf = HybridRFClassifier.load(
        os.path.join(model_dir, "rf_classifier.pkl")
    )

    with open(os.path.join(model_dir, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)

    with open(os.path.join(model_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    return hmm_ensemble, rf_clf, scaler, meta


def print_binary_metrics(
    y_true:  np.ndarray,
    y_pred:  np.ndarray,
    y_proba: np.ndarray,
) -> dict:
    """Print and return binary detection metrics."""
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall    = recall_score(y_true, y_pred, zero_division=0)
    f1        = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_proba)
    except Exception:
        auc = float("nan")

    cm        = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    normal_acc = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    print(f"\n  {'='*45}")
    print(f"  Binary Detection Results")
    print(f"  {'='*45}")
    print(f"  Precision       : {precision:.4f}")
    print(f"  Recall          : {recall:.4f}")
    print(f"  F1 Score        : {f1:.4f}")
    print(f"  ROC-AUC         : {auc:.4f}")
    print(f"  Normal Accuracy : {normal_acc:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"    TN={tn}  FP={fp}")
    print(f"    FN={fn}  TP={tp}")
    print(f"  {'='*45}")

    return {
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "auc":       auc,
        "normal_acc": normal_acc,
        "tn": int(tn), "fp": int(fp),
        "fn": int(fn), "tp": int(tp),
    }


def print_per_class_rates(
    y_true_mc: "pd.Series | np.ndarray",
    y_pred_mc: np.ndarray,
    all_labels: list[str],
) -> pd.DataFrame:
    """Print and return per-class detection / accuracy rates."""
    y_true = np.asarray(y_true_mc)

    rows = []
    print(f"\n  Per-Class Detection Rates:")
    print(f"  {'Label':<28} {'N':>5}  {'Correct':>8}  {'Rate':>7}  {'Type'}")
    print(f"  {'-'*58}")

    for label in all_labels:
        mask    = y_true == label
        n       = int(mask.sum())
        is_atk  = label != NORMAL_LABEL

        if is_atk:
            # detection rate: how many were NOT predicted as normal
            correct = int((y_pred_mc[mask] != NORMAL_LABEL).sum())
        else:
            # accuracy: how many were correctly predicted as normal
            correct = int((y_pred_mc[mask] == NORMAL_LABEL).sum())

        rate = correct / n if n > 0 else 0.0
        ok   = "✓" if rate >= 0.9 else ("~" if rate >= 0.7 else "✗")
        kind = "ATTACK" if is_atk else "NORMAL"

        print(f"  {label:<28} {n:>5}  {correct:>8}  {rate:>6.1%}  {kind} {ok}")
        rows.append({
            "label":    label,
            "n":        n,
            "correct":  correct,
            "rate":     round(rate, 4),
            "type":     kind,
        })

    return pd.DataFrame(rows)


# ── Plot helpers ──────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str,
) -> None:
    """Save binary confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    plt.colorbar(im, ax=ax)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Attack"])
    ax.set_yticklabels(["Normal", "Attack"])
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    ax.set_title("Confusion Matrix — Binary Detection", fontsize=12, fontweight="bold")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=16, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved => {save_path}")


def plot_per_class_rates(
    rates_df: pd.DataFrame,
    save_path: str,
) -> None:
    """Save per-class detection rate bar chart."""
    attack_rows  = rates_df[rates_df["type"] == "ATTACK"]
    normal_rate  = float(rates_df[rates_df["type"] == "NORMAL"]["rate"].values[0])

    labels  = attack_rows["label"].tolist()
    rates   = attack_rows["rate"].tolist()
    colors  = ["seagreen" if r >= 0.9 else "tomato" for r in rates]

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(labels, rates, color=colors, alpha=0.85, edgecolor="white")
    ax.axhline(0.9, color="orange", linestyle="--", linewidth=1.5,
               label="90% threshold")
    ax.axhline(normal_rate, color="steelblue", linestyle=":",
               linewidth=1.5, label=f"Normal accuracy: {normal_rate:.1%}")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Detection Rate", fontsize=12)
    ax.set_title("Per-Attack-Class Detection Rate — Hybrid HMM + RF IDS",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{rate:.1%}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved => {save_path}")


def plot_feature_importance(
    rf_clf:    HybridRFClassifier,
    save_path: str,
    top_n:     int = 20,
) -> None:
    """Save horizontal bar chart of top-N feature importances."""
    imp_df = rf_clf.feature_importances(top_n=top_n)
    fig, ax = plt.subplots(figsize=(10, 7))
    # color HMM score features differently
    colors = [
        "steelblue" if "hmm_score" in f else "slategray"
        for f in imp_df["feature"]
    ]
    ax.barh(imp_df["feature"], imp_df["importance"],
            color=colors, alpha=0.85, edgecolor="white")
    ax.set_xlabel("Feature Importance (Gini)", fontsize=11)
    ax.set_title(f"Top {top_n} Features — Binary RF (blue = HMM score features)",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved => {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("  DNP3 Semantic Transition IDS — Evaluation Pipeline")
    print("=" * 60)

    # ── Load models ───────────────────────────────────────────────────────────
    print("\n[Step 1] Loading trained models...")
    hmm_ensemble, rf_clf, scaler, meta = load_models(MODEL_DIR)

    feature_cols    = meta["feature_cols"]
    hmm_score_names = meta["hmm_score_names"]
    combined_names  = meta["combined_names"]

    # ── Load and preprocess test data ─────────────────────────────────────────
    print("\n[Step 2] Loading and preprocessing test data...")

    (_, X_test,
     _, y_test_bin,
     _, y_test_mc,
     _, _) = load_and_prepare(
        train_csv    = TRAIN_CSV,
        test_csv     = TEST_CSV,
        feature_cols = feature_cols,
    )

    # ── Compute HMM scores ────────────────────────────────────────────────────
    print("\n[Step 3] Computing HMM log-likelihood ratio scores on test set...")
    llr_test = hmm_ensemble.score_all(X_test)
    print(f"  LLR matrix shape: {llr_test.shape}")

    # ── Assemble combined feature matrix ──────────────────────────────────────
    X_test_combined = np.hstack([X_test, llr_test])
    print(f"  Combined feature matrix shape: {X_test_combined.shape}")

    # ── Binary detection ──────────────────────────────────────────────────────
    print("\n[Step 4] Binary detection evaluation...")
    bin_preds  = rf_clf.predict_binary(X_test_combined)
    bin_proba  = rf_clf.predict_proba_binary(X_test_combined)
    bin_metrics = print_binary_metrics(y_test_bin, bin_preds, bin_proba)

    # ── Per-class detection rates ─────────────────────────────────────────────
    print("\n[Step 5] Per-class detection rates...")
    mc_preds  = rf_clf.predict_multiclass(X_test_combined)
    all_labels = [NORMAL_LABEL] + ATTACK_LABELS
    rates_df  = print_per_class_rates(y_test_mc, mc_preds, all_labels)

    # ── Multi-class classification report ─────────────────────────────────────
    print("\n[Step 6] Multi-class classification report:")
    print(classification_report(y_test_mc, mc_preds, zero_division=0))

    # ── Feature importance ────────────────────────────────────────────────────
    print("\n[Step 7] Top feature importances (binary RF):")
    imp_df = rf_clf.feature_importances(top_n=15)
    print(imp_df.to_string(index=False))

    # ── Save results ──────────────────────────────────────────────────────────
    print("\n[Step 8] Saving results and plots...")

    # Metrics CSV
    metrics_df = pd.DataFrame([bin_metrics])
    metrics_path = os.path.join(RESULTS_DIR, "binary_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"  Metrics saved => {metrics_path}")

    # Per-class CSV
    perclass_path = os.path.join(RESULTS_DIR, "per_class_rates.csv")
    rates_df.to_csv(perclass_path, index=False)
    print(f"  Per-class rates saved => {perclass_path}")

    # Feature importance CSV
    imp_path = os.path.join(RESULTS_DIR, "feature_importance.csv")
    rf_clf.feature_importances(top_n=50).to_csv(imp_path, index=False)
    print(f"  Feature importances saved => {imp_path}")

    # Plots
    plot_confusion_matrix(
        y_test_bin, bin_preds,
        os.path.join(RESULTS_DIR, "confusion_matrix.png"),
    )
    plot_per_class_rates(
        rates_df,
        os.path.join(RESULTS_DIR, "per_class_detection_rates.png"),
    )
    plot_feature_importance(
        rf_clf,
        os.path.join(RESULTS_DIR, "feature_importance.png"),
    )

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  FINAL RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Precision       : {bin_metrics['precision']:.4f}")
    print(f"  Recall          : {bin_metrics['recall']:.4f}")
    print(f"  F1 Score        : {bin_metrics['f1']:.4f}")
    print(f"  ROC-AUC         : {bin_metrics['auc']:.4f}")
    print(f"  Normal Accuracy : {bin_metrics['normal_acc']:.4f}")
    print(f"  False Negatives : {bin_metrics['fn']}")
    print(f"  False Positives : {bin_metrics['fp']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
