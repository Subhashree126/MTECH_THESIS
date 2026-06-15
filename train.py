"""
train.py
---------
Full training pipeline for the Semantic Transition-Based DNP3 IDS.

Pipeline steps:
    1. Load and preprocess balanced CSV splits (Track A)
    2. Split training data into train / validation (for HMM threshold tuning)
    3. Train per-class Gaussian HMM ensemble
    4. Compute HMM log-likelihood ratio scores for all splits
    5. Assemble combined feature matrix [Track A | HMM scores]
    6. Train hybrid Random Forest classifier (binary + multi-class)
    7. Save trained models to disk

Usage:
    python train.py

    Trained models are saved to outputs/models/
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# ── Project imports ───────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    TRAIN_CSV,
    TEST_CSV,
    MODEL_DIR,
    RESULTS_DIR,
    RF_CSV_FEATURES,
    TRACK_A_ENGINEERED,
    VALIDATION_SPLIT,
    RANDOM_STATE,
    ATTACK_LABELS,
    NORMAL_LABEL,
)
from preprocessing.feature_engineer import load_and_prepare
from models.hmm_model import PerClassHMMEnsemble
from models.rf_classifier import HybridRFClassifier


def assemble_combined_features(
    X_csv:       np.ndarray,
    llr_scores:  np.ndarray,
    csv_feature_names: list[str],
    hmm_score_names:   list[str],
) -> tuple[np.ndarray, list[str]]:
    """
    Concatenate Track A CSV features with HMM LLR scores into one matrix.

    Args:
        X_csv:             Track A feature matrix, shape (n, n_csv_features).
        llr_scores:        HMM LLR score matrix,  shape (n, n_attack_classes).
        csv_feature_names: Column names for X_csv.
        hmm_score_names:   Column names for llr_scores.

    Returns:
        (combined_matrix, combined_feature_names)
    """
    X_combined     = np.hstack([X_csv, llr_scores])
    combined_names = csv_feature_names + hmm_score_names
    return X_combined, combined_names


def main():
    os.makedirs(MODEL_DIR,   exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("  DNP3 Semantic Transition IDS — Training Pipeline")
    print("=" * 60)

    # ── Step 1: Load and preprocess CSV data (Track A) ────────────────────────
    print("\n[Step 1] Loading and preprocessing CSV data...")

    (X_train_full, X_test,
     y_train_bin_full, y_test_bin,
     y_train_mc_full, y_test_mc,
     scaler, feature_cols) = load_and_prepare(
        train_csv    = TRAIN_CSV,
        test_csv     = TEST_CSV,
        feature_cols = RF_CSV_FEATURES,
    )

    # ── Step 2: Train / validation split for HMM threshold tuning ─────────────
    print("\n[Step 2] Splitting training data into train / validation...")

    (X_train, X_val,
     y_train_bin, y_val_bin,
     y_train_mc,  y_val_mc) = train_test_split(
        X_train_full,
        y_train_bin_full,
        y_train_mc_full,
        test_size    = VALIDATION_SPLIT,
        random_state = RANDOM_STATE,
        stratify     = y_train_mc_full,
    )

    print(f"  Train split : {len(X_train):,} flows")
    print(f"  Val split   : {len(X_val):,} flows")

    # ── Step 3: Train per-class HMM ensemble ──────────────────────────────────
    print("\n[Step 3] Training per-class Gaussian HMM ensemble...")

    hmm_ensemble = PerClassHMMEnsemble()
    hmm_ensemble.fit(
        X_train    = X_train,
        y_train_mc = y_train_mc,
        X_val      = X_val,
        y_val_mc   = y_val_mc,
        verbose    = True,
    )

    hmm_model_path = os.path.join(MODEL_DIR, "hmm_ensemble.pkl")
    hmm_ensemble.save(hmm_model_path)

    # ── Step 4: Compute HMM LLR scores for all splits ─────────────────────────
    print("\n[Step 4] Computing HMM log-likelihood ratio scores...")

    hmm_score_names = hmm_ensemble.score_column_names()

    print("  Scoring training set...", end=" ", flush=True)
    llr_train = hmm_ensemble.score_all(X_train_full)
    print(f"done. Shape: {llr_train.shape}")

    print("  Scoring test set...", end=" ", flush=True)
    llr_test  = hmm_ensemble.score_all(X_test)
    print(f"done. Shape: {llr_test.shape}")

    # ── Step 5: Assemble combined feature matrices ────────────────────────────
    print("\n[Step 5] Assembling combined feature matrices [Track A | HMM scores]...")

    X_train_combined, combined_names = assemble_combined_features(
        X_train_full, llr_train, feature_cols, hmm_score_names
    )
    X_test_combined, _ = assemble_combined_features(
        X_test, llr_test, feature_cols, hmm_score_names
    )

    print(f"  Combined feature dimension: {X_train_combined.shape[1]}")
    print(f"    Track A features : {len(feature_cols)}")
    print(f"    HMM score features: {len(hmm_score_names)}")

    # ── Step 6: Train Random Forest classifier ────────────────────────────────
    print("\n[Step 6] Training hybrid Random Forest classifier...")

    rf_clf = HybridRFClassifier()
    rf_clf.fit(
        X             = X_train_combined,
        y_binary      = y_train_bin_full,
        y_multiclass  = y_train_mc_full,
        feature_names = combined_names,
        verbose       = True,
    )

    rf_model_path = os.path.join(MODEL_DIR, "rf_classifier.pkl")
    rf_clf.save(rf_model_path)

    # ── Step 7: Save supporting artifacts ────────────────────────────────────
    print("\n[Step 7] Saving supporting artifacts...")

    import pickle

    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"  Scaler saved => {scaler_path}")

    meta_path = os.path.join(MODEL_DIR, "meta.pkl")
    meta = {
        "feature_cols":    feature_cols,
        "hmm_score_names": hmm_score_names,
        "combined_names":  combined_names,
        "attack_labels":   ATTACK_LABELS,
        "normal_label":    NORMAL_LABEL,
    }
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    print(f"  Metadata saved => {meta_path}")

    # ── Quick train-set sanity check ──────────────────────────────────────────
    print("\n[Sanity Check] Training set performance (expected near-perfect):")
    train_preds = rf_clf.predict_binary(X_train_combined)
    from sklearn.metrics import f1_score, recall_score, precision_score
    print(f"  F1       : {f1_score(y_train_bin_full, train_preds):.4f}")
    print(f"  Recall   : {recall_score(y_train_bin_full, train_preds):.4f}")
    print(f"  Precision: {precision_score(y_train_bin_full, train_preds):.4f}")

    print("\n" + "=" * 60)
    print("  Training complete. Models saved to:", MODEL_DIR)
    print("  Run evaluate.py to evaluate on the test set.")
    print("=" * 60)


if __name__ == "__main__":
    main()
