"""
cp_ids_train.py
----------------
Trains the Dual-HMM + RF Cyber-Physical IDS on the IEEE 9-bus hybrid dataset.

Architecture (extends the existing DNP3 HMM+RF IDS):

  Physical features (V, TH, Pf, Pg, aggregates)
        → Physical HMM (per-class Gaussian HMM)
        → Physical LLR scores  (detects physical anomalies)

  Synthesized DNP3 cyber features (IAT, pkt counts, engineered indicators)
        → Cyber HMM (per-class Gaussian HMM, same architecture)
        → Cyber LLR scores     (detects network-layer anomalies)

  Combined input to RF:
        [physical features | DNP3 cyber features | physical LLR | cyber LLR]
        → Random Forest (binary + multiclass)
        → Final intrusion decision

This uses the SAME model classes (PerClassHMMEnsemble, HybridRFClassifier)
from the existing DNP3 IDS — no new model code needed.

Input : ieee9_hybrid_dataset.csv
Output: outputs/cp_models/{physical_hmm.pkl, cyber_hmm.pkl,
                            rf_classifier.pkl, scaler.pkl, meta.pkl}
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, recall_score, precision_score

# ── Reuse existing model classes ──────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.hmm_model import PerClassHMMEnsemble
from models.rf_classifier import HybridRFClassifier

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_CSV    = "ieee9_hybrid_dataset.csv"
MODEL_DIR    = "outputs/cp_models"
RESULTS_DIR  = "outputs/cp_results"
NORMAL_LABEL = "NORMAL"
RANDOM_STATE = 42

# Physical features from MATLAB IEEE 9-bus simulation
PHYSICAL_FEATURES = (
    [f"V{i}"  for i in range(1, 10)] +
    [f"TH{i}" for i in range(1, 10)] +
    [f"Pf{i}" for i in range(1, 10)] +
    [f"Pg{i}" for i in range(1, 4)]  +
    ["Pd_total", "Pg_total", "Ploss", "physical_anomaly_score"]
)

# Synthesized DNP3 cyber features
DNP3_CYBER_FEATURES = [
    "pktsFromMASTER", "pktsFromSLAVE", "TotPktsInFlow",
    "TotalFwdPkts", "TotalBwdPkts",
    "FlowIAT_MEAN", "FlowIAT_STD", "FlowIAT_MAX",
    "FlowPkts/sec", "APPflowBytes/sec", "duration",
    "fwdIAT_MEAN", "bwdIAT_MEAN",
    "mostCommonREQ_FUNC_CODE", "mostCommonRESP_FUNC_CODE", "firstPacketDIR",
    "is_direct_operate", "is_unsolicited_resp", "is_outstation_init",
    "req_resp_ratio", "low_pkt_flow", "high_iat",
    "very_low_pkts_sec", "very_high_pkts_sec",
]


def load_dataset(csv_path: str):
    df = pd.read_csv(csv_path)
    print(f"Loaded: {csv_path}  ({len(df):,} rows)")

    phys_avail  = [c for c in PHYSICAL_FEATURES  if c in df.columns]
    cyber_avail = [c for c in DNP3_CYBER_FEATURES if c in df.columns]

    if len(phys_avail) < len(PHYSICAL_FEATURES):
        missing = set(PHYSICAL_FEATURES) - set(phys_avail)
        print(f"  [WARN] Missing physical features: {sorted(missing)}")
    if len(cyber_avail) < len(DNP3_CYBER_FEATURES):
        missing = set(DNP3_CYBER_FEATURES) - set(cyber_avail)
        print(f"  [WARN] Missing cyber features: {sorted(missing)}")

    X_phys  = df[phys_avail].fillna(0).values.astype(float)
    X_cyber = df[cyber_avail].fillna(0).values.astype(float)
    y_mc    = df["dnp3_label"].astype(str)
    y_bin   = (y_mc != NORMAL_LABEL).astype(int).values

    print(f"  Physical features  : {len(phys_avail)}")
    print(f"  DNP3 cyber features: {len(cyber_avail)}")
    print(f"  Attack samples     : {y_bin.sum():,}  ({y_bin.mean()*100:.1f}%)")
    print(f"  Normal samples     : {(y_bin==0).sum():,}")
    print(f"\n  Class distribution:")
    print(y_mc.value_counts().to_string())

    return X_phys, X_cyber, y_bin, y_mc, phys_avail, cyber_avail


def main():
    os.makedirs(MODEL_DIR,   exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("  Cyber-Physical IDS — Dual HMM + RF Training")
    print("=" * 60)

    # ── Step 1: Load ──────────────────────────────────────────────────────────
    print("\n[Step 1] Loading hybrid dataset...")
    X_phys, X_cyber, y_bin, y_mc, phys_cols, cyber_cols = load_dataset(INPUT_CSV)

    # ── Step 2: Stratified split (70% train / 15% val / 15% test) ────────────
    print("\n[Step 2] Stratified train / val / test split...")

    # First split off test set
    idx = np.arange(len(y_bin))
    idx_tv, idx_test = train_test_split(
        idx, test_size=0.15, random_state=RANDOM_STATE, stratify=y_mc
    )
    # Then split train into train + val
    idx_train, idx_val = train_test_split(
        idx_tv, test_size=0.15/0.85, random_state=RANDOM_STATE,
        stratify=y_mc.iloc[idx_tv]
    )

    X_phys_train,  X_phys_val,  X_phys_test  = (
        X_phys[idx_train],  X_phys[idx_val],  X_phys[idx_test]
    )
    X_cyber_train, X_cyber_val, X_cyber_test  = (
        X_cyber[idx_train], X_cyber[idx_val], X_cyber[idx_test]
    )
    y_bin_train, y_bin_val, y_bin_test = (
        y_bin[idx_train], y_bin[idx_val], y_bin[idx_test]
    )
    y_mc_train = y_mc.iloc[idx_train]
    y_mc_val   = y_mc.iloc[idx_val]
    y_mc_test  = y_mc.iloc[idx_test]

    print(f"  Train : {len(idx_train):,}  "
          f"Val : {len(idx_val):,}  "
          f"Test : {len(idx_test):,}")

    # ── Step 3: Fit scalers (separate for physical and cyber) ─────────────────
    print("\n[Step 3] Fitting feature scalers...")
    phys_scaler  = StandardScaler()
    cyber_scaler = StandardScaler()

    X_phys_train_sc  = phys_scaler.fit_transform(X_phys_train)
    X_phys_val_sc    = phys_scaler.transform(X_phys_val)
    X_phys_test_sc   = phys_scaler.transform(X_phys_test)

    X_cyber_train_sc = cyber_scaler.fit_transform(X_cyber_train)
    X_cyber_val_sc   = cyber_scaler.transform(X_cyber_val)
    X_cyber_test_sc  = cyber_scaler.transform(X_cyber_test)

    # ── Step 4: Train Physical HMM ensemble ───────────────────────────────────
    print("\n[Step 4] Training Physical HMM ensemble...")
    print("  Models DNP3 physical state transitions (V, TH, Pf, Pg)")
    physical_hmm = PerClassHMMEnsemble()
    physical_hmm.fit(
        X_train    = X_phys_train_sc,
        y_train_mc = y_mc_train,
        X_val      = X_phys_val_sc,
        y_val_mc   = y_mc_val,
        verbose    = True,
    )
    physical_hmm.save(os.path.join(MODEL_DIR, "physical_hmm.pkl"))

    # ── Step 5: Train Cyber HMM ensemble ──────────────────────────────────────
    print("\n[Step 5] Training Cyber HMM ensemble...")
    print("  Models synthesized DNP3 network behavior (IAT, pkt counts, indicators)")
    cyber_hmm = PerClassHMMEnsemble()
    cyber_hmm.fit(
        X_train    = X_cyber_train_sc,
        y_train_mc = y_mc_train,
        X_val      = X_cyber_val_sc,
        y_val_mc   = y_mc_val,
        verbose    = True,
    )
    cyber_hmm.save(os.path.join(MODEL_DIR, "cyber_hmm.pkl"))

    # ── Step 6: Compute LLR scores for all splits ─────────────────────────────
    print("\n[Step 6] Computing HMM LLR scores...")
    phys_score_names  = [f"phys_{n}"  for n in physical_hmm.score_column_names()]
    cyber_score_names = [f"cyber_{n}" for n in cyber_hmm.score_column_names()]

    llr_phys_train  = physical_hmm.score_all(X_phys_train_sc)
    llr_phys_val    = physical_hmm.score_all(X_phys_val_sc)
    llr_phys_test   = physical_hmm.score_all(X_phys_test_sc)

    llr_cyber_train = cyber_hmm.score_all(X_cyber_train_sc)
    llr_cyber_val   = cyber_hmm.score_all(X_cyber_val_sc)
    llr_cyber_test  = cyber_hmm.score_all(X_cyber_test_sc)

    print(f"  Physical LLR  shape (train): {llr_phys_train.shape}")
    print(f"  Cyber LLR     shape (train): {llr_cyber_train.shape}")

    # ── Step 7: Assemble combined feature matrix ───────────────────────────────
    # [physical (norm) | cyber (norm) | physical LLR | cyber LLR]
    print("\n[Step 7] Assembling combined feature matrix...")
    X_train_combined = np.hstack([
        X_phys_train_sc, X_cyber_train_sc,
        llr_phys_train,  llr_cyber_train,
    ])
    X_val_combined = np.hstack([
        X_phys_val_sc,  X_cyber_val_sc,
        llr_phys_val,   llr_cyber_val,
    ])
    X_test_combined = np.hstack([
        X_phys_test_sc, X_cyber_test_sc,
        llr_phys_test,  llr_cyber_test,
    ])

    combined_names = (
        phys_cols + cyber_cols
        + phys_score_names + cyber_score_names
    )

    print(f"  Combined dimension : {X_train_combined.shape[1]}")
    print(f"    Physical features : {len(phys_cols)}")
    print(f"    Cyber features    : {len(cyber_cols)}")
    print(f"    Physical HMM LLR  : {len(phys_score_names)}")
    print(f"    Cyber HMM LLR     : {len(cyber_score_names)}")

    # ── Step 8: Train Random Forest ───────────────────────────────────────────
    print("\n[Step 8] Training Random Forest classifier...")
    rf_clf = HybridRFClassifier()
    rf_clf.fit(
        X             = X_train_combined,
        y_binary      = y_bin_train,
        y_multiclass  = y_mc_train,
        feature_names = combined_names,
        verbose       = True,
    )
    rf_clf.save(os.path.join(MODEL_DIR, "rf_classifier.pkl"))

    # ── Step 9: Save artefacts ────────────────────────────────────────────────
    print("\n[Step 9] Saving artefacts...")
    with open(os.path.join(MODEL_DIR, "scalers.pkl"), "wb") as f:
        pickle.dump({"physical": phys_scaler, "cyber": cyber_scaler}, f)

    meta = {
        "phys_cols":          phys_cols,
        "cyber_cols":         cyber_cols,
        "phys_score_names":   phys_score_names,
        "cyber_score_names":  cyber_score_names,
        "combined_names":     combined_names,
        "normal_label":       NORMAL_LABEL,
        # Save test split so evaluate script does not need to reload dataset
        "X_test_combined":    X_test_combined,
        "y_bin_test":         y_bin_test,
        "y_mc_test":          y_mc_test.values,
    }
    with open(os.path.join(MODEL_DIR, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)

    print(f"  Models saved to : {MODEL_DIR}/")

    # ── Sanity check ──────────────────────────────────────────────────────────
    train_preds = rf_clf.predict_binary(X_train_combined)
    print(f"\n[Sanity Check] Training set performance:")
    print(f"  F1       : {f1_score(y_bin_train, train_preds):.4f}")
    print(f"  Recall   : {recall_score(y_bin_train, train_preds):.4f}")
    print(f"  Precision: {precision_score(y_bin_train, train_preds):.4f}")

    print("\n" + "=" * 60)
    print(f"  Training complete.")
    print(f"  Run cp_ids_evaluate.py to evaluate on the test set.")
    print("=" * 60)


if __name__ == "__main__":
    main()
