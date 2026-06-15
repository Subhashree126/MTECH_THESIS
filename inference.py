"""
inference.py
-------------
Run the trained Hybrid HMM + RF IDS on new DNP3 flow data.

INPUT REQUIREMENTS
------------------
This IDS was trained on DNP3 Parser labeled CSV files from the Ithaca DNP3
Intrusion Detection Dataset (Radoglou-Grammatikis et al., 2022).

For CSV inference to work correctly, your input CSV must contain columns
produced by the same Custom DNP3 Python Parser used to generate the training
data. Run --check-columns first to validate your file:

    python inference.py --csv path/to/flows.csv --check-columns

SUPPORTED MODES
---------------
1. CSV mode  -- DNP3 Parser CSV (same format as Ithaca dataset training data)
   python inference.py --csv path/to/flows.csv

2. PCAP mode -- raw PCAP file parsed via tshark (Track B only)
   python inference.py --pcap path/to/capture.pcap --label COLD_RESTART
   Note: PCAP mode uses packet-level statistics only. Missing flow-level
   features are filled with 0. Results are indicative, not equivalent
   to CSV-mode inference.
"""

import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    MODEL_DIR,
    RESULTS_DIR,
    NORMAL_LABEL,
    ATTACK_LABELS,
    RF_CSV_FEATURES,
    TRACK_A_ENGINEERED,
)
from preprocessing.feature_engineer import engineer_features
from preprocessing.pcap_parser import parse_pcap, summarize_packets
from preprocessing.sequence_builder import build_sequences, sequences_to_dataframe
from models.hmm_model import PerClassHMMEnsemble
from models.rf_classifier import HybridRFClassifier


# ── Model loading ─────────────────────────────────────────────────────────────

def load_models(model_dir):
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


# ── Column validation ─────────────────────────────────────────────────────────

def check_columns(csv_path, feature_cols):
    """
    Validate CSV columns against the training feature set.
    Returns a report dict with present/missing/coverage/usable keys.
    """
    df = pd.read_csv(csv_path, nrows=5)
    df.columns = df.columns.str.strip()
    csv_cols = set(df.columns.tolist())

    # Engineered features are computed, not read from CSV
    raw_required = [
        f for f in feature_cols
        if f not in TRACK_A_ENGINEERED and not f.startswith("hmm_score_")
    ]

    present  = [f for f in raw_required if f in csv_cols]
    missing  = [f for f in raw_required if f not in csv_cols]
    extra    = [c for c in csv_cols if c not in feature_cols]
    coverage = len(present) / len(raw_required) if raw_required else 0

    # Check which engineered feature dependencies are missing
    eng_deps = [
        "mostCommonREQ_FUNC_CODE", "mostCommonRESP_FUNC_CODE",
        "firstPacketDIR", "pktsFromMASTER", "pktsFromSLAVE",
        "TotPktsInFlow", "FlowIAT_MEAN", "FlowPkts/sec",
    ]
    eng_missing_deps = [d for d in eng_deps if d not in csv_cols]

    return {
        "present":          present,
        "missing":          missing,
        "extra":            extra,
        "n_required":       len(raw_required),
        "n_present":        len(present),
        "coverage":         coverage,
        "eng_missing_deps": eng_missing_deps,
        "usable":           coverage >= 0.7,
    }


def print_column_report(report, csv_path):
    print(f"\n{'='*60}")
    print(f"  Column Compatibility Report: {Path(csv_path).name}")
    print(f"{'='*60}")
    print(f"  Required features : {report['n_required']}")
    print(f"  Present           : {report['n_present']}")
    print(f"  Coverage          : {report['coverage']:.1%}")
    print(f"  Inference usable  : {'YES' if report['usable'] else 'NO'}")

    if report["missing"]:
        print(f"\n  Missing columns ({len(report['missing'])}):")
        for col in sorted(report["missing"]):
            print(f"    x  {col}")

    if report["eng_missing_deps"]:
        print(f"\n  Missing engineered feature dependencies:")
        for col in report["eng_missing_deps"]:
            print(f"    x  {col}")

    if report["extra"]:
        shown = sorted(report["extra"])[:8]
        print(f"\n  Extra columns in CSV (ignored): {shown}"
              + (" ..." if len(report["extra"]) > 8 else ""))

    if not report["usable"]:
        print(f"""
  WARNING: This CSV does not have enough matching columns.
  The IDS was trained on Ithaca DNP3 Parser CSV files (120s timeout).
  Expected tool: Custom DNP3 Python Parser (Radoglou-Grammatikis et al.)

  Alternatives:
    - Use the matching CSV from the Ithaca dataset folder for this PCAP.
    - Use --pcap mode for packet-level inference (reduced accuracy).
""")
    else:
        print(f"\n  OK: Sufficient columns present. Missing ones filled with 0.")
    print("=" * 60)


# ── CSV inference ─────────────────────────────────────────────────────────────

def run_csv_inference(csv_path, hmm_ensemble, rf_clf, scaler, meta,
                      skip_check=False):
    """
    Run inference on a DNP3 Parser CSV file.
    Missing columns are filled with 0 after a compatibility warning.
    """
    feature_cols    = meta["feature_cols"]
    hmm_score_names = meta["hmm_score_names"]

    if not skip_check:
        report = check_columns(csv_path, feature_cols)
        print_column_report(report, csv_path)
        if not report["usable"]:
            print("  Aborting. Fix column mismatch or use --pcap mode.")
            return pd.DataFrame()

    # Load
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    # Encode direction
    if "firstPacketDIR" in df.columns:
        df["firstPacketDIR_encoded"] = (
            df["firstPacketDIR"].str.strip() == "MASTER"
        ).astype(float)

    # Engineer features where possible
    try:
        df = engineer_features(df)
    except Exception as e:
        print(f"  [WARN] Feature engineering partially failed: {e}")

    # Build feature matrix — fill missing columns with 0
    X_raw = np.zeros((len(df), len(feature_cols)))
    for j, col in enumerate(feature_cols):
        if col in df.columns:
            X_raw[:, j] = df[col].fillna(0).values.astype(float)

    X          = scaler.transform(X_raw)
    print(f"  Computing HMM scores for {len(df):,} flows...", end=" ", flush=True)
    llr_scores = hmm_ensemble.score_all(X)
    print("done.")

    X_combined = np.hstack([X, llr_scores])
    bin_preds  = rf_clf.predict_binary(X_combined)
    mc_preds   = rf_clf.predict_multiclass(X_combined)
    bin_proba  = rf_clf.predict_proba_binary(X_combined)

    result = df.copy()
    result["binary_pred"]  = np.where(bin_preds == 1, "ATTACK", "NORMAL")
    result["attack_pred"]  = mc_preds
    result["attack_proba"] = np.round(bin_proba, 4)
    return result


# ── PCAP inference ────────────────────────────────────────────────────────────

# Sequence feature -> training feature name mapping
PCAP_FEATURE_MAP = {
    "duration_sec":    "duration",
    "ipt_mean":        "FlowIAT_MEAN",
    "ipt_std":         "FlowIAT_STD",
    "ipt_max":         "FlowIAT_MAX",
    "master_pkts":     "pktsFromMASTER",
    "outstation_pkts": "pktsFromSLAVE",
    "master_ratio":    "req_resp_ratio",
    "restart_pkts":    "deviceRestartFragments",
    "disable_pkts":    "corruptConfigFragments",
    "unsolicited_pkts":"deviceTroubleFragments",
    "unique_fc_count": "TotPktsInFlow",
    "window_len":      "TotalFwdPkts",
}


def run_pcap_inference(pcap_path, attack_label, hmm_ensemble, rf_clf,
                       scaler, meta):
    """
    Run inference on a raw PCAP file using packet-level statistics.
    Missing flow-level features are filled with 0.
    """
    feature_cols = meta["feature_cols"]

    print(f"\n  Parsing PCAP: {Path(pcap_path).name}")
    packets = parse_pcap(pcap_path, attack_label=attack_label)
    summarize_packets(packets, label=attack_label)

    if not packets:
        print("  No DNP3 packets found. Check tshark is installed and the file "
              "contains DNP3 traffic on TCP port 20000-20005.")
        return pd.DataFrame()

    sequences = build_sequences(packets)
    if not sequences:
        print("  No sequences built — file may be too short.")
        return pd.DataFrame()

    seq_df = sequences_to_dataframe(sequences)
    print(f"\n  Built {len(seq_df):,} sliding-window sequences.")
    print(f"  Mapping {len(PCAP_FEATURE_MAP)} packet-level features "
          f"to training feature space ({len(feature_cols)} features total).")
    print(f"  Remaining {len(feature_cols) - len(PCAP_FEATURE_MAP)} features "
          f"filled with 0 (use CSV mode for full-feature inference).")

    # Build feature matrix
    X_raw = np.zeros((len(seq_df), len(feature_cols)))
    for seq_col, train_col in PCAP_FEATURE_MAP.items():
        if seq_col in seq_df.columns and train_col in feature_cols:
            j = feature_cols.index(train_col)
            X_raw[:, j] = seq_df[seq_col].fillna(0).values.astype(float)

    # Protocol-semantic indicators from sequence data
    if "most_common_fc" in seq_df.columns:
        is_direct = (seq_df["most_common_fc"] == "DIRECT_OPERATE").astype(float)
        if "is_direct_operate" in feature_cols:
            X_raw[:, feature_cols.index("is_direct_operate")] = is_direct.values

    if "ipt_mean" in seq_df.columns:
        if "high_iat" in feature_cols:
            X_raw[:, feature_cols.index("high_iat")] = (
                seq_df["ipt_mean"] > 3_000_000
            ).astype(float).values
        if "very_high_pkts_sec" in feature_cols:
            X_raw[:, feature_cols.index("very_high_pkts_sec")] = (
                seq_df["ipt_mean"] < 100
            ).astype(float).values

    X          = scaler.transform(X_raw)
    print(f"  Computing HMM scores...", end=" ", flush=True)
    llr_scores = hmm_ensemble.score_all(X)
    print("done.")

    X_combined = np.hstack([X, llr_scores])
    bin_preds  = rf_clf.predict_binary(X_combined)
    mc_preds   = rf_clf.predict_multiclass(X_combined)
    bin_proba  = rf_clf.predict_proba_binary(X_combined)

    result = seq_df.copy()
    result["binary_pred"]  = np.where(bin_preds == 1, "ATTACK", "NORMAL")
    result["attack_pred"]  = mc_preds
    result["attack_proba"] = np.round(bin_proba, 4)
    return result


# ── Summary ───────────────────────────────────────────────────────────────────

def print_inference_summary(result_df, mode):
    n_total  = len(result_df)
    n_attack = int((result_df["binary_pred"] == "ATTACK").sum())
    n_normal = int((result_df["binary_pred"] == "NORMAL").sum())

    print(f"\n{'='*60}")
    print(f"  Inference Summary ({mode} mode)")
    print(f"{'='*60}")
    print(f"  Total flows / windows : {n_total:,}")
    print(f"  Flagged as ATTACK     : {n_attack:,}  ({n_attack/n_total:.1%})")
    print(f"  Classified as NORMAL  : {n_normal:,}  ({n_normal/n_total:.1%})")

    if n_attack > 0:
        print(f"\n  Attack type breakdown:")
        attack_rows = result_df[result_df["binary_pred"] == "ATTACK"]
        for label, cnt in attack_rows["attack_pred"].value_counts().items():
            print(f"    {label:<32} {cnt:>5}  ({cnt/n_attack*100:.1f}%)")

    if mode == "PCAP":
        print(f"\n  NOTE: PCAP mode uses packet-level statistics only.")
        print(f"        For highest accuracy use the corresponding CSV file.")
    print("=" * 60)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="DNP3 Semantic Transition IDS - Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Validate columns before running:
  python inference.py --csv flows.csv --check-columns

  # CSV inference:
  python inference.py --csv flows.csv

  # PCAP inference:
  python inference.py --pcap capture.pcap --label COLD_RESTART

  # Save to custom path:
  python inference.py --csv flows.csv --output predictions.csv
        """,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--csv",  type=str, metavar="PATH",
                       help="DNP3 Parser CSV file (same format as training data).")
    group.add_argument("--pcap", type=str, metavar="PATH",
                       help="Raw PCAP file for Track B inference.")
    parser.add_argument("--label",  type=str, default="UNKNOWN",
                        help="Attack label for PCAP packets (default: UNKNOWN).")
    parser.add_argument("--output", type=str, default=None,
                        help="Output CSV path (default: outputs/results/inference_output.csv).")
    parser.add_argument("--check-columns", action="store_true",
                        help="Check CSV column compatibility and exit (no inference).")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("  DNP3 Semantic Transition IDS - Inference")
    print("=" * 60)

    # Column check only
    if args.check_columns:
        if not args.csv:
            parser.error("--check-columns requires --csv")
        with open(os.path.join(MODEL_DIR, "meta.pkl"), "rb") as f:
            meta = pickle.load(f)
        report = check_columns(args.csv, meta["feature_cols"])
        print_column_report(report, args.csv)
        return

    # Load models
    print("\n  Loading trained models...")
    hmm_ensemble, rf_clf, scaler, meta = load_models(MODEL_DIR)

    # Run inference
    if args.csv:
        print(f"\n  Mode : CSV inference")
        print(f"  Input: {args.csv}")
        result_df = run_csv_inference(
            args.csv, hmm_ensemble, rf_clf, scaler, meta
        )
        mode = "CSV"
    else:
        print(f"\n  Mode : PCAP inference (Track B)")
        print(f"  Input: {args.pcap}")
        result_df = run_pcap_inference(
            args.pcap, args.label, hmm_ensemble, rf_clf, scaler, meta
        )
        mode = "PCAP"

    if result_df.empty:
        print("\n  No predictions produced.")
        return

    print_inference_summary(result_df, mode)

    out_path = args.output or os.path.join(RESULTS_DIR, "inference_output.csv")
    result_df.to_csv(out_path, index=False)
    print(f"\n  Predictions saved => {out_path}")


if __name__ == "__main__":
    main()
