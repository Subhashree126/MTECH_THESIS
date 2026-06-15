"""
preprocessing/feature_engineer.py
-----------------------------------
Track A — Feature engineering and preprocessing for DNP3 Parser CSV files.

Loads the pre-built balanced CSV splits from the Ithaca dataset, strips
whitespace from column names, encodes categorical fields, engineers
protocol-semantic binary indicator features, and applies z-score normalization.

All normalization statistics are computed on the training set only and stored
for application to the validation and test sets without data leakage.

Usage:
    from preprocessing.feature_engineer import load_and_prepare

    X_train, X_test, y_train, y_test, scaler = load_and_prepare(
        train_csv="data/Custom_DNP3_Parser_Training_Balanced.csv",
        test_csv ="data/Custom_DNP3_Parser_Testing_Balanced.csv",
    )
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    TRACK_A_RAW,
    TRACK_A_ENGINEERED,
    RF_CSV_FEATURES,
    NORMAL_LABEL,
)


# ── Engineering helpers ───────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add protocol-semantic indicator features to a DNP3 Parser CSV DataFrame.

    These features encode domain knowledge about which flow characteristics
    are associated with specific attack types, compensating for the loss of
    function code information in the CSV aggregation.

    Feature semantics:
        is_direct_operate   — fires on Enumerate/Info attacks (func code 5)
        is_unsolicited_resp — fires on Enumerate/Info (UNSOLICITED_RESPONSE = 130)
        is_outstation_init  — flow initiated by outstation (unusual in normal traffic)
        req_resp_ratio      — master-to-slave packet ratio (high in command injection)
        low_pkt_flow        — very short flows (probe-type traffic in Enumerate/Info)
        high_iat            — unusually long inter-arrival time (Replay: 7.6M µs)
        very_low_pkts_sec   — near-stalled flow (Replay, MITM-DoS)
        very_high_pkts_sec  — burst rate > 1000/sec (Enumerate/Info: 24,000+)

    Args:
        df: DataFrame loaded from a DNP3 Parser CSV file.

    Returns:
        DataFrame with all original columns plus the engineered indicators.
    """
    df = df.copy()

    df["is_direct_operate"]   = (df["mostCommonREQ_FUNC_CODE"] == 5).astype(float)
    df["is_unsolicited_resp"] = (df["mostCommonRESP_FUNC_CODE"] == 130).astype(float)
    df["is_outstation_init"]  = (df["firstPacketDIR"] == "OUTSTATION").astype(float)
    df["req_resp_ratio"]      = df["pktsFromMASTER"] / (df["pktsFromSLAVE"] + 1)
    df["low_pkt_flow"]        = (df["TotPktsInFlow"] <= 5).astype(float)
    df["high_iat"]            = (df["FlowIAT_MEAN"] > 3_000_000).astype(float)
    df["very_low_pkts_sec"]   = (df["FlowPkts/sec"] < 2.0).astype(float)
    df["very_high_pkts_sec"]  = (df["FlowPkts/sec"] > 1000).astype(float)

    return df


# ── Data loading ──────────────────────────────────────────────────────────────

def load_csv(path: str) -> pd.DataFrame:
    """
    Load a DNP3 Parser CSV file and apply basic cleaning.

    Steps:
        1. Strip whitespace from all column names.
        2. Encode firstPacketDIR: MASTER → 1, OUTSTATION → 0.
        3. Fill missing values with 0.

    Args:
        path: Path to the CSV file.

    Returns:
        Cleaned DataFrame.
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    # Encode direction column before engineering features that depend on it
    if "firstPacketDIR" in df.columns:
        df["firstPacketDIR_encoded"] = (
            df["firstPacketDIR"].str.strip() == "MASTER"
        ).astype(float)

    return df


def get_feature_columns(df: pd.DataFrame, feature_list: list[str]) -> list[str]:
    """Return only the columns from feature_list that actually exist in df."""
    return [f for f in feature_list if f in df.columns]


# ── Main preparation pipeline ─────────────────────────────────────────────────

def load_and_prepare(
    train_csv:    str,
    test_csv:     str,
    feature_cols: list[str] | None = None,
    label_col:    str = "Label",
    normal_label: str = NORMAL_LABEL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
           pd.Series, pd.Series, StandardScaler, list[str]]:
    """
    Full preprocessing pipeline for the balanced Ithaca DNP3 CSV splits.

    Steps:
        1. Load and clean both CSVs.
        2. Engineer protocol-semantic indicator features.
        3. Select feature columns (defaults to RF_CSV_FEATURES from config).
        4. Fill missing values with 0.
        5. Fit StandardScaler on training data; transform both splits.

    Args:
        train_csv:    Path to the balanced training CSV.
        test_csv:     Path to the balanced testing CSV.
        feature_cols: Feature columns to use. Defaults to RF_CSV_FEATURES.
        label_col:    Column name containing class labels.
        normal_label: String value for the normal class.

    Returns:
        X_train      : np.ndarray, shape (n_train, n_features)
        X_test       : np.ndarray, shape (n_test,  n_features)
        y_train_bin  : np.ndarray, binary labels (0=normal, 1=attack), train
        y_test_bin   : np.ndarray, binary labels, test
        y_train_mc   : pd.Series,  multi-class string labels, train
        y_test_mc    : pd.Series,  multi-class string labels, test
        scaler       : fitted StandardScaler (save for inference)
        feature_cols : list of feature column names actually used
    """
    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"  Loading training CSV : {train_csv}")
    train_df = load_csv(train_csv)
    print(f"  Loading test CSV     : {test_csv}")
    test_df  = load_csv(test_csv)

    # ── Engineer features ─────────────────────────────────────────────────────
    train_df = engineer_features(train_df)
    test_df  = engineer_features(test_df)

    # ── Select features ───────────────────────────────────────────────────────
    if feature_cols is None:
        feature_cols = RF_CSV_FEATURES

    train_avail = get_feature_columns(train_df, feature_cols)
    test_avail  = get_feature_columns(test_df,  feature_cols)
    cols_used   = sorted(set(train_avail) & set(test_avail))

    if len(cols_used) < len(feature_cols):
        missing = set(feature_cols) - set(cols_used)
        print(f"  [WARN] {len(missing)} features not found in both splits: "
              f"{sorted(missing)[:5]}{'...' if len(missing) > 5 else ''}")

    # ── Extract X and y ───────────────────────────────────────────────────────
    X_train_raw = train_df[cols_used].fillna(0).values.astype(float)
    X_test_raw  = test_df[cols_used].fillna(0).values.astype(float)

    y_train_mc  = train_df[label_col]
    y_test_mc   = test_df[label_col]

    y_train_bin = (y_train_mc != normal_label).astype(int).values
    y_test_bin  = (y_test_mc  != normal_label).astype(int).values

    # ── Normalize ─────────────────────────────────────────────────────────────
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test  = scaler.transform(X_test_raw)

    print(f"\n  Train : {X_train.shape[0]:,} flows, "
          f"{y_train_bin.sum():,} attacks, "
          f"{(y_train_bin == 0).sum():,} normal")
    print(f"  Test  : {X_test.shape[0]:,} flows, "
          f"{y_test_bin.sum():,} attacks, "
          f"{(y_test_bin == 0).sum():,} normal")
    print(f"  Features used : {len(cols_used)}")

    return (X_train, X_test,
            y_train_bin, y_test_bin,
            y_train_mc, y_test_mc,
            scaler, cols_used)


def prepare_single_df(
    df:           pd.DataFrame,
    feature_cols: list[str],
    scaler:       StandardScaler,
) -> np.ndarray:
    """
    Apply the same preprocessing pipeline to a new DataFrame at inference time.

    Uses a pre-fitted scaler — does NOT refit.

    Args:
        df:           Raw DataFrame (must have the same columns as training data).
        feature_cols: Feature columns used during training.
        scaler:       Fitted StandardScaler from load_and_prepare().

    Returns:
        Normalized feature matrix, shape (n_rows, n_features).
    """
    df = load_csv.__wrapped__(df) if hasattr(load_csv, "__wrapped__") else df.copy()
    df.columns = df.columns.str.strip()

    if "firstPacketDIR" in df.columns:
        df["firstPacketDIR_encoded"] = (
            df["firstPacketDIR"].str.strip() == "MASTER"
        ).astype(float)

    df = engineer_features(df)

    avail = [f for f in feature_cols if f in df.columns]
    X_raw = df[avail].fillna(0).values.astype(float)

    return scaler.transform(X_raw)
