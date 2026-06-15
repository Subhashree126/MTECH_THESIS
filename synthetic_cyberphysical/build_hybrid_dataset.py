"""
build_hybrid_dataset.py
------------------------
Merges IEEE 9-bus physical measurements with synthesized DNP3 Parser features
into a single hybrid dataset ready for the dual-HMM + RF IDS pipeline.

Input : ieee9_physical_attacked.csv   (from attack_data.m)
        ieee9_dnp3_synthetic.csv      (from synthesize_dnp3_features.py)
Output: ieee9_hybrid_dataset.csv

Final dataset structure:
  Physical features  (33) : V1-V9, TH1-TH9, Pf1-Pf9, Pg1-Pg3,
                             Pd_total, Pg_total, Ploss
  DNP3 cyber features (16): pktsFromMASTER, pktsFromSLAVE, TotPktsInFlow,
                             TotalFwdPkts, TotalBwdPkts, FlowIAT_MEAN,
                             FlowIAT_STD, FlowIAT_MAX, FlowPkts/sec,
                             APPflowBytes/sec, duration, fwdIAT_MEAN,
                             bwdIAT_MEAN, mostCommonREQ_FUNC_CODE,
                             mostCommonRESP_FUNC_CODE, firstPacketDIR
  Engineered indicators(8): is_direct_operate, is_unsolicited_resp,
                             is_outstation_init, req_resp_ratio,
                             low_pkt_flow, high_iat,
                             very_low_pkts_sec, very_high_pkts_sec
  Extra physical score (1): physical_anomaly_score
  Labels               (2): label (0/1), dnp3_label (string)
"""

import pandas as pd

PHYSICAL_CSV  = "ieee9_physical_attacked.csv"
SYNTHETIC_CSV = "ieee9_dnp3_synthetic.csv"
OUTPUT_CSV    = "ieee9_hybrid_dataset.csv"

# Columns to drop from physical CSV before merging
# (label and attack_type come from synthetic CSV with DNP3 label names)
PHYSICAL_DROP = ["label", "attack_type"]

# Physical feature columns
PHYSICAL_FEATURES = (
    [f"V{i}"  for i in range(1, 10)] +
    [f"TH{i}" for i in range(1, 10)] +
    [f"Pf{i}" for i in range(1, 10)] +
    [f"Pg{i}" for i in range(1, 4)]  +
    ["Pd_total", "Pg_total", "Ploss"]
)

# DNP3 cyber features from synthesize_dnp3_features.py
DNP3_FEATURES = [
    "pktsFromMASTER", "pktsFromSLAVE", "TotPktsInFlow",
    "TotalFwdPkts", "TotalBwdPkts",
    "FlowIAT_MEAN", "FlowIAT_STD", "FlowIAT_MAX",
    "FlowPkts/sec", "APPflowBytes/sec", "duration",
    "fwdIAT_MEAN", "bwdIAT_MEAN",
    "mostCommonREQ_FUNC_CODE", "mostCommonRESP_FUNC_CODE", "firstPacketDIR",
]

INDICATOR_FEATURES = [
    "is_direct_operate", "is_unsolicited_resp", "is_outstation_init",
    "req_resp_ratio", "low_pkt_flow", "high_iat",
    "very_low_pkts_sec", "very_high_pkts_sec",
]


def main():
    print("=" * 60)
    print("  Building Hybrid Cyber-Physical Dataset")
    print("=" * 60)

    # ── Load ──────────────────────────────────────────────────────────────────
    physical  = pd.read_csv(PHYSICAL_CSV)
    synthetic = pd.read_csv(SYNTHETIC_CSV)

    print(f"\nPhysical  : {physical.shape[0]:,} rows × {physical.shape[1]} cols")
    print(f"Synthetic : {synthetic.shape[0]:,} rows × {synthetic.shape[1]} cols")

    # ── Drop redundant columns from physical before merging ───────────────────
    physical = physical.drop(
        columns=[c for c in PHYSICAL_DROP if c in physical.columns]
    )

    # ── Merge on sample_id ────────────────────────────────────────────────────
    hybrid = pd.merge(physical, synthetic, on="sample_id", how="inner")
    hybrid = hybrid.drop_duplicates(subset=["sample_id"]).reset_index(drop=True)

    # ── Validate no missing values ────────────────────────────────────────────
    n_missing = hybrid.isnull().sum().sum()
    if n_missing > 0:
        print(f"\n[WARN] {n_missing} missing values found — filling with 0.")
        hybrid = hybrid.fillna(0)

    # ── Select and order final columns ────────────────────────────────────────
    avail_phys  = [c for c in PHYSICAL_FEATURES  if c in hybrid.columns]
    avail_dnp3  = [c for c in DNP3_FEATURES      if c in hybrid.columns]
    avail_inds  = [c for c in INDICATOR_FEATURES if c in hybrid.columns]

    final_cols = (
        ["sample_id", "timestamp"]
        + avail_phys
        + avail_dnp3
        + avail_inds
        + ["physical_anomaly_score"]
        + ["label", "dnp3_label", "ieee9_attack_type"]
    )
    final_cols = [c for c in final_cols if c in hybrid.columns]
    hybrid     = hybrid[final_cols]

    # ── Summary ───────────────────────────────────────────────────────────────
    total = len(hybrid)
    n_atk = (hybrid["label"] == 1).sum()

    print(f"\nFeature breakdown:")
    print(f"  Physical features  : {len(avail_phys)}")
    print(f"  DNP3 cyber features: {len(avail_dnp3)}")
    print(f"  Engineered inds    : {len(avail_inds)}")
    print(f"  Total features     : {len(avail_phys)+len(avail_dnp3)+len(avail_inds)+1}")
    print(f"\nClass distribution:")
    print(hybrid["dnp3_label"].value_counts().to_string())
    print(f"\nTotal samples : {total:,}")
    print(f"Attack        : {n_atk:,}  ({100*n_atk/total:.1f}%)")
    print(f"Normal        : {total-n_atk:,}  ({100*(total-n_atk)/total:.1f}%)")

    # ── Save ──────────────────────────────────────────────────────────────────
    hybrid.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved : {OUTPUT_CSV}")
    print(f"Shape : {hybrid.shape}")


if __name__ == "__main__":
    main()
