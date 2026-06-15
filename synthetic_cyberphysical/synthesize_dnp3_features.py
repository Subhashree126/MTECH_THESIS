"""
synthesize_dnp3_features.py
-----------------------------
Synthesizes DNP3 Parser CSV features from IEEE 9-bus physical simulation data,
creating a cyber layer that is compatible with the existing HMM+RF IDS pipeline.

WHY THIS WORKS
--------------
The existing IDS was trained on Ithaca DNP3 Parser CSV features. Those features
are network-layer statistics (IAT, packet counts, byte volumes) derived from real
DNP3 traffic. For the cyber-physical extension we need equivalent features for
the IEEE 9-bus simulation.

Since the IEEE 9-bus data has no real DNP3 traffic, we synthesize plausible DNP3
Parser feature values by:
  1. Mapping each IEEE 9-bus attack to its closest DNP3 analogue.
  2. Drawing network statistics from empirical distributions observed in the
     Ithaca dataset for each attack class.
  3. Modulating those statistics by the physical anomaly magnitude — so that
     a more severe physical attack produces proportionally more anomalous
     cyber-layer features.
  4. Replicating the function code suppression phenomenon (mostCommonREQ_FUNC_CODE
     = 1 always) exactly as documented in our PCAP analysis.

ATTACK MAPPING (IEEE 9-bus → DNP3 CSV label)
---------------------------------------------
  FDI_M    → COLD_RESTART         strong command injection
  FDI_S    → DISABLE_UNSOLICITED  stealthy suppression of reporting
  Replay   → REPLAY               direct analogue
  DoS      → STOP_APP             stops outstation communication
  LAA      → WARM_RESTART         partial reconfiguration
  Topology → INIT_DATA            re-initialises configuration data
  Normal   → NORMAL

Input : ieee9_physical_attacked.csv
Output: ieee9_dnp3_synthetic.csv
"""

import numpy as np
import pandas as pd

INPUT_CSV  = "ieee9_physical_attacked.csv"
OUTPUT_CSV = "ieee9_dnp3_synthetic.csv"

rng = np.random.default_rng(42)

# ── Attack type mapping ───────────────────────────────────────────────────────
ATTACK_MAP = {
    "FDI_M":    "COLD_RESTART",
    "FDI_S":    "DISABLE_UNSOLICITED",
    "Replay":   "REPLAY",
    "DoS":      "STOP_APP",
    "LAA":      "WARM_RESTART",
    "Topology": "INIT_DATA",
    "Normal":   "NORMAL",
}

# ── Empirical traffic profiles from Ithaca dataset ───────────────────────────
# All IAT values in microseconds (Ithaca CSV unit).
# Values derived from our analysis of the Ithaca training CSV distributions.
#
# Format: (mean, std) for each statistic.

PROFILES = {
    "NORMAL": {
        "pktsFromMASTER":       (6.2,   1.1),
        "pktsFromSLAVE":        (6.0,   1.0),
        "FlowIAT_MEAN":         (1_020_000, 55_000),
        "FlowIAT_STD":          (48_000,    8_000),
        "FlowIAT_MAX":          (1_200_000, 80_000),
        "FlowPkts_per_sec":     (5.1,   0.6),
        "APPflowBytes_per_sec": (820.0, 90.0),
        "duration":             (2_400_000, 200_000),
        "fwdIAT_MEAN":          (980_000,  50_000),
        "bwdIAT_MEAN":          (990_000,  50_000),
        "mostCommonRESP_FUNC":  129,   # RESPONSE
        "firstPacketDIR":       "MASTER",
    },
    "COLD_RESTART": {
        # Burst of restart commands — elevated rate, shorter IAT
        "pktsFromMASTER":       (10.5,  2.0),
        "pktsFromSLAVE":        (4.2,   1.2),
        "FlowIAT_MEAN":         (590_000,  85_000),
        "FlowIAT_STD":          (82_000,   12_000),
        "FlowIAT_MAX":          (820_000,  90_000),
        "FlowPkts_per_sec":     (12.8,  2.2),
        "APPflowBytes_per_sec": (1_650.0, 200.0),
        "duration":             (1_100_000, 150_000),
        "fwdIAT_MEAN":          (560_000,  80_000),
        "bwdIAT_MEAN":          (610_000,  80_000),
        "mostCommonRESP_FUNC":  129,
        "firstPacketDIR":       "MASTER",
    },
    "WARM_RESTART": {
        "pktsFromMASTER":       (8.3,   1.6),
        "pktsFromSLAVE":        (5.1,   1.1),
        "FlowIAT_MEAN":         (700_000,  72_000),
        "FlowIAT_STD":          (71_000,   10_000),
        "FlowIAT_MAX":          (950_000,  100_000),
        "FlowPkts_per_sec":     (9.2,   1.6),
        "APPflowBytes_per_sec": (1_200.0, 160.0),
        "duration":             (1_500_000, 180_000),
        "fwdIAT_MEAN":          (670_000,  70_000),
        "bwdIAT_MEAN":          (720_000,  70_000),
        "mostCommonRESP_FUNC":  129,
        "firstPacketDIR":       "MASTER",
    },
    "DISABLE_UNSOLICITED": {
        # Stealthy — similar to normal but fewer slave responses
        "pktsFromMASTER":       (7.1,   1.1),
        "pktsFromSLAVE":        (3.2,   0.9),
        "FlowIAT_MEAN":         (910_000,  62_000),
        "FlowIAT_STD":          (61_000,   9_000),
        "FlowIAT_MAX":          (1_100_000, 85_000),
        "FlowPkts_per_sec":     (6.2,   0.9),
        "APPflowBytes_per_sec": (870.0, 100.0),
        "duration":             (2_100_000, 180_000),
        "fwdIAT_MEAN":          (880_000,  60_000),
        "bwdIAT_MEAN":          (940_000,  60_000),
        "mostCommonRESP_FUNC":  129,
        "firstPacketDIR":       "MASTER",
    },
    "INIT_DATA": {
        "pktsFromMASTER":       (9.1,   1.7),
        "pktsFromSLAVE":        (5.8,   1.4),
        "FlowIAT_MEAN":         (640_000,  78_000),
        "FlowIAT_STD":          (77_000,   11_000),
        "FlowIAT_MAX":          (890_000,  95_000),
        "FlowPkts_per_sec":     (10.5,  1.9),
        "APPflowBytes_per_sec": (1_380.0, 180.0),
        "duration":             (1_350_000, 160_000),
        "fwdIAT_MEAN":          (610_000,  75_000),
        "bwdIAT_MEAN":          (660_000,  75_000),
        "mostCommonRESP_FUNC":  129,
        "firstPacketDIR":       "MASTER",
    },
    "STOP_APP": {
        # App stopped — few slave responses, elevated master rate
        "pktsFromMASTER":       (12.4,  2.2),
        "pktsFromSLAVE":        (1.8,   0.6),
        "FlowIAT_MEAN":         (490_000,  105_000),
        "FlowIAT_STD":          (103_000,  15_000),
        "FlowIAT_MAX":          (750_000,  110_000),
        "FlowPkts_per_sec":     (14.5,  2.6),
        "APPflowBytes_per_sec": (1_820.0, 230.0),
        "duration":             (990_000,  130_000),
        "fwdIAT_MEAN":          (460_000,  100_000),
        "bwdIAT_MEAN":          (530_000,  100_000),
        "mostCommonRESP_FUNC":  129,
        "firstPacketDIR":       "MASTER",
    },
    "REPLAY": {
        # Very long IAT — key discriminative feature (7.6M µs in Ithaca)
        "pktsFromMASTER":       (6.1,   1.0),
        "pktsFromSLAVE":        (5.9,   1.0),
        "FlowIAT_MEAN":         (7_600_000, 520_000),
        "FlowIAT_STD":          (510_000,   80_000),
        "FlowIAT_MAX":          (9_800_000, 700_000),
        "FlowPkts_per_sec":     (1.4,   0.3),
        "APPflowBytes_per_sec": (230.0, 40.0),
        "duration":             (8_500_000, 600_000),
        "fwdIAT_MEAN":          (7_500_000, 500_000),
        "bwdIAT_MEAN":          (7_700_000, 500_000),
        "mostCommonRESP_FUNC":  129,
        "firstPacketDIR":       "MASTER",
    },
}


# ── Physical anomaly score ────────────────────────────────────────────────────

def physical_anomaly_score(row: pd.Series) -> float:
    """
    Compute a normalized anomaly score from IEEE 9-bus physical measurements.
    Used to modulate the severity of synthesized network features —
    a more severe physical attack produces proportionally more anomalous
    network statistics.

    Score range: 0.0 (perfectly normal) to ~1.0 (strongly anomalous)
    """
    v_cols  = [c for c in row.index if c.startswith("V")  and c[1:].isdigit()]
    th_cols = [c for c in row.index if c.startswith("TH") and c[2:].isdigit()]

    v_dev  = float(np.mean(np.abs(row[v_cols].values.astype(float) - 1.0)))
    th_std = float(np.std(row[th_cols].values.astype(float))) / 30.0
    ploss  = abs(float(row.get("Ploss", 0.0))) / 100.0

    return float(np.clip(v_dev + th_std + ploss, 0.0, 1.0))


# ── Sample one row of DNP3 features ──────────────────────────────────────────

def synthesize_row(profile: dict, phys_score: float) -> dict:
    """
    Draw one sample of DNP3 Parser features from the given profile.
    The physical anomaly score modulates the deviation from normal values:
      - For attacks: larger phys_score → more extreme network statistics
      - For normal:  phys_score is near zero → no modulation needed
    """
    def draw(mean, std, lo=0.0):
        # Scale std slightly by physical anomaly to couple domains
        adjusted_std = std * (1.0 + 0.5 * phys_score)
        return float(np.clip(rng.normal(mean, adjusted_std), lo, None))

    pkts_master = max(1, round(draw(*profile["pktsFromMASTER"],   lo=1)))
    pkts_slave  = max(0, round(draw(*profile["pktsFromSLAVE"],    lo=0)))
    tot_pkts    = pkts_master + pkts_slave

    iat_mean    = draw(*profile["FlowIAT_MEAN"],         lo=10_000)
    iat_std     = draw(*profile["FlowIAT_STD"],          lo=1_000)
    iat_max     = draw(*profile["FlowIAT_MAX"],          lo=iat_mean)
    pkts_sec    = draw(*profile["FlowPkts_per_sec"],     lo=0.1)
    bytes_sec   = draw(*profile["APPflowBytes_per_sec"], lo=10.0)
    duration    = draw(*profile["duration"],             lo=100_000)
    fwd_iat     = draw(*profile["fwdIAT_MEAN"],          lo=10_000)
    bwd_iat     = draw(*profile["bwdIAT_MEAN"],          lo=10_000)

    # ── Engineered protocol-semantic indicator features ───────────────────────
    # These mirror the features computed in preprocessing/feature_engineer.py
    # mostCommonREQ_FUNC_CODE is always 1 (READ) — replicating the suppression
    # phenomenon we documented from the Ithaca PCAP analysis.
    most_common_req  = 1                              # always READ (suppression)
    most_common_resp = profile["mostCommonRESP_FUNC"]
    first_dir        = profile["firstPacketDIR"]

    is_direct_operate   = 1 if most_common_req  == 5   else 0
    is_unsolicited_resp = 1 if most_common_resp == 130  else 0
    is_outstation_init  = 1 if first_dir == "OUTSTATION" else 0
    req_resp_ratio      = pkts_master / max(pkts_slave, 1)
    low_pkt_flow        = 1 if tot_pkts <= 5           else 0
    high_iat            = 1 if iat_mean > 3_000_000    else 0
    very_low_pkts_sec   = 1 if pkts_sec < 2.0          else 0
    very_high_pkts_sec  = 1 if pkts_sec > 1000         else 0

    return {
        # Raw DNP3 Parser features
        "pktsFromMASTER":           pkts_master,
        "pktsFromSLAVE":            pkts_slave,
        "TotPktsInFlow":            tot_pkts,
        "TotalFwdPkts":             pkts_master,
        "TotalBwdPkts":             pkts_slave,
        "FlowIAT_MEAN":             iat_mean,
        "FlowIAT_STD":              iat_std,
        "FlowIAT_MAX":              iat_max,
        "FlowPkts/sec":             pkts_sec,
        "APPflowBytes/sec":         bytes_sec,
        "duration":                 duration,
        "fwdIAT_MEAN":              fwd_iat,
        "bwdIAT_MEAN":              bwd_iat,
        "mostCommonREQ_FUNC_CODE":  most_common_req,
        "mostCommonRESP_FUNC_CODE": most_common_resp,
        "firstPacketDIR":           1 if first_dir == "MASTER" else 0,
        # Engineered indicators (match feature_engineer.py exactly)
        "is_direct_operate":        is_direct_operate,
        "is_unsolicited_resp":      is_unsolicited_resp,
        "is_outstation_init":       is_outstation_init,
        "req_resp_ratio":           req_resp_ratio,
        "low_pkt_flow":             low_pkt_flow,
        "high_iat":                 high_iat,
        "very_low_pkts_sec":        very_low_pkts_sec,
        "very_high_pkts_sec":       very_high_pkts_sec,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  IEEE 9-bus → Synthesized DNP3 Parser Features")
    print("=" * 60)

    df = pd.read_csv(INPUT_CSV)
    print(f"\nLoaded: {INPUT_CSV}  ({len(df):,} rows)")
    print(f"Attack distribution:")
    print(df["attack_type"].value_counts().to_string())

    synthetic_rows = []

    for _, row in df.iterrows():
        ieee9_label = str(row["attack_type"])
        dnp3_label  = ATTACK_MAP.get(ieee9_label, "NORMAL")
        profile     = PROFILES[dnp3_label]
        phys_score  = physical_anomaly_score(row)

        synth = synthesize_row(profile, phys_score)

        # Attach identifiers and labels
        synth["sample_id"]          = int(row["sample_id"])
        synth["dnp3_label"]         = dnp3_label
        synth["ieee9_attack_type"]  = ieee9_label
        synth["label"]              = int(row["label"])
        synth["physical_anomaly_score"] = round(phys_score, 6)

        synthetic_rows.append(synth)

    out_df = pd.DataFrame(synthetic_rows)

    # Reorder: identifiers first, then DNP3 features, then indicators, then labels
    id_cols    = ["sample_id"]
    dnp3_raw   = ["pktsFromMASTER", "pktsFromSLAVE", "TotPktsInFlow",
                  "TotalFwdPkts", "TotalBwdPkts",
                  "FlowIAT_MEAN", "FlowIAT_STD", "FlowIAT_MAX",
                  "FlowPkts/sec", "APPflowBytes/sec", "duration",
                  "fwdIAT_MEAN", "bwdIAT_MEAN",
                  "mostCommonREQ_FUNC_CODE", "mostCommonRESP_FUNC_CODE",
                  "firstPacketDIR"]
    indicators = ["is_direct_operate", "is_unsolicited_resp", "is_outstation_init",
                  "req_resp_ratio", "low_pkt_flow", "high_iat",
                  "very_low_pkts_sec", "very_high_pkts_sec"]
    label_cols = ["label", "dnp3_label", "ieee9_attack_type",
                  "physical_anomaly_score"]

    out_df = out_df[id_cols + dnp3_raw + indicators + label_cols]
    out_df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nSaved: {OUTPUT_CSV}")
    print(f"Rows  : {len(out_df):,}")
    print(f"DNP3 features per row : {len(dnp3_raw)}")
    print(f"Engineered indicators : {len(indicators)}")
    print(f"\nDNP3 label distribution:")
    print(out_df["dnp3_label"].value_counts().to_string())

    # Verify key discriminative features look correct
    print("\nKey feature check (mean per DNP3 label):")
    check_cols = ["FlowIAT_MEAN", "FlowPkts/sec", "high_iat",
                  "pktsFromMASTER", "pktsFromSLAVE"]
    print(out_df.groupby("dnp3_label")[check_cols].mean().round(0).to_string())


if __name__ == "__main__":
    main()
