"""
config.py
---------
Central configuration for the Semantic Transition-Based DNP3 IDS.
All file paths, hyperparameters, and constants live here.
Edit this file before running any pipeline script.
"""

import os

# ── Dataset paths ────────────────────────────────────────────────────────────
# Update these to point to your local copies of the Ithaca DNP3 dataset.

DATASET_ROOT = "data"

# Pre-built balanced CSV splits (Custom DNP3 Parser, 120s timeout)
TRAIN_CSV = os.path.join(DATASET_ROOT, "Custom_DNP3_Parser_Training_Balanced.csv")
TEST_CSV  = os.path.join(DATASET_ROOT, "Custom_DNP3_Parser_Testing_Balanced.csv")

# Directory containing raw PCAP files per scenario
# Expected structure: PCAP_ROOT/<scenario_name>/DNP3 PCAP Files/*.pcap
PCAP_ROOT = os.path.join(DATASET_ROOT, "pcaps")

# ── Output paths ─────────────────────────────────────────────────────────────
OUTPUT_DIR        = "outputs"
MODEL_DIR         = os.path.join(OUTPUT_DIR, "models")
RESULTS_DIR       = os.path.join(OUTPUT_DIR, "results")
PACKET_EVENTS_DIR = os.path.join(OUTPUT_DIR, "packet_events")

# ── DNP3 attack scenario labels ───────────────────────────────────────────────
# Must match the Label column values in the CSV files exactly.
ATTACK_LABELS = [
    "COLD_RESTART",
    "WARM_RESTART",
    "DISABLE_UNSOLICITED",
    "INIT_DATA",
    "STOP_APP",
    "DNP3_ENUMERATE",
    "DNP3_INFO",
    "REPLAY",
]

NORMAL_LABEL = "NORMAL"
ALL_LABELS   = [NORMAL_LABEL] + ATTACK_LABELS

# ── PCAP scenario mapping ─────────────────────────────────────────────────────
# Maps each attack label to its PCAP directory name in the dataset.
SCENARIO_DIRS = {
    "COLD_RESTART":         "20200515_DNP3_Cold_Restart_Attack",
    "WARM_RESTART":         "20200515_DNP3_Warm_Restart_Attack",
    "DISABLE_UNSOLICITED":  "20200514_DNP3_Disable_Unsolicited_Messages_Attack",
    "INIT_DATA":            "20200518_DNP3_Initialize_Data_Attack",
    "STOP_APP":             "20200519_DNP3_Stop_Application_Attack",
    "ENUMERATE":            "20200516_DNP3_Enumerate",
    "INFO":                 "20200516_DNP3_Info",
    "REPLAY":               "20200518_DNP3_Replay_Attack",
    "MITM_DOS":             "20200518_DNP3_MITM_DoS",
}

# ── DNP3 TCP ports (forced decode-as in tshark) ───────────────────────────────
DNP3_PORTS = [20000, 20001, 20002, 20003, 20004, 20005]

# ── DNP3 function code mapping (IEEE 1815) ────────────────────────────────────
DNP3_FUNC_CODES = {
    0:   "CONFIRM",
    1:   "READ",
    2:   "WRITE",
    3:   "SELECT",
    4:   "OPERATE",
    5:   "DIRECT_OPERATE",
    6:   "DIRECT_OPERATE_NR",
    7:   "IMMED_FREEZE",
    8:   "IMMED_FREEZE_NR",
    9:   "FREEZE_CLEAR",
    10:  "FREEZE_CLEAR_NR",
    11:  "FREEZE_AT_TIME",
    12:  "FREEZE_AT_TIME_NR",
    13:  "COLD_RESTART",
    14:  "WARM_RESTART",
    15:  "INITIALIZE_DATA",
    16:  "INITIALIZE_APPL",
    17:  "START_APPL",
    18:  "STOP_APPL",
    19:  "SAVE_CONFIG",
    20:  "ENABLE_UNSOLICITED",
    21:  "DISABLE_UNSOLICITED",
    22:  "ASSIGN_CLASS",
    23:  "DELAY_MEASURE",
    24:  "RECORD_CURRENT_TIME",
    25:  "OPEN_FILE",
    26:  "CLOSE_FILE",
    27:  "DELETE_FILE",
    28:  "GET_FILE_INFO",
    29:  "AUTHENTICATE_FILE",
    30:  "ABORT_FILE",
    31:  "ACTIVATE_CONFIG",
    32:  "AUTHENTICATE_REQ",
    33:  "AUTH_REQ_NO_ACK",
    129: "RESPONSE",
    130: "UNSOLICITED_RESPONSE",
    131: "AUTHENTICATE_RESP",
}

# ── Sequence builder hyperparameters ─────────────────────────────────────────
WINDOW_SIZE = 20   # packets per sliding window
STEP_SIZE   = 10   # slide step (overlap = window_size - step_size)
MIN_WINDOW  = 5    # minimum packets required to form a valid window

# ── Track A feature columns ───────────────────────────────────────────────────
# Raw CSV features used directly (behavioral / timing)
TRACK_A_RAW = [
    "pktsFromMASTER",
    "pktsFromSLAVE",
    "FlowIAT_MEAN",
    "FlowIAT_STD",
    "FlowPkts/sec",
    "TotPktsInFlow",
    "duration",
    "TotalFwdPkts",
    "TotalBwdPkts",
    "fwdPkts/sec",
    "bwdPkts/sec",
    "APPflowBytes/sec",
    "mostCommonREQ_FUNC_CODE",
    "mostCommonRESP_FUNC_CODE",
]

# Engineered protocol-semantic indicator features (computed in feature_engineer.py)
TRACK_A_ENGINEERED = [
    "is_direct_operate",
    "is_unsolicited_resp",
    "is_outstation_init",
    "req_resp_ratio",
    "low_pkt_flow",
    "high_iat",
    "very_low_pkts_sec",
    "very_high_pkts_sec",
]

# Top discriminative CSV features for RF second stage
RF_CSV_FEATURES = [
    "frameSrc",
    "destination port",
    "pktsFromMASTER",
    "pktsFromSLAVE",
    "DLfwdHdrLen",
    "APPbwdHdrLen",
    "TRbwdHdrLen",
    "TRfwdHdrLen",
    "DLbwdHdrLen",
    "duration",
    "TotalFwdIAT",
    "DLbwdPktLenSTD",
    "source port",
    "FlowIAT_MAX",
    "APPflowBytes/sec",
    "bwdIAT_MEAN",
    "TotalBwdPkts",
    "bwdIAT_MAX",
    "fwdIAT_MEAN",
    "fwdIAT_MAX",
    "mostCommonREQ_FUNC_CODE",
    "mostCommonRESP_FUNC_CODE",
    "FlowPkts/sec",
    "FlowIAT_MEAN",
] + TRACK_A_ENGINEERED

# ── HMM hyperparameters ───────────────────────────────────────────────────────
HMM_N_COMPONENTS_NORMAL = 4    # hidden states for the normal-class HMM
HMM_N_COMPONENTS_ATTACK = 3    # hidden states for each attack-class HMM
HMM_COVARIANCE_TYPE     = "diag"
HMM_N_ITER              = 300
HMM_MIN_COVAR           = 1e-3
HMM_RANDOM_STATE        = 42

# ── Random Forest hyperparameters ────────────────────────────────────────────
RF_N_ESTIMATORS  = 200
RF_CLASS_WEIGHT  = "balanced"
RF_RANDOM_STATE  = 42
RF_N_JOBS        = -1

# ── Training split ────────────────────────────────────────────────────────────
VALIDATION_SPLIT = 0.25   # fraction of training data used for threshold tuning
RANDOM_STATE     = 42

# ── Threshold tuning ──────────────────────────────────────────────────────────
THRESHOLD_PERCENTILES = list(range(1, 100, 1))  # sweep range for tuning
