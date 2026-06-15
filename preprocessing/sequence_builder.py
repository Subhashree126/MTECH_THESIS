"""
preprocessing/sequence_builder.py
-----------------------------------
Track B — Sliding-window sequence construction from the packet event stream.

Transforms the sorted list of DNP3 packet dicts (from pcap_parser.py) into
fixed-length observation windows. Each window encodes:
  - The function code sequence (the HMM observation)
  - Timing statistics (inter-packet time mean, std, max)
  - Role distribution (master vs outstation fraction)
  - Attack indicator counts (restart, disable, stop packets)
  - Majority-vote label

Usage:
    from preprocessing.sequence_builder import build_sequences, sequences_to_dataframe

    seqs = build_sequences(packets, window_size=20, step_size=10)
    df   = sequences_to_dataframe(seqs)
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import WINDOW_SIZE, STEP_SIZE, MIN_WINDOW


# ── Attack indicator function code sets ──────────────────────────────────────

RESTART_CODES = {"COLD_RESTART", "WARM_RESTART", "INITIALIZE_DATA"}
DISABLE_CODES = {"DISABLE_UNSOLICITED", "ENABLE_UNSOLICITED"}
STOP_CODES    = {"STOP_APPL"}


# ── Public API ────────────────────────────────────────────────────────────────

def build_sequences(
    packets: list[dict],
    window_size: int = WINDOW_SIZE,
    step_size:   int = STEP_SIZE,
    min_window:  int = MIN_WINDOW,
) -> list[dict]:
    """
    Build sliding-window sequences from a sorted packet event stream.

    Each window of `window_size` packets, sliding by `step_size`, produces one
    sequence observation. Windows shorter than `min_window` are discarded.

    Args:
        packets:     Sorted list of packet dicts from pcap_parser.parse_pcap.
        window_size: Number of packets per window.
        step_size:   Slide step (overlap = window_size - step_size).
        min_window:  Minimum packets to form a valid window.

    Returns:
        List of sequence dicts, each representing one window.
    """
    if len(packets) < min_window:
        return []

    sequences = []
    n = len(packets)

    for start in range(0, n - min_window + 1, step_size):
        end    = min(start + window_size, n)
        window = packets[start:end]

        if len(window) < min_window:
            break

        # ── Core sequence: function code names (the HMM observation) ─────────
        func_seq = [p["func_name"] for p in window]

        # ── Timing features ───────────────────────────────────────────────────
        ts_vals = [p["timestamp"] for p in window if p["timestamp"] > 0]
        duration = (max(ts_vals) - min(ts_vals)) if len(ts_vals) > 1 else 0.0

        if len(ts_vals) > 1:
            ipts     = [ts_vals[i+1] - ts_vals[i] for i in range(len(ts_vals) - 1)]
            ipt_mean = float(np.mean(ipts))
            ipt_std  = float(np.std(ipts))
            ipt_max  = float(np.max(ipts))
        else:
            ipt_mean = ipt_std = ipt_max = 0.0

        # ── Role distribution ─────────────────────────────────────────────────
        roles         = Counter(p["role"] for p in window)
        master_pkts   = roles.get("MASTER", 0)
        outstation_pkts = roles.get("OUTSTATION", 0)

        # ── Function code statistics ──────────────────────────────────────────
        fc_counts     = Counter(p["func_name"] for p in window)
        unique_fcs    = len(fc_counts)
        most_common_fc = fc_counts.most_common(1)[0][0]

        # ── Protocol attack indicators (semantic signals) ─────────────────────
        restart_pkts  = sum(1 for p in window if p["func_name"] in RESTART_CODES)
        disable_pkts  = sum(1 for p in window if p["func_name"] in DISABLE_CODES)
        stop_pkts     = sum(1 for p in window if p["func_name"] in STOP_CODES)
        unsolicited   = sum(1 for p in window if p.get("is_unsolicited"))

        # ── Label: majority vote across window ────────────────────────────────
        label_counts = Counter(p["attack_label"] for p in window)
        window_label = label_counts.most_common(1)[0][0]

        sequences.append({
            # Identity
            "seq_id":           len(sequences),
            "start_idx":        start,
            "end_idx":          end - 1,
            "window_len":       len(window),
            "source_file":      window[0]["source_file"],
            # Track B — function code sequence (core HMM input)
            "func_sequence":    func_seq,            # list[str], not saved to CSV
            "func_seq_str":     "→".join(func_seq),  # human-readable string
            "most_common_fc":   most_common_fc,
            "unique_fc_count":  unique_fcs,
            # Timing
            "ts_start":         ts_vals[0] if ts_vals else 0.0,
            "ts_end":           ts_vals[-1] if ts_vals else 0.0,
            "duration_sec":     duration,
            "ipt_mean":         ipt_mean,
            "ipt_std":          ipt_std,
            "ipt_max":          ipt_max,
            # Role
            "master_pkts":      master_pkts,
            "outstation_pkts":  outstation_pkts,
            "master_ratio":     master_pkts / len(window),
            # Protocol attack indicators
            "restart_pkts":     restart_pkts,
            "disable_pkts":     disable_pkts,
            "stop_pkts":        stop_pkts,
            "unsolicited_pkts": unsolicited,
            # Label
            "label":            window_label,
        })

    return sequences


def sequences_to_dataframe(sequences: list[dict]) -> pd.DataFrame:
    """
    Convert a list of sequence dicts to a pandas DataFrame.
    The 'func_sequence' list column is dropped (use 'func_seq_str' for the
    human-readable form or reconstruct from 'func_seq_str'.split('→')).

    Args:
        sequences: Output of build_sequences().

    Returns:
        DataFrame with one row per sequence window.
    """
    if not sequences:
        return pd.DataFrame()

    rows = []
    for s in sequences:
        row = {k: v for k, v in s.items() if k != "func_sequence"}
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_sequences(sequences: list[dict]) -> None:
    """Print a human-readable summary of built sequences."""
    if not sequences:
        print("  No sequences built.")
        return

    labels      = Counter(s["label"]        for s in sequences)
    fc_patterns = Counter(s["func_seq_str"] for s in sequences)

    print(f"\n{'='*55}")
    print(f"  Total sequences : {len(sequences):,}")
    print(f"  Window size     : {sequences[0]['window_len']} packets")

    print(f"\n  Label distribution:")
    for label, count in labels.most_common():
        print(f"    {label:<35} {count:>6,}")

    print(f"\n  Top 10 most common function code patterns:")
    for pattern, count in fc_patterns.most_common(10):
        print(f"    [{count:>4}x] {pattern[:65]}")

    print(f"{'='*55}\n")
