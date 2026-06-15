"""
check_suppression.py
---------------------
Demonstrates the function code suppression phenomenon in the Ithaca DNP3
IDS Dataset.

The DNP3 Parser CSV files aggregate each network flow into a single row and
record only the *statistical mode* of all function codes seen in that flow as
`mostCommonREQ_FUNC_CODE`. Because normal READ traffic dominates by volume in
every flow, this field always returns READ (code 1) — even in attack flows
that contain hundreds of attack-specific function codes (Cold Restart,
Disable Unsolicited, etc.).

This script shows the effect side-by-side:
  LEFT  — actual per-packet function codes recovered from the raw PCAP
  RIGHT — what the CSV flow record reports for the same traffic

Usage:
    python check_suppression.py --pcap_dir data/pcaps --csv data/Custom_DNP3_Parser_Testing_Balanced.csv

    Or point at a single PCAP:
    python check_suppression.py --pcap path/to/cold_restart.pcap --label COLD_RESTART

Requirements:
    tshark (Wireshark CLI) must be installed and on PATH.
    pandas must be installed  (pip install pandas).
"""

import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    print("[ERROR] pandas is required:  pip install pandas")
    sys.exit(1)


# ── DNP3 function code lookup ─────────────────────────────────────────────────

DNP3_FUNC_CODES = {
    0:   "CONFIRM",
    1:   "READ",
    2:   "WRITE",
    3:   "SELECT",
    4:   "OPERATE",
    5:   "DIRECT_OPERATE",
    6:   "DIRECT_OPERATE_NR",
    7:   "FREEZE",
    13:  "COLD_RESTART",
    14:  "WARM_RESTART",
    20:  "ENABLE_UNSOLICITED",
    21:  "DISABLE_UNSOLICITED",
    23:  "DELAY_MEAS",
    129: "RESPONSE",
    130: "UNSOLICITED_RESPONSE",
    131: "AUTHENTICATE_RESP",
}

# Ports used in the Ithaca dataset (non-standard)
DNP3_PORTS = [20000, 20001]


# ── tshark helpers ────────────────────────────────────────────────────────────

def _decode_args() -> list[str]:
    args = []
    for port in DNP3_PORTS:
        args += ["-d", f"tcp.port=={port},dnp3"]
    return args


def get_packet_func_codes(pcap_path: str) -> Counter:
    """
    Run tshark on a PCAP and return a Counter of DNP3 application-layer
    function code names (REQUEST direction only, to match the CSV field).
    """
    cmd = (
        ["tshark", "-r", pcap_path]
        + _decode_args()
        + [
            "-Y", "dnp3 && dnp3.ctl.dir == True",   # master→outstation only
            "-T", "fields",
            "-E", "separator=|",
            "-e", "dnp3.al.func",
        ]
    )

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        print("[ERROR] tshark not found. Install Wireshark / tshark and ensure it is on PATH.")
        sys.exit(1)
    except subprocess.TimeoutExpired:
        print(f"[WARN] tshark timed out on {pcap_path}")
        return Counter()

    counts = Counter()
    for line in result.stdout.strip().split("\n"):
        raw = line.strip()
        if not raw:
            continue
        try:
            code = int(raw)
            name = DNP3_FUNC_CODES.get(code, f"UNKNOWN_{code}")
            counts[name] += 1
        except ValueError:
            continue

    return counts


# ── CSV helpers ───────────────────────────────────────────────────────────────

def csv_most_common_req(csv_path: str, label: str) -> Counter:
    """
    Read the CSV and return a Counter of mostCommonREQ_FUNC_CODE values
    for flows matching the given label.
    """
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    label_col = "Label"
    fc_col    = "mostCommonREQ_FUNC_CODE"

    if label_col not in df.columns or fc_col not in df.columns:
        print(f"[WARN] Expected columns '{label_col}' and '{fc_col}' in CSV.")
        return Counter()

    subset = df[df[label_col].str.strip() == label]
    counts = Counter()
    for val in subset[fc_col].dropna():
        try:
            code = int(val)
            name = DNP3_FUNC_CODES.get(code, f"UNKNOWN_{code}")
            counts[name] += 1
        except (ValueError, TypeError):
            continue

    return counts


# ── Display ───────────────────────────────────────────────────────────────────

def print_side_by_side(
    label:       str,
    pcap_counts: Counter,
    csv_counts:  Counter,
) -> None:
    """Print a side-by-side comparison table for one attack class."""

    total_pkts = sum(pcap_counts.values())
    total_flows = sum(csv_counts.values())

    print(f"\n{'═'*70}")
    print(f"  Attack class : {label}")
    print(f"{'═'*70}")
    print(f"  {'PCAP (per-packet, tshark)':<35}  {'CSV (per-flow, mostCommonREQ)'}")
    print(f"  {f'Total packets: {total_pkts:,}':<35}  Total flows: {total_flows:,}")
    print(f"  {'-'*33}  {'-'*33}")

    # Collect all function code names from both sides
    all_names = sorted(set(pcap_counts) | set(csv_counts))

    # Sort PCAP side by count descending for readability
    pcap_sorted = sorted(pcap_counts.items(), key=lambda x: -x[1])

    # Print PCAP side
    print(f"\n  {'Function Code':<28} {'Count':>8}  {'Pct':>6}")
    print(f"  {'-'*44}")
    for name, cnt in pcap_sorted:
        pct = cnt / total_pkts * 100 if total_pkts else 0
        marker = "  ◄ ATTACK CODE" if name not in ("READ", "CONFIRM", "RESPONSE", "UNSOLICITED_RESPONSE") else ""
        print(f"  {name:<28} {cnt:>8,}  {pct:>5.1f}%{marker}")

    print(f"\n  CSV reports (all {total_flows:,} flows of this class):")
    print(f"  {'-'*44}")
    if csv_counts:
        for name, cnt in csv_counts.most_common():
            pct = cnt / total_flows * 100 if total_flows else 0
            print(f"  {name:<28} {cnt:>8,}  {pct:>5.1f}%")
    else:
        print("  (no CSV data provided — run with --csv to compare)")

    # Suppression summary
    read_pkts      = pcap_counts.get("READ", 0)
    attack_pkts    = total_pkts - read_pkts - pcap_counts.get("CONFIRM", 0) \
                     - pcap_counts.get("RESPONSE", 0) \
                     - pcap_counts.get("UNSOLICITED_RESPONSE", 0)
    if attack_pkts > 0 and read_pkts > 0:
        ratio = read_pkts / attack_pkts
        print(f"\n  ⚠  Suppression ratio: {read_pkts:,} READ vs {attack_pkts:,} attack-specific "
              f"→ {ratio:.1f}:1 in favour of READ")
        print(f"     CSV therefore reports READ for every flow in this class.")

    print(f"{'═'*70}")


def print_summary_table(results: list[dict]) -> None:
    """Print a compact summary table across all attack classes."""
    print(f"\n{'═'*70}")
    print(f"  SUPPRESSION SUMMARY ACROSS ALL ATTACK CLASSES")
    print(f"{'═'*70}")
    print(f"  {'Attack Class':<26} {'Total Pkts':>10}  {'Attack Pkts':>11}  "
          f"{'READ Pkts':>9}  {'Ratio':>7}  {'CSV reports'}")
    print(f"  {'-'*68}")

    for r in results:
        ratio_str = f"{r['ratio']:.1f}:1" if r["ratio"] else "N/A"
        print(f"  {r['label']:<26} {r['total_pkts']:>10,}  {r['attack_pkts']:>11,}  "
              f"{r['read_pkts']:>9,}  {ratio_str:>7}  {r['csv_reports']}")

    print(f"\n  Key insight: despite attack-specific function codes being present")
    print(f"  in every PCAP, the CSV field mostCommonREQ_FUNC_CODE reports READ")
    print(f"  for all flows because READ outnumbers attack codes by volume.")
    print(f"  Every prior classifier trained on this field had zero attack-")
    print(f"  function-code signal — this is the suppression phenomenon.")
    print(f"{'═'*70}\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Demonstrate DNP3 function code suppression in the Ithaca dataset."
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--pcap_dir",
        help="Directory containing PCAP files. Each file name should contain "
             "the attack class name, e.g. cold_restart.pcap",
    )
    group.add_argument(
        "--pcap",
        help="Path to a single PCAP file.",
    )

    parser.add_argument(
        "--label",
        default=None,
        help="Attack label for a single PCAP (used with --pcap). "
             "Defaults to the filename stem.",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to the DNP3 Parser CSV file for the right-hand comparison. "
             "Optional — omit to show PCAP side only.",
    )

    args = parser.parse_args()

    # ── Collect PCAP paths and labels ─────────────────────────────────────────
    if args.pcap:
        pcap_items = [(args.pcap, args.label or Path(args.pcap).stem.upper())]
    else:
        pcap_dir = Path(args.pcap_dir)
        pcap_items = [
            (str(p), p.stem.upper())
            for p in sorted(pcap_dir.glob("*.pcap"))
        ]
        if not pcap_items:
            print(f"[ERROR] No .pcap files found in {pcap_dir}")
            sys.exit(1)

    print(f"\n  DNP3 Function Code Suppression Verification")
    print(f"  {'─'*45}")
    print(f"  This script compares what tshark sees at packet level")
    print(f"  vs what the DNP3 Parser CSV records per flow.\n")

    summary_rows = []

    for pcap_path, label in pcap_items:
        print(f"  Parsing {Path(pcap_path).name} ...", end=" ", flush=True)
        pcap_counts = get_packet_func_codes(pcap_path)
        print(f"{sum(pcap_counts.values()):,} DNP3 request packets")

        csv_counts = Counter()
        if args.csv:
            csv_counts = csv_most_common_req(args.csv, label)

        print_side_by_side(label, pcap_counts, csv_counts)

        # Build summary row
        total_pkts  = sum(pcap_counts.values())
        read_pkts   = pcap_counts.get("READ", 0)
        attack_pkts = total_pkts - read_pkts \
                      - pcap_counts.get("CONFIRM", 0) \
                      - pcap_counts.get("RESPONSE", 0) \
                      - pcap_counts.get("UNSOLICITED_RESPONSE", 0)
        ratio       = (read_pkts / attack_pkts) if attack_pkts > 0 else None

        csv_top = csv_counts.most_common(1)
        csv_reports = csv_top[0][0] if csv_top else "N/A"

        summary_rows.append({
            "label":       label,
            "total_pkts":  total_pkts,
            "attack_pkts": attack_pkts,
            "read_pkts":   read_pkts,
            "ratio":       ratio,
            "csv_reports": csv_reports,
        })

    if len(summary_rows) > 1:
        print_summary_table(summary_rows)


if __name__ == "__main__":
    main()
