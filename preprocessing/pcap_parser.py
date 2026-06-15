"""
preprocessing/pcap_parser.py
-----------------------------
Track B — Packet-level DNP3 extraction from raw PCAP files using tshark.

Recovers per-packet DNP3 function codes, direction bits, timestamps, and
device roles that are lost during flow-level CSV aggregation. This is the
core contribution that reveals attack-specific function codes suppressed by
the mostCommonREQ_FUNC_CODE field in the DNP3 Parser CSV files.

Usage:
    from preprocessing.pcap_parser import parse_pcap, parse_multiple_pcaps

    packets = parse_pcap("path/to/attacker.pcap", attack_label="COLD_RESTART")
    all_packets = parse_multiple_pcaps(["att01.pcap", "att02.pcap"], "WARM_RESTART")
"""

import subprocess
import csv
import sys
from pathlib import Path
from datetime import datetime
from collections import Counter

# Add project root to path so config is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import DNP3_PORTS, DNP3_FUNC_CODES


# ── tshark field definitions ──────────────────────────────────────────────────

TSHARK_FIELDS = [
    "frame.number",
    "frame.time_epoch",
    "ip.src",
    "ip.dst",
    "dnp3.src",
    "dnp3.dst",
    "dnp3.ctl.dir",
    "dnp3.al.func",
    "dnp3.al.uns",
    "dnp3.al.fir",
    "dnp3.al.fin",
    "dnp3.len",
]


# ── Internal helpers ──────────────────────────────────────────────────────────

def _decode_as_args() -> list[str]:
    """
    Build tshark -d arguments to force DNP3 dissection on all known ports.
    DNP3 runs on non-standard TCP ports in the Ithaca dataset (port 20001),
    so auto-detection fails without this.
    """
    args = []
    for port in DNP3_PORTS:
        args += ["-d", f"tcp.port=={port},dnp3"]
    return args


def _parse_direction(ctl_dir: str, func_code: int) -> tuple[str, str]:
    """
    Determine communication direction and device role from the DNP3
    data link layer control direction bit.

    Returns:
        (direction_str, role_str)
    """
    if ctl_dir == "True":
        return "MASTER_TO_OUTSTATION", "MASTER"
    elif ctl_dir == "False":
        return "OUTSTATION_TO_MASTER", "OUTSTATION"
    else:
        # Fallback: infer from function code
        if func_code in (129, 130, 131):
            return "OUTSTATION_TO_MASTER", "OUTSTATION"
        return "MASTER_TO_OUTSTATION", "MASTER"


# ── Public API ────────────────────────────────────────────────────────────────

def parse_pcap(pcap_path: str, attack_label: str = "UNKNOWN") -> list[dict]:
    """
    Parse a single PCAP file and extract all DNP3 application-layer packets.

    Only packets with a non-empty application layer function code are returned.
    Data-link-only frames (no application payload) are discarded.

    Args:
        pcap_path:    Path to the .pcap file.
        attack_label: Label to attach to every packet (e.g. "COLD_RESTART").

    Returns:
        Sorted list of packet dicts, one per DNP3 application-layer packet.
        Each dict contains:
            frame, timestamp, datetime, ip_src, ip_dst, dnp3_src, dnp3_dst,
            direction, role, func_code, func_name, is_unsolicited,
            is_first_frag, is_final_frag, dnp3_len, attack_label, source_file
    """
    pcap_path = Path(pcap_path)
    if not pcap_path.exists():
        raise FileNotFoundError(f"PCAP not found: {pcap_path}")

    # Build tshark command
    field_args = []
    for f in TSHARK_FIELDS:
        field_args += ["-e", f]

    cmd = (
        ["tshark", "-r", str(pcap_path)]
        + _decode_as_args()
        + [
            "-Y", "dnp3",
            "-T", "fields",
            "-E", "separator=|",
            "-E", "quote=n",
            "-E", "occurrence=f",
        ]
        + field_args
    )

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [WARN] tshark returned non-zero on {pcap_path.name}: "
              f"{result.stderr[:200]}")

    packets = []
    for line in result.stdout.strip().split("\n"):
        if not line.strip():
            continue

        parts = line.split("|")
        # Pad to expected field count
        while len(parts) < len(TSHARK_FIELDS):
            parts.append("")

        al_func_raw = parts[7].strip()
        if not al_func_raw:
            continue  # no application layer — data-link-only frame

        try:
            func_code = int(al_func_raw)
        except ValueError:
            continue

        try:
            ts = float(parts[1].strip())
        except ValueError:
            ts = 0.0

        func_name          = DNP3_FUNC_CODES.get(func_code, f"UNKNOWN_{func_code}")
        direction, role    = _parse_direction(parts[6].strip(), func_code)

        packets.append({
            "frame":           parts[0].strip(),
            "timestamp":       ts,
            "datetime":        datetime.utcfromtimestamp(ts).strftime(
                                   "%Y-%m-%d %H:%M:%S.%f") if ts else "",
            "ip_src":          parts[2].strip(),
            "ip_dst":          parts[3].strip(),
            "dnp3_src":        parts[4].strip(),
            "dnp3_dst":        parts[5].strip(),
            "direction":       direction,
            "role":            role,
            "func_code":       func_code,
            "func_name":       func_name,
            "is_unsolicited":  parts[8].strip() == "True",
            "is_first_frag":   parts[9].strip() == "True",
            "is_final_frag":   parts[10].strip() == "True",
            "dnp3_len":        parts[11].strip(),
            "attack_label":    attack_label,
            "source_file":     pcap_path.name,
        })

    packets.sort(key=lambda x: x["timestamp"])
    return packets


def parse_multiple_pcaps(
    pcap_paths: list[str],
    attack_label: str,
    verbose: bool = True,
) -> list[dict]:
    """
    Parse and merge multiple PCAP files into one sorted packet event stream.

    Args:
        pcap_paths:   List of PCAP file paths (same scenario / label).
        attack_label: Label to attach to every packet.
        verbose:      Print per-file packet counts.

    Returns:
        Merged list of packet dicts sorted by timestamp.
    """
    all_packets = []
    for path in pcap_paths:
        if verbose:
            print(f"  Parsing: {Path(path).name} ...", end=" ", flush=True)
        pkts = parse_pcap(str(path), attack_label=attack_label)
        if verbose:
            print(f"{len(pkts):,} DNP3 packets")
        all_packets.extend(pkts)

    all_packets.sort(key=lambda x: x["timestamp"])
    return all_packets


def save_packets_csv(packets: list[dict], output_path: str) -> None:
    """
    Save a packet event stream to CSV.

    Args:
        packets:     List of packet dicts from parse_pcap / parse_multiple_pcaps.
        output_path: Destination file path (created if necessary).
    """
    if not packets:
        print("  No packets to save.")
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(packets[0].keys()))
        writer.writeheader()
        writer.writerows(packets)

    print(f"  Saved {len(packets):,} packets => {output_path}")


def summarize_packets(packets: list[dict], label: str = "") -> None:
    """Print a human-readable summary of a parsed packet stream."""
    if not packets:
        print("  No packets.")
        return

    fc_counts   = Counter(p["func_name"] for p in packets)
    role_counts = Counter(p["role"]      for p in packets)
    src_ips     = Counter(p["ip_src"]    for p in packets)
    max_bar     = max(fc_counts.values()) if fc_counts else 1

    header = f"  Summary — {label}" if label else "  Summary"
    print(f"\n{'='*55}")
    print(header)
    print(f"  Total DNP3 packets : {len(packets):,}")

    print(f"\n  Function codes:")
    for fc, cnt in fc_counts.most_common():
        bar = "█" * min(30, cnt * 30 // max_bar)
        print(f"    {fc:<26} {cnt:>7,}  {bar}")

    print(f"\n  Roles:")
    for role, cnt in role_counts.most_common():
        print(f"    {role:<30} {cnt:>7,}")

    print(f"\n  Top source IPs:")
    for ip, cnt in src_ips.most_common(5):
        print(f"    {ip:<18} {cnt:>7,} packets")

    ts_vals = [p["timestamp"] for p in packets if p["timestamp"] > 0]
    if ts_vals:
        t0 = datetime.utcfromtimestamp(min(ts_vals))
        t1 = datetime.utcfromtimestamp(max(ts_vals))
        print(f"\n  Time range : {t0}  →  {t1}")
        print(f"  Duration   : {max(ts_vals) - min(ts_vals):.1f} seconds")

    print(f"{'='*55}\n")
