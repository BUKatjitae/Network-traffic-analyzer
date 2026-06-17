"""
pcap_to_csv.py

Real .pcap Support
-------------------
Converts a real packet capture (.pcap / .pcapng — the same file Wireshark
saves, or the output of `tcpdump -w capture.pcap`) into the same CSV schema
that generate_traffic.py produces and that network_analysis.py /
rolling_window_detector.py already consume:

    timestamp, src_ip, dst_ip, protocol, dst_port, length_bytes

This means a real capture drops straight into the existing analysis
pipeline with no changes to either analyzer script — only the data source
changes, not the code that makes sense of it. This is the natural extension
of the Wireshark traffic-analysis background described in the README: this
script is doing programmatically what manually inspecting packets in
Wireshark's UI does by eye.

Requires scapy (not included in requirements.txt by default, since it's
only needed if you're working with a real capture rather than the
synthetic sample data):

    pip install scapy

Usage:
    python pcap_to_csv.py path/to/capture.pcap
    python pcap_to_csv.py path/to/capture.pcap --output data/network_traffic.csv

Then run the analysis exactly as before:
    python network_analysis.py --input data/network_traffic.csv
    python rolling_window_detector.py --input data/network_traffic.csv

Notes on what gets captured and what gets dropped:
    - Only IPv4 packets with a recognisable transport layer (TCP or UDP)
      are included. Other layers (ARP, ICMPv6 neighbour discovery, etc.)
      don't carry a "destination port" in the way this schema expects, so
      they're skipped rather than forced into a misleading shape.
    - "protocol" is labelled using the same scheme generate_traffic.py
      uses (DNS, HTTP, HTTPS, TCP, UDP) based on the destination port,
      since that's what the rest of the pipeline expects. A packet on
      port 53 is labelled DNS even if, technically, DNS-over-TCP exists —
      this mirrors how Wireshark's default protocol column works for the
      common case.
    - "length_bytes" is the full frame length as captured (len(packet)),
      matching what Wireshark's csv export calls the frame length.
"""

import argparse
import csv
import sys
from datetime import datetime, timezone


# Same port -> protocol-label mapping used in generate_traffic.py, so a real
# capture and the synthetic sample data describe protocols the same way.
PORT_TO_PROTOCOL_LABEL = {
    53: "DNS",
    80: "HTTP",
    443: "HTTPS",
}


def classify_protocol(transport_proto: str, dst_port: int, src_port: int) -> str:
    """
    Labels a packet the way generate_traffic.py and the rest of the pipeline
    expect: DNS/HTTP/HTTPS by well-known port if recognised, otherwise the
    raw transport protocol (TCP/UDP).
    """
    label = PORT_TO_PROTOCOL_LABEL.get(dst_port) or PORT_TO_PROTOCOL_LABEL.get(src_port)
    return label if label else transport_proto


def convert(pcap_path: str, output_path: str) -> int:
    try:
        from scapy.all import rdpcap, IP, TCP, UDP
    except ImportError:
        print("scapy is required for this script but isn't installed.")
        print("Install it with: pip install scapy")
        return 0

    try:
        packets = rdpcap(pcap_path)
    except FileNotFoundError:
        print(f"File not found: {pcap_path}")
        return 0
    except Exception as exc:
        print(f"Could not read {pcap_path}: {exc}")
        return 0

    rows = []
    skipped = 0

    for pkt in packets:
        if IP not in pkt:
            skipped += 1
            continue

        ip_layer = pkt[IP]
        frame_length = len(pkt)
        ts = datetime.fromtimestamp(float(pkt.time), tz=timezone.utc).isoformat(timespec="seconds")

        if TCP in pkt:
            transport = pkt[TCP]
            proto_label = classify_protocol("TCP", int(transport.dport), int(transport.sport))
            dst_port = int(transport.dport)
        elif UDP in pkt:
            transport = pkt[UDP]
            proto_label = classify_protocol("UDP", int(transport.dport), int(transport.sport))
            dst_port = int(transport.dport)
        else:
            # IP packet with no TCP/UDP payload (e.g. ICMP) — no meaningful
            # "destination port" for this schema, so skip rather than guess.
            skipped += 1
            continue

        rows.append({
            "timestamp": ts,
            "src_ip": ip_layer.src,
            "dst_ip": ip_layer.dst,
            "protocol": proto_label,
            "dst_port": dst_port,
            "length_bytes": frame_length,
        })

    rows.sort(key=lambda r: r["timestamp"])

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["timestamp", "src_ip", "dst_ip", "protocol", "dst_port", "length_bytes"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Converted {len(rows)} packets -> {output_path}")
    if skipped:
        print(f"Skipped {skipped} packets with no IPv4 + TCP/UDP layer (ARP, ICMP, etc.)")

    return len(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Convert a real .pcap/.pcapng capture into the CSV schema used by network_analysis.py"
    )
    parser.add_argument("pcap_path", help="Path to the .pcap or .pcapng file")
    parser.add_argument(
        "--output", default="data/network_traffic.csv",
        help="Where to write the converted CSV (default: data/network_traffic.csv)"
    )
    args = parser.parse_args()

    count = convert(args.pcap_path, args.output)
    if count == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
