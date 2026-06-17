"""
generate_traffic.py

Generates a synthetic but realistic network traffic log, similar to what you'd
export from Wireshark (File > Export Packet Dissections > As CSV).

This creates data/network_traffic.csv which network_analysis.py then analyses.

Run this first if you don't have your own .pcap/.csv export to work with.
"""

import csv
import random
from datetime import datetime, timedelta

random.seed(42)

OUTPUT_PATH = "data/network_traffic.csv"

# A small simulated network: internal hosts, a DNS server, a web server, and
# a couple of "noisy" external IPs that will generate anomalous traffic.
INTERNAL_HOSTS = [f"192.168.1.{i}" for i in range(10, 25)]
DNS_SERVER = "192.168.1.1"
WEB_SERVER = "10.0.0.5"
EXTERNAL_IPS = [
    "203.0.113.10", "203.0.113.55", "198.51.100.23",
    "198.51.100.77", "192.0.2.44"
]
SUSPICIOUS_IP = "45.33.32.156"  # will simulate a port-scan style anomaly

PROTOCOLS = ["TCP", "UDP", "DNS", "HTTP", "HTTPS"]
COMMON_PORTS = {
    "DNS": 53, "HTTP": 80, "HTTPS": 443, "TCP": 22, "UDP": 123
}


def random_timestamp(base_time, max_offset_seconds):
    return base_time + timedelta(seconds=random.uniform(0, max_offset_seconds))


def generate_normal_traffic(rows, base_time, count):
    """Everyday traffic: DNS lookups, web browsing, internal chatter."""
    for _ in range(count):
        protocol = random.choices(
            PROTOCOLS, weights=[30, 15, 20, 20, 15], k=1
        )[0]
        src = random.choice(INTERNAL_HOSTS)

        if protocol == "DNS":
            dst = DNS_SERVER
        elif protocol in ("HTTP", "HTTPS"):
            dst = random.choice(EXTERNAL_IPS + [WEB_SERVER])
        else:
            dst = random.choice(INTERNAL_HOSTS + [WEB_SERVER])

        rows.append({
            "timestamp": random_timestamp(base_time, 3600).isoformat(timespec="seconds"),
            "src_ip": src,
            "dst_ip": dst,
            "protocol": protocol,
            "dst_port": COMMON_PORTS.get(protocol, random.randint(1024, 65535)),
            "length_bytes": random.randint(64, 1500),
        })


def generate_port_scan_anomaly(rows, base_time, count):
    """
    Simulates a port scan: one external IP hitting a single internal host
    across many sequential ports in a short time window. This is the kind
    of pattern that should stand out clearly in the analysis.
    """
    target = random.choice(INTERNAL_HOSTS)
    scan_start = base_time + timedelta(seconds=1800)
    ports = random.sample(range(1, 65535), count)

    for i, port in enumerate(ports):
        rows.append({
            "timestamp": (scan_start + timedelta(milliseconds=i * 50)).isoformat(timespec="seconds"),
            "src_ip": SUSPICIOUS_IP,
            "dst_ip": target,
            "protocol": "TCP",
            "dst_port": port,
            "length_bytes": random.randint(40, 60),  # scan packets are typically small
        })


def generate_data_exfil_anomaly(rows, base_time, count):
    """
    Simulates an unusually large, sustained data transfer from one internal
    host to an external IP — a pattern that could indicate data exfiltration
    or, more innocently, a large backup/upload.
    """
    source = random.choice(INTERNAL_HOSTS)
    start = base_time + timedelta(seconds=2700)

    for i in range(count):
        rows.append({
            "timestamp": (start + timedelta(seconds=i * 0.2)).isoformat(timespec="seconds"),
            "src_ip": source,
            "dst_ip": EXTERNAL_IPS[0],
            "protocol": "HTTPS",
            "dst_port": 443,
            "length_bytes": random.randint(8000, 15000),  # much larger than normal
        })


def generate_slow_buildup_anomaly(rows, base_time):
    """
    Simulates a *gradual* data leak: one internal host slowly increasing how
    much data it sends to an external IP, minute over minute, across the
    full hour. No single moment looks dramatic — each window only grows a
    little compared to the last — but the overall trend is a steady,
    sustained climb. This is the scenario a single global threshold check
    would likely miss, and exactly what the rolling-window trend detector
    is designed to catch.
    """
    source = random.choice([h for h in INTERNAL_HOSTS])
    dest = EXTERNAL_IPS[1]

    # One burst per minute for the full hour, each burst a bit larger than the last.
    for minute in range(60):
        window_start = base_time + timedelta(minutes=minute)
        packets_this_minute = 3 + minute // 4          # climbs slowly: 3 -> ~18 packets/min
        bytes_per_packet = 200 + minute * 15            # climbs slowly: 200 -> ~1100 bytes/packet

        for p in range(packets_this_minute):
            rows.append({
                "timestamp": (window_start + timedelta(seconds=p * 2)).isoformat(timespec="seconds"),
                "src_ip": source,
                "dst_ip": dest,
                "protocol": "HTTPS",
                "dst_port": 443,
                "length_bytes": bytes_per_packet + random.randint(-20, 20),
            })


def main():
    rows = []
    base_time = datetime(2026, 6, 10, 9, 0, 0)

    generate_normal_traffic(rows, base_time, count=2500)
    generate_port_scan_anomaly(rows, base_time, count=150)
    generate_data_exfil_anomaly(rows, base_time, count=80)
    generate_slow_buildup_anomaly(rows, base_time)

    rows.sort(key=lambda r: r["timestamp"])

    with open(OUTPUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["timestamp", "src_ip", "dst_ip", "protocol", "dst_port", "length_bytes"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} packet records -> {OUTPUT_PATH}")
    print("Includes: normal traffic, a simulated port scan, a simulated large data")
    print("transfer, and a simulated gradual data leak (slow build-up over the hour).")


if __name__ == "__main__":
    main()
