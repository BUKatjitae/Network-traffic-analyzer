"""
network_analysis.py

Network Traffic Anomaly Detector
---------------------------------
Loads a network traffic log (CSV, in the same shape Wireshark exports use)
and applies exploratory data analysis to surface anomalies — unusually high
connection counts, port-scan-like behaviour, and abnormal data volumes.

This project connects two backgrounds: hands-on network traffic inspection
(Wireshark) and statistical data analysis (pandas/numpy), the same connection
described in the "Wireshark Traffic Analysis" project on my portfolio.

Usage:
    python network_analysis.py
    python network_analysis.py --input data/network_traffic.csv

Outputs:
    - A console summary report
    - output/traffic_by_protocol.png
    - output/top_talkers.png
    - output/anomaly_timeline.png
    - output/anomaly_report.csv  (flagged suspicious source IPs)
"""

import argparse
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # render to file, no display needed
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Thresholds used to flag anomalies. These are deliberately simple and
# explainable — a real production system would tune these against a
# baseline of normal traffic, but the logic stands on its own as a clear
# first pass at anomaly detection.
PORT_SCAN_UNIQUE_PORT_THRESHOLD = 20   # one source hitting >20 distinct ports
HIGH_VOLUME_BYTES_THRESHOLD = 500_000  # one source sending more than this total


def load_traffic(input_path: str) -> pd.DataFrame:
    df = pd.read_csv(input_path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def summarise(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("NETWORK TRAFFIC SUMMARY")
    print("=" * 60)
    print(f"Total packets:        {len(df):,}")
    print(f"Time range:           {df['timestamp'].min()}  to  {df['timestamp'].max()}")
    print(f"Unique source IPs:    {df['src_ip'].nunique()}")
    print(f"Unique destination IPs: {df['dst_ip'].nunique()}")
    print()
    print("Traffic by protocol:")
    print(df["protocol"].value_counts().to_string())
    print()


def detect_port_scans(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flags any source IP that contacted an unusually high number of distinct
    destination ports — a classic signature of port-scanning behaviour.
    """
    ports_per_src = df.groupby("src_ip")["dst_port"].nunique().sort_values(ascending=False)
    suspects = ports_per_src[ports_per_src > PORT_SCAN_UNIQUE_PORT_THRESHOLD]

    result = suspects.reset_index()
    result.columns = ["src_ip", "unique_ports_contacted"]
    result["flag"] = "possible_port_scan"
    return result


def detect_high_volume_transfers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flags any source IP whose total transferred bytes are far above the rest
    of the population — a possible sign of large uploads or exfiltration.
    """
    bytes_per_src = df.groupby("src_ip")["length_bytes"].sum().sort_values(ascending=False)
    suspects = bytes_per_src[bytes_per_src > HIGH_VOLUME_BYTES_THRESHOLD]

    result = suspects.reset_index()
    result.columns = ["src_ip", "total_bytes_sent"]
    result["flag"] = "high_volume_transfer"
    return result


def detect_statistical_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    A general-purpose check: which source IPs send a number of packets that
    is a statistical outlier (more than 3 standard deviations above the
    mean) relative to all other sources? This is the same "z-score" style
    outlier detection commonly used in exploratory data analysis.
    """
    packets_per_src = df.groupby("src_ip").size()
    mean = packets_per_src.mean()
    std = packets_per_src.std()
    z_scores = (packets_per_src - mean) / std

    outliers = z_scores[z_scores > 3].sort_values(ascending=False)
    result = outliers.reset_index()
    result.columns = ["src_ip", "z_score"]
    result["packet_count"] = result["src_ip"].map(packets_per_src)
    result["flag"] = "statistical_outlier"
    return result


def build_anomaly_report(df: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    port_scans = detect_port_scans(df)
    high_volume = detect_high_volume_transfers(df)
    outliers = detect_statistical_outliers(df)

    combined = pd.concat([port_scans, high_volume, outliers], ignore_index=True)

    report_path = os.path.join(output_dir, "anomaly_report.csv")
    combined.to_csv(report_path, index=False)

    print("ANOMALY DETECTION RESULTS")
    print("-" * 60)
    if combined.empty:
        print("No anomalies detected at current thresholds.")
    else:
        for flag in combined["flag"].unique():
            subset = combined[combined["flag"] == flag]
            print(f"\n[{flag}]")
            print(subset.drop(columns=["flag"]).to_string(index=False))
    print(f"\nFull report saved to: {report_path}\n")

    return combined


def plot_traffic_by_protocol(df: pd.DataFrame, output_dir: str) -> None:
    counts = df["protocol"].value_counts()

    plt.figure(figsize=(7, 4.5))
    counts.plot(kind="bar", color="#2e5fa3")
    plt.title("Packet count by protocol")
    plt.xlabel("Protocol")
    plt.ylabel("Packet count")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "traffic_by_protocol.png"), dpi=150)
    plt.close()


def plot_top_talkers(df: pd.DataFrame, output_dir: str, top_n: int = 10) -> None:
    top = df["src_ip"].value_counts().head(top_n)

    plt.figure(figsize=(8, 4.5))
    top.plot(kind="barh", color="#1a2340")
    plt.title(f"Top {top_n} source IPs by packet count")
    plt.xlabel("Packet count")
    plt.ylabel("Source IP")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "top_talkers.png"), dpi=150)
    plt.close()


def plot_anomaly_timeline(df: pd.DataFrame, anomaly_report: pd.DataFrame, output_dir: str) -> None:
    """Plots overall traffic volume over time, highlighting flagged source IPs."""
    flagged_ips = set(anomaly_report["src_ip"].unique()) if not anomaly_report.empty else set()

    df = df.copy()
    df["minute"] = df["timestamp"].dt.floor("min")
    df["is_flagged"] = df["src_ip"].isin(flagged_ips)

    normal_counts = df[~df["is_flagged"]].groupby("minute").size()
    flagged_counts = df[df["is_flagged"]].groupby("minute").size()

    plt.figure(figsize=(9, 4.5))
    plt.plot(normal_counts.index, normal_counts.values, label="Normal traffic", color="#2e5fa3")
    if not flagged_counts.empty:
        plt.plot(flagged_counts.index, flagged_counts.values, label="Flagged source IPs",
                  color="#d85a30", linewidth=2)
    plt.title("Traffic volume over time")
    plt.xlabel("Time")
    plt.ylabel("Packets per minute")
    plt.legend()
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "anomaly_timeline.png"), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Analyse network traffic logs for anomalies.")
    parser.add_argument(
        "--input", default="data/network_traffic.csv",
        help="Path to traffic CSV (default: data/network_traffic.csv)"
    )
    parser.add_argument(
        "--output-dir", default="output",
        help="Directory to write charts and reports to (default: output)"
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}")
        print("Run 'python generate_traffic.py' first to create sample data,")
        print("or point --input at your own exported Wireshark CSV.")
        return

    df = load_traffic(args.input)
    summarise(df)

    anomaly_report = build_anomaly_report(df, args.output_dir)

    plot_traffic_by_protocol(df, args.output_dir)
    plot_top_talkers(df, args.output_dir)
    plot_anomaly_timeline(df, anomaly_report, args.output_dir)

    print(f"Charts saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
