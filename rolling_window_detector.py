"""
rolling_window_detector.py

Rolling-Window Anomaly Detector
--------------------------------
Extends the rule-based anomaly checks in network_analysis.py with a
time-aware detector. Instead of looking only at totals across the whole
capture, this slides a time window across the traffic and tracks how each
source IP's behaviour changes from one window to the next.

Why this matters: a port scan that fires 150 ports in two seconds creates an
obvious spike (already caught by network_analysis.py's threshold checks).
But a *slow* scan — say, one port every ten seconds — or a *slow* data leak
that gradually ramps up its transfer volume over an hour, never produces a
single dramatic spike. Looked at one window at a time, it can look like
ordinary traffic. The rolling-window approach catches this by comparing each
source IP against its own recent history rather than a single global cutoff,
so a gradual build-up still registers as a trend even when no individual
window crosses a hard threshold.

How it works:
    1. The capture is split into fixed-size time windows (default: 60s).
    2. For each window, we compute per-source-IP metrics: packet count,
       unique destination ports contacted, and total bytes sent.
    3. For each source IP, we track these metrics window-over-window and
       compute a rolling baseline (mean + std of the PRIOR windows only,
       so a source is always compared to its own past behaviour).
    4. A window is flagged if a metric exceeds the source's rolling
       baseline by more than `z_threshold` standard deviations (a sudden
       spike), or if the metric has been on a statistically reliable
       upward trend over the last `TREND_LOOKBACK` windows — measured by
       fitting a simple linear trend and checking both the correlation
       (is the climb consistent, not just noisy fluctuation?) and the
       relative rise from the start to the end of that span (is the
       climb actually large, not just technically positive?). This
       catches the slow build-up case where no single window is a
       dramatic outlier, but the overall direction is a steady climb.

Usage:
    python rolling_window_detector.py
    python rolling_window_detector.py --input data/network_traffic.csv --window-seconds 60

Outputs:
    - output/rolling_window_report.csv           (every flagged source IP + window)
    - output/rolling_window_timeline_packet_count.png  (aggregate view, packets)
    - output/rolling_window_timeline_total_bytes.png   (aggregate view, bytes)
    - output/rolling_window_buildup_source.png         (isolated view of the clearest gradual build-up, if any)
"""

import argparse
import os

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_WINDOW_SECONDS = 60     # size of each rolling window
MIN_HISTORY_WINDOWS = 3         # need at least this many prior windows before judging
Z_THRESHOLD = 3.0               # flag if a window is this many std devs above a source's own baseline
TREND_LOOKBACK = 15             # number of windows to fit a trend line across
MIN_BASELINE_FOR_SPIKE = {      # ignore spike checks below this baseline — too few events for z-scores to mean much
    "packet_count": 5,
    "unique_ports": 3,
    "total_bytes": 2000,
}
MIN_BASELINE_FOR_TREND = {      # higher floor for trend checks — low-cardinality metrics like unique_ports
    "packet_count": 8,          # are too noisy at small values to read as a real climb
    "total_bytes": 3000,
}
TREND_METRICS = ["packet_count", "total_bytes"]  # unique_ports excluded: too low-cardinality for trend detection
METRICS = ["packet_count", "unique_ports", "total_bytes"]


def load_traffic(input_path: str) -> pd.DataFrame:
    df = pd.read_csv(input_path, parse_dates=["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def build_windowed_metrics(df: pd.DataFrame, window_seconds: int) -> pd.DataFrame:
    """
    Buckets traffic into fixed-size time windows and computes per-source-IP
    metrics within each window: packet count, unique destination ports, and
    total bytes sent.
    """
    df = df.copy()
    df["window"] = df["timestamp"].dt.floor(f"{window_seconds}s")

    grouped = (
        df.groupby(["window", "src_ip"])
        .agg(
            packet_count=("dst_ip", "count"),
            unique_ports=("dst_port", "nunique"),
            total_bytes=("length_bytes", "sum"),
        )
        .reset_index()
    )
    return grouped


def detect_rolling_anomalies(windowed: pd.DataFrame) -> pd.DataFrame:
    """
    For each source IP, walks through its windows in time order and flags:

    1. Sudden spikes — a window where a metric blows past that source's
       OWN recent baseline (mean of a short backward-looking history) by
       more than `z_threshold` standard deviations. The baseline only
       looks at a fixed number of PRIOR windows (not the whole history),
       so a sustained climb keeps re-triggering this check rather than
       quietly raising its own bar.

    2. Gradual build-up — fits a simple linear trend over the last
       `TREND_LOOKBACK` windows for this metric. If the trend is both
       consistent (correlation above threshold — a steady climb, not just
       noisy fluctuation) and substantial (the metric's average level near
       the end of the window is meaningfully higher than near the start),
       it's flagged as a sustained climb rather than a one-off spike.
    """
    flags = []
    history_span = 5  # only look at the last N windows for the rolling baseline, not all history

    for src_ip, group in windowed.groupby("src_ip"):
        group = group.sort_values("window").reset_index(drop=True)

        for metric in METRICS:
            values = group[metric].values
            windows = group["window"].values

            for i in range(len(values)):
                if i < MIN_HISTORY_WINDOWS:
                    continue

                # --- Sudden spike check: compare to a SHORT backward window only ---
                start = max(0, i - history_span)
                history = values[start:i]
                if len(history) >= MIN_HISTORY_WINDOWS:
                    mean = history.mean()
                    std = history.std()
                    if std > 0 and mean >= MIN_BASELINE_FOR_SPIKE[metric]:
                        z = (values[i] - mean) / std
                        if z > Z_THRESHOLD:
                            flags.append({
                                "window": windows[i],
                                "src_ip": src_ip,
                                "metric": metric,
                                "value": values[i],
                                "baseline_mean": round(mean, 2),
                                "z_score": round(z, 2),
                                "flag_type": "rolling_outlier",
                            })

                # --- Gradual build-up check: is this metric on a sustained ---
                # --- upward trend over a longer lookback, not just a single ---
                # --- point-to-point jump? A slow leak won't double from one ---
                # --- window to the next, but it will climb steadily over, say, ---
                # --- the last 15 windows. We fit a simple linear trend across ---
                # --- that lookback and check two things: the slope is reliably ---
                # --- positive (correlation, not just direction) AND the total ---
                # --- rise over the lookback is large relative to where it started.
                if metric in TREND_METRICS and i >= TREND_LOOKBACK - 1:
                    window_vals = values[i - TREND_LOOKBACK + 1: i + 1].astype(float)
                    x = np.arange(len(window_vals))

                    if window_vals.std() > 0:
                        correlation = np.corrcoef(x, window_vals)[0, 1]
                    else:
                        correlation = 0.0

                    start_level = window_vals[: max(2, len(window_vals) // 4)].mean()
                    end_level = window_vals[-max(2, len(window_vals) // 4):].mean()
                    relative_rise = (end_level - start_level) / start_level if start_level > 0 else 0

                    above_floor = end_level >= MIN_BASELINE_FOR_TREND[metric]

                    if correlation > 0.65 and relative_rise > 0.4 and above_floor:
                        flags.append({
                            "window": windows[i],
                            "src_ip": src_ip,
                            "metric": metric,
                            "value": values[i],
                            "baseline_mean": round(start_level, 2),
                            "z_score": round(correlation, 2),
                            "flag_type": "gradual_buildup",
                        })

    result = pd.DataFrame(flags)
    if result.empty:
        return result

    # De-duplicate: gradual_buildup fires every window once the climb starts,
    # which is informative but verbose. Collapse consecutive gradual_buildup
    # flags for the same src_ip + metric down to: first window flagged, last
    # window flagged, and the peak value reached — a single trend summary
    # rather than dozens of repeated rows.
    spikes = result[result["flag_type"] == "rolling_outlier"].reset_index(drop=True)
    buildups = result[result["flag_type"] == "gradual_buildup"].reset_index(drop=True)

    if not buildups.empty:
        summarised = []
        for (src, metric), grp in buildups.groupby(["src_ip", "metric"]):
            grp = grp.sort_values("window")
            summarised.append({
                "window": grp["window"].iloc[0],
                "src_ip": src,
                "metric": metric,
                "value": grp["value"].iloc[-1],
                "baseline_mean": grp["baseline_mean"].iloc[0],
                "z_score": None,
                "flag_type": "gradual_buildup",
                "first_flagged": grp["window"].iloc[0],
                "last_flagged": grp["window"].iloc[-1],
                "windows_flagged": len(grp),
            })
        buildups = pd.DataFrame(summarised)

    return pd.concat([spikes, buildups], ignore_index=True)


def plot_rolling_timeline(windowed: pd.DataFrame, flagged: pd.DataFrame, output_dir: str, metric: str = "packet_count") -> None:
    """
    Plots total traffic per window over time, highlighting the windows that
    were flagged by the rolling detector. Useful for visually confirming a
    slow build-up that a single global threshold would have missed.
    """
    totals = windowed.groupby("window")[metric].sum()

    flagged_windows = set(flagged[flagged["metric"] == metric]["window"]) if not flagged.empty else set()

    plt.figure(figsize=(9, 4.5))
    plt.plot(totals.index, totals.values, color="#2e5fa3", label=f"Total {metric} per window")

    if flagged_windows:
        flagged_x = [w for w in totals.index if w in flagged_windows]
        flagged_y = [totals[w] for w in flagged_x]
        plt.scatter(flagged_x, flagged_y, color="#d85a30", zorder=5, label="Flagged window", s=50)

    plt.title(f"Rolling-window detection — {metric.replace('_', ' ')}")
    plt.xlabel("Time window")
    plt.ylabel(metric.replace("_", " ").title())
    plt.legend()
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"rolling_window_timeline_{metric}.png"), dpi=150)
    plt.close()


def plot_top_buildup_source(windowed: pd.DataFrame, flagged: pd.DataFrame, output_dir: str) -> None:
    """
    The aggregate timeline chart can hide a gradual build-up behind a single
    dramatic spike from an unrelated source, since both share the same y-axis
    scale. This chart isolates whichever single source IP was flagged most
    often for 'gradual_buildup' and plots ITS traffic alone, so the slow
    climb is actually visible rather than flattened by a sudden burst
    elsewhere in the network.
    """
    if flagged.empty:
        return

    buildups = flagged[flagged["flag_type"] == "gradual_buildup"]
    if buildups.empty:
        return

    # windows_flagged tells us how sustained each detection was; pick the
    # source IP with the longest-running flagged trend to showcase.
    top_src = buildups.sort_values("windows_flagged", ascending=False)["src_ip"].iloc[0]

    src_data = windowed[windowed["src_ip"] == top_src].sort_values("window")

    # The report summarises gradual_buildup into one row per src/metric with
    # first_flagged/last_flagged span (see detect_rolling_anomalies), so we
    # shade that whole range rather than trying to scatter individual points.
    bytes_row = buildups[(buildups["src_ip"] == top_src) & (buildups["metric"] == "total_bytes")]
    packets_row = buildups[(buildups["src_ip"] == top_src) & (buildups["metric"] == "packet_count")]

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    rows_by_metric = {"total_bytes": bytes_row, "packet_count": packets_row}

    for ax, metric in zip(axes, ["total_bytes", "packet_count"]):
        ax.plot(src_data["window"], src_data[metric], color="#2e5fa3", label=metric.replace("_", " "))

        row = rows_by_metric[metric]
        if not row.empty:
            first_flag = row["first_flagged"].iloc[0]
            last_flag = row["last_flagged"].iloc[0]
            ax.axvspan(first_flag, last_flag, color="#d85a30", alpha=0.15,
                       label="Sustained climb confirmed")
            ax.axvline(first_flag, color="#d85a30", linestyle="--", linewidth=1)

        ax.set_ylabel(metric.replace("_", " ").title())
        ax.legend(loc="upper left")

    axes[0].set_title(f"Gradual build-up detected — source {top_src}")
    axes[-1].set_xlabel("Time window")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "rolling_window_buildup_source.png"), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Rolling-window anomaly detector for network traffic.")
    parser.add_argument("--input", default="data/network_traffic.csv")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--window-seconds", type=int, default=DEFAULT_WINDOW_SECONDS)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}")
        print("Run 'python generate_traffic.py' first, or point --input at your own data.")
        return

    df = load_traffic(args.input)
    windowed = build_windowed_metrics(df, args.window_seconds)
    flagged = detect_rolling_anomalies(windowed)

    print("=" * 60)
    print("ROLLING-WINDOW ANOMALY DETECTION")
    print("=" * 60)
    print(f"Window size: {args.window_seconds}s  |  Total windows analysed: {windowed['window'].nunique()}")
    print()

    if flagged.empty:
        print("No rolling-window anomalies detected.")
    else:
        for flag_type in flagged["flag_type"].unique():
            subset = flagged[flagged["flag_type"] == flag_type]
            label = "Sudden spike vs. own baseline" if flag_type == "rolling_outlier" else "Gradual build-up"
            print(f"[{flag_type}] {label}")
            print(subset.drop(columns=["flag_type"]).to_string(index=False))
            print()

    report_path = os.path.join(args.output_dir, "rolling_window_report.csv")
    flagged.to_csv(report_path, index=False)
    print(f"Full report saved to: {report_path}")

    plot_rolling_timeline(windowed, flagged, args.output_dir, metric="packet_count")
    plot_rolling_timeline(windowed, flagged, args.output_dir, metric="total_bytes")
    plot_top_buildup_source(windowed, flagged, args.output_dir)
    print(f"Charts saved to: {args.output_dir}/rolling_window_timeline_packet_count.png")
    print(f"               and {args.output_dir}/rolling_window_timeline_total_bytes.png")
    print(f"               and {args.output_dir}/rolling_window_buildup_source.png (if a build-up was found)")


if __name__ == "__main__":
    main()
