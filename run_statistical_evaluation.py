"""
Statistical evaluation of GPAR with confidence intervals.

A single simulation run is not enough to make a defensible claim: the hotspot
traffic and tie-breaking introduce run-to-run variance. This script repeats the
headline comparison over many independent random seeds and reports, for every
metric, the mean together with a 95% confidence interval. Bar charts with error
bars are produced so the separation between algorithms can be judged visually.

Run:
    python run_statistical_evaluation.py            # 20 seeds (default)
    python run_statistical_evaluation.py 30         # custom seed count
"""

import sys
import os
import math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except (AttributeError, ValueError):
    pass

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.topologies import TopologyGenerator
from src.evaluation.baseline import BaselineComparator, TrafficGenerator


# Two-sided t critical values at the 95% level, keyed by degrees of freedom.
# Falls back to the normal approximation (1.96) for large samples.
_T_TABLE = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 19: 2.093, 20: 2.086,
    24: 2.064, 29: 2.045, 30: 2.042, 39: 2.023, 40: 2.021, 59: 2.000, 60: 2.000,
}


def t_critical(n: int) -> float:
    """Return the 95% two-sided t critical value for a sample of size n."""
    df = max(1, n - 1)
    if df in _T_TABLE:
        return _T_TABLE[df]
    # Use the nearest tabulated df below, or the normal approximation.
    keys = [k for k in _T_TABLE if k <= df]
    return _T_TABLE[max(keys)] if keys else 1.96


def mean_ci(values):
    """Return (mean, half_width_of_95pct_CI) for a list of samples."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0
    mean = float(np.mean(arr))
    if n == 1:
        return mean, 0.0
    sem = float(np.std(arr, ddof=1)) / math.sqrt(n)
    return mean, t_critical(n) * sem


def run_one_seed(seed: int):
    """Run the four-algorithm comparison once with the given seed."""
    np.random.seed(seed)
    G = TopologyGenerator.grid(4, 4)
    comparator = BaselineComparator(G)
    comparator.add_dijkstra_baseline()
    comparator.add_bellman_ford_baseline()
    comparator.add_gpar(with_prediction=True, with_gradient_learning=False)
    comparator.add_gpar(with_prediction=True, with_gradient_learning=True)

    traffic = TrafficGenerator.generate_hotspot_traffic(
        G, hotspot_node="node_1_1", num_flows=12, rate=60.0, duration=80.0
    )
    return comparator.compare_all(traffic)


# Metrics we aggregate: (label, accessor, is_percentage, lower_is_better)
METRICS = [
    ("Avg Latency (ms)", lambda m: m.latency.average, False, True),
    ("P95 Latency (ms)", lambda m: m.latency.p95, False, True),
    ("Congestion Ratio", lambda m: m.congestion.ratio, True, True),
    ("Fairness (Jain)", lambda m: m.load_balance.fairness_index, False, False),
    ("Packet Loss", lambda m: m.reliability.packet_loss_rate, True, True),
]


def main():
    num_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    print("=" * 80)
    print(f"GPAR Statistical Evaluation  ({num_seeds} seeds, 95% confidence intervals)")
    print("=" * 80)

    algorithms = ["Dijkstra", "Bellman-Ford", "GPAR-Prediction", "GPAR-Gradient"]
    # samples[metric_label][algorithm] -> list of per-seed values
    samples = {label: {alg: [] for alg in algorithms} for label, *_ in METRICS}

    for s in range(num_seeds):
        print(f"  seed {s + 1}/{num_seeds}...", end="\r")
        results = run_one_seed(s)
        for label, accessor, _, _ in METRICS:
            for alg in algorithms:
                if alg in results:
                    samples[label][alg].append(accessor(results[alg].metrics))
    print(" " * 40, end="\r")

    # Text report
    report_lines = [
        "=" * 88,
        f"GPAR Statistical Evaluation  ({num_seeds} independent seeds)",
        "Values are mean +/- half-width of the 95% confidence interval.",
        "=" * 88,
    ]

    aggregated = {}  # label -> alg -> (mean, ci)
    for label, accessor, is_pct, lower_better in METRICS:
        aggregated[label] = {alg: mean_ci(samples[label][alg]) for alg in algorithms}
        report_lines.append(f"\n{label}  ({'lower is better' if lower_better else 'higher is better'})")
        report_lines.append("-" * 60)
        for alg in algorithms:
            mean, ci = aggregated[label][alg]
            if is_pct:
                report_lines.append(f"  {alg:16s}: {mean*100:7.2f}% +/- {ci*100:5.2f}%")
            else:
                report_lines.append(f"  {alg:16s}: {mean:7.2f}  +/- {ci:5.2f}")

    # Headline comparison: GPAR-Gradient vs Dijkstra on latency, with significance
    lat = aggregated["Avg Latency (ms)"]
    d_mean, d_ci = lat["Dijkstra"]
    g_mean, g_ci = lat["GPAR-Gradient"]
    report_lines.append("\n" + "=" * 88)
    report_lines.append("HEADLINE RESULT")
    report_lines.append("=" * 88)
    if d_mean > 0:
        reduction = (d_mean - g_mean) / d_mean * 100
        report_lines.append(
            f"\nGPAR-Gradient reduces average latency by {reduction:.1f}% vs Dijkstra "
            f"({d_mean:.2f} -> {g_mean:.2f} ms)."
        )
    # Non-overlapping 95% CIs => difference is statistically significant at ~95%.
    if (g_mean + g_ci) < (d_mean - d_ci):
        report_lines.append(
            "The 95% confidence intervals do NOT overlap, so this improvement is "
            "statistically significant at the 95% level."
        )
    else:
        report_lines.append(
            "Note: the 95% confidence intervals overlap; collect more seeds before "
            "claiming statistical significance."
        )
    report_lines.append("=" * 88)

    report = "\n".join(report_lines)
    print(report)
    os.makedirs("results", exist_ok=True)
    with open("results/statistical_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print("\nSaved report to results/statistical_report.txt")

    # Machine-readable summary for the dashboard (Results tab / headline cards).
    import json
    key_unit = {
        "Avg Latency (ms)": ("latency", "ms"), "P95 Latency (ms)": ("p95", "ms"),
        "Congestion Ratio": ("congestion", "%"), "Fairness (Jain)": ("fairness", ""),
        "Packet Loss": ("loss", "%"),
    }
    stats_json = {
        "seeds": num_seeds,
        "scenario": "4x4 grid · hotspot · 12 flows @ 60 Mbps · 80 s",
        "algorithms": algorithms,
        "metrics": [],
        "headline": {
            "metric": "Average latency", "from": "Dijkstra", "to": "GPAR-Gradient",
            "from_mean": d_mean, "to_mean": g_mean,
            "reduction_pct": ((d_mean - g_mean) / d_mean * 100) if d_mean else 0.0,
            "significant": (g_mean + g_ci) < (d_mean - d_ci),
        },
    }
    for label, accessor, is_pct, lower_better in METRICS:
        k, unit = key_unit[label]
        stats_json["metrics"].append({
            "key": k, "label": label, "unit": unit, "pct": is_pct,
            "lower_better": lower_better,
            "values": {alg: {"mean": aggregated[label][alg][0],
                             "ci": aggregated[label][alg][1]} for alg in algorithms},
        })
    with open("results/statistical.json", "w", encoding="utf-8") as f:
        json.dump(stats_json, f, indent=2)
    print("Saved machine-readable summary to results/statistical.json")

    # Bar charts with error bars (2x3 grid; last cell hidden)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    colors = ['#e74c3c', '#e67e22', '#3498db', '#2ecc71']

    for idx, (label, accessor, is_pct, lower_better) in enumerate(METRICS):
        ax = axes[idx]
        means = [aggregated[label][alg][0] * (100 if is_pct else 1) for alg in algorithms]
        cis = [aggregated[label][alg][1] * (100 if is_pct else 1) for alg in algorithms]
        bars = ax.bar(range(len(algorithms)), means, yerr=cis, capsize=6,
                      color=colors, alpha=0.85, edgecolor='black')
        ax.set_xticks(range(len(algorithms)))
        ax.set_xticklabels(algorithms, rotation=20, ha='right', fontsize=9)
        unit = "%" if is_pct else ""
        ax.set_ylabel(label + (" (%)" if is_pct else ""), fontsize=10)
        direction = "lower is better" if lower_better else "higher is better"
        ax.set_title(f"{label}  ({direction})", fontsize=11, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{m:.1f}{unit}", ha='center', va='bottom', fontsize=8)

    # Hide the unused 6th axis and add a caption there.
    axes[-1].axis('off')
    axes[-1].text(0.5, 0.5,
                  f"Error bars: 95% CI\nover {num_seeds} seeds\n4x4 grid, hotspot traffic",
                  ha='center', va='center', fontsize=12, style='italic')

    fig.suptitle(f"GPAR vs Baselines - Mean +/- 95% CI over {num_seeds} seeds",
                 fontsize=15, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig("results/statistical_comparison.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("Saved plot to results/statistical_comparison.png")


if __name__ == "__main__":
    main()
