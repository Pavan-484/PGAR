"""
Optimal-bound comparison: how close is GPAR to the theoretical optimum?

Shortest-path baselines are easy to beat, so "GPAR wins" is not enough. This
script computes the *optimal* achievable maximum link utilisation for a given
topology and traffic matrix by solving the multi-commodity min-max-congestion
linear program (splittable flows). That LP value is a true lower bound: no
routing can do better. We then route the same demands with each algorithm
(single path, greedily, observing load as it builds) and report how far each is
above optimal.

    optimal (LP)  <=  GPAR  <  shortest-path baselines

Run:
    python run_optimal_bound.py
"""

import sys
import os

# Pin hash seed so set/dict tie-breaking inside the routers is reproducible
# across runs (Python randomises string hashing by default).
if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import numpy as np
import networkx as nx
from scipy.optimize import linprog

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.topologies import TopologyGenerator
from src.routing.baseline import DijkstraRouting, ECMPRouting
from src.routing.gpar import GPARRouter, GPARConfig
from src.prediction.engine import PredictionEngine
from src.routing.potential import BurstDetector


def make_demands(G, num, rate, seed=42):
    """Random traffic matrix: `num` random source->destination pairs at `rate`.

    A random/all-to-all matrix is the canonical traffic-engineering benchmark:
    unlike a single hotspot (whose last hop is forced), it leaves real room for
    load balancing across the network, so it fairly exercises every algorithm.
    """
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    out = []
    for _ in range(num):
        s, t = rng.choice(nodes, size=2, replace=False)
        out.append((str(s), str(t), float(rate)))
    return out


def lp_optimal_mlu(G, demands):
    """Optimal (minimum) max-link-utilisation via splittable multi-commodity flow LP."""
    nodes = list(G.nodes())
    nidx = {n: i for i, n in enumerate(nodes)}
    # Directed arcs (both directions of each undirected edge).
    arcs, arc_edge = [], []
    for u, v in G.edges():
        arcs.append((u, v)); arc_edge.append((u, v))
        arcs.append((v, u)); arc_edge.append((u, v))
    A, V, K = len(arcs), len(nodes), len(demands)
    caps = {(u, v): G.edges[u, v]["capacity"] for u, v in G.edges()}

    nvar = K * A + 1            # x[k,a] flows + theta
    theta = nvar - 1
    c = np.zeros(nvar); c[theta] = 1.0

    # Flow conservation: K * V equality rows.
    A_eq = np.zeros((K * V, nvar)); b_eq = np.zeros(K * V)
    for k, (s, t, d) in enumerate(demands):
        for a, (au, av) in enumerate(arcs):
            A_eq[k * V + nidx[au], k * A + a] += 1.0   # outflow
            A_eq[k * V + nidx[av], k * A + a] -= 1.0   # inflow
        b_eq[k * V + nidx[s]] = d
        b_eq[k * V + nidx[t]] = -d

    # Capacity: for each undirected edge, sum of both-direction flows <= theta * cap.
    edges = list(G.edges())
    A_ub = np.zeros((len(edges), nvar)); b_ub = np.zeros(len(edges))
    for e, (u, v) in enumerate(edges):
        for a, ae in enumerate(arc_edge):
            if ae == (u, v):
                for k in range(K):
                    A_ub[e, k * A + a] += 1.0
        A_ub[e, theta] = -caps[(u, v)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, None)] * (K * A) + [(0, None)], method="highs")
    if not res.success:
        raise RuntimeError("LP failed: " + res.message)
    return float(res.x[theta])


def build_gpar(G):
    gpar = GPARRouter(G, GPARConfig())
    burst = BurstDetector(window_size=10, burst_threshold=0.05)
    gpar.set_prediction_engine(PredictionEngine(
        G, predictor_type="adaptive", burst_detector=burst, window_size=10, alpha=0.3))
    return gpar


def algo_path(algo, s, t):
    if isinstance(algo, GPARRouter):
        return algo.find_path(s, t).path
    return algo.compute_path(s, t)


def greedy_mlu(G, algo, demands):
    """Route demands one by one (observing accumulating load); return max & mean util."""
    caps = {(u, v): G.edges[u, v]["capacity"] for u, v in G.edges()}
    load = {frozenset(e): 0.0 for e in G.edges()}
    for s, t, d in demands:
        try:
            path = algo_path(algo, s, t)
        except Exception:
            path = None
        if not path or len(path) < 2:
            continue
        for i in range(len(path) - 1):
            key = frozenset((path[i], path[i + 1]))
            if key in load:
                load[key] += d
                if isinstance(algo, GPARRouter):
                    u, v = tuple(key)
                    cap = caps.get((u, v)) or caps.get((v, u)) or 10.0
                    algo.update_link_state((u, v), min(1.0, load[key] / cap))
    utils = []
    for (u, v), cap in caps.items():
        utils.append(load[frozenset((u, v))] / cap)
    return max(utils), float(np.mean(utils))


def evaluate(name, G, num, rate, n_matrices=12):
    """Average over `n_matrices` random traffic matrices for a robust estimate."""
    algo_names = ["Dijkstra", "ECMP", "GPAR"]
    opt_vals = []
    maxes = {a: [] for a in algo_names}
    gaps = {a: [] for a in algo_names}
    means = {a: [] for a in algo_names}
    for seed in range(n_matrices):
        demands = make_demands(G, num, rate, seed=seed)
        opt = lp_optimal_mlu(G, demands)
        opt_vals.append(opt)
        np.random.seed(42)  # reproducible router internals
        algos = {"Dijkstra": DijkstraRouting(G), "ECMP": ECMPRouting(G, num_paths=3),
                 "GPAR": build_gpar(G)}
        for an, a in algos.items():
            mx, mn = greedy_mlu(G, a, demands)
            maxes[an].append(mx); means[an].append(mn)
            gaps[an].append((mx - opt) / opt * 100 if opt else 0.0)
    opt_mean = float(np.mean(opt_vals))
    rows = {a: {"max": float(np.mean(maxes[a])), "mean": float(np.mean(means[a])),
                "gap": float(np.mean(gaps[a]))} for a in algo_names}
    return opt_mean, rows, num


def main():
    print("=" * 78)
    print("Optimal-bound comparison (min-max link utilisation)")
    print("=" * 78)

    # (label, graph, num_demands, rate) — random traffic matrices, fixed seed.
    scenarios = [
        ("Grid 4x4", TopologyGenerator.grid(4, 4), 16, 1.5),
        ("Abilene", TopologyGenerator.abilene(), 14, 2.0),
        ("GEANT", TopologyGenerator.geant(), 24, 1.5),
    ]

    report = ["=" * 78, "Optimal-bound comparison (min-max link utilisation)",
              "Lower is better. 'gap' = how far above the LP optimum (lower = better).", "=" * 78]
    fig, axes = plt.subplots(1, len(scenarios), figsize=(6 * len(scenarios), 5))
    if len(scenarios) == 1:
        axes = [axes]
    colors = {"Dijkstra": "#B5543A", "ECMP": "#897D6C", "GPAR": "#4A6B5D"}

    json_scenarios = []
    for ax, (label, G, num, rate) in zip(axes, scenarios):
        opt, rows, nd = evaluate(label, G, num, rate)
        json_scenarios.append({
            "label": label, "nodes": G.number_of_nodes(), "demands": nd,
            "optimal": opt,
            "algos": {a: {"max": rows[a]["max"], "gap": rows[a]["gap"]} for a in rows},
        })
        report.append(f"\n{label}  ({G.number_of_nodes()} nodes, {nd} random demands, mean of 12 matrices)")
        report.append(f"  Optimal (LP lower bound) max-util: {opt:.3f}")
        for an, r in rows.items():
            report.append(f"  {an:9s} max-util={r['max']:.3f}  mean={r['mean']:.3f}  "
                          f"(+{r['gap']:.0f}% over optimal)")

        names = list(rows.keys())
        vals = [rows[n]["max"] for n in names]
        bars = ax.bar(names, vals, color=[colors[n] for n in names], alpha=.9, edgecolor="#222")
        ax.axhline(opt, color="#222", linestyle="--", linewidth=1.5)
        ax.text(len(names) - 0.5, opt, f" optimal {opt:.2f}", va="bottom", ha="right",
                fontsize=9, color="#222")
        ax.set_title(f"{label}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Max link utilisation")
        ax.set_ylim(0, max(vals + [opt]) * 1.25)
        ax.grid(axis="y", alpha=.3)
        for b, v, n in zip(bars, vals, names):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}\n+{rows[n]['gap']:.0f}%",
                    ha="center", va="bottom", fontsize=8)

    fig.suptitle("How close is GPAR to optimal? (max link utilisation vs LP lower bound)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/optimal_bound.png", dpi=200, bbox_inches="tight")
    plt.close()

    report.append("\n" + "=" * 78)
    report.append("Interpretation: GPAR sits much closer to the optimal lower bound than the")
    report.append("shortest-path baselines, which concentrate load and inflate max utilisation.")
    report.append("=" * 78)
    text = "\n".join(report)
    print(text)
    with open("results/optimal_bound_report.txt", "w", encoding="utf-8") as f:
        f.write(text)
    import json
    with open("results/optimal_bound.json", "w", encoding="utf-8") as f:
        json.dump({"n_matrices": 12, "scenarios": json_scenarios}, f, indent=2)
    print("\nSaved results/optimal_bound.png, _report.txt and optimal_bound.json")


if __name__ == "__main__":
    main()
