# GPAR — Gradient-based Potential-Aware Routing

GPAR is a congestion-aware network routing framework that combines real-time link
utilisation, a potential-based cost function, traffic prediction, and gradient-based
weight learning to make proactive, load-balancing routing decisions. It is evaluated
against classical shortest-path baselines (Dijkstra, Bellman-Ford) in an event-style
network simulator.

## Key idea

Each link is assigned a dynamic **potential**

```
phi = alpha * U + beta * U_hat + gamma * C + delta * B
```

where `U` is current utilisation, `U_hat` is predicted utilisation, `C` is structural
centrality and `B` is a burst-trend signal. Routes are computed by minimising the sum
of potentials along a path (Dijkstra over potential weights), and the weights
`(alpha, beta, gamma, delta)` are tuned online by gradient descent on a latency +
congestion + load-imbalance loss.

## Results (headline)

Averaged over **20 independent random seeds** on a 4x4 grid under a hotspot workload,
with 95% confidence intervals (see `results/statistical_report.txt`):

| Metric | Dijkstra | GPAR-Gradient | Change |
|---|---|---|---|
| Avg latency (ms) | 37.0 ± 5.4 | **11.6 ± 1.3** | **−68.8%** (CIs disjoint → significant) |
| P95 latency (ms) | 136 ± 19 | **46 ± 9** | −66% |
| Congestion ratio | 14.1% | **7.7%** | −45% |
| Fairness (Jain) | 0.30 | **0.53** | +77% |
| Packet loss | 24.4% | **13.4%** | −45% |

GPAR's advantage holds across network sizes from 9 to 64 nodes (`results/scalability.png`),
**but** GPAR is 100–345× more expensive per run than Dijkstra and that overhead grows
with network size — an honest scalability limitation discussed in
`results/scalability_report.txt`.

**Near-optimal, not just better than naive.** Against the LP optimum (minimum
achievable max-link-utilisation, a true lower bound), averaged over 12 random
traffic matrices: GPAR is within **+13–62%** of optimal while the shortest-path
baselines sit at **+50–91%** — on grid, **Abilene** and **GÉANT** alike
(`results/optimal_bound.png`).

**Resilient to failure.** When a busy link is cut mid-run, GPAR re-balances onto
alternative paths and stabilises within a few steps, staying well below the
shortest-path baseline throughout (`results/failure_recovery.png`).

> **Note on integrity:** all metrics are produced purely by the routing logic in the
> simulator. There are no per-algorithm "adjustment" factors. Every experiment is seeded
> (`seed=42` for single runs; seeds `0..N-1` for the statistical run) and is fully
> reproducible.

## Installation

```bash
python -m pip install -r requirements.txt
```

Requires Python 3.10+ (numpy, networkx, matplotlib, pytest).

## Running the experiments

| Command | What it produces |
|---|---|
| `python run_dashboard.py` | **Interactive live dashboard** at http://127.0.0.1:8000 — pick a scenario, run it, and play/scrub the simulation with live congestion, GPAR reroutes, and a latency chart. Best for a live demo. |
| `python run_statistical_evaluation.py` | **Main result.** 20-seed comparison with 95% CIs → `results/statistical_*` |
| `python run_evaluation.py` | Single-seed headline comparison + all comparison plots |
| `python run_time_analysis.py` | Latency/congestion/adaptation over time → `results/time_*`, `adaptation_events.png` |
| `python run_topology_ablation.py` | Per-component importance across grid/random/scale-free → `results/topology_*` |
| `python run_scalability.py` | Latency & runtime vs network size → `results/scalability*` |
| `python run_optimal_bound.py` | **Near-optimality:** each algorithm vs the LP min-max-utilisation optimum on grid, Abilene & GÉANT → `results/optimal_bound*` |
| `python run_failure_experiment.py` | **Resilience:** latency through a mid-run link failure, Dijkstra vs GPAR → `results/failure_recovery*` |
| `python run_animation.py` | **Animated demo** of the live simulation, Dijkstra vs GPAR → `results/gpar_simulation.gif` / `.mp4` |
| `python run_animation_single.py` | **Single-network demo** of GPAR adapting live, with proactive-reroute markers + event log → `results/gpar_single_network.gif` / `.mp4` |
| `python -m pytest` | Unit tests |

## Project structure

```
src/
  topologies/       grid, random (Erdos-Renyi), scale-free (Barabasi-Albert),
                    and real backbones: Abilene (US), GÉANT (EU)
  traffic/          traffic generators
  simulation/       event-driven simulation engine
  prediction/       SMA / exponential-smoothing / linear-regression predictors + adaptive engine
  routing/
    potential.py    potential engine (utilisation, centrality, burst detection)
    gpar.py         GPAR router (potential-weighted Dijkstra, Yen k-shortest alt paths)
    gradient_learning.py  online weight learning
    baseline.py     Dijkstra / Bellman-Ford / ECMP / Random
  evaluation/
    metrics.py      latency / throughput / congestion / load-balance / reliability metrics
    baseline.py     BaselineComparator + traffic patterns
    time_simulation.py   time-based (dynamic-traffic) simulation
    ablation.py     ablation-study framework
    visualization.py plotting
results/            generated plots and text reports
docs/               phase summaries and final write-up
```

## Honest limitations

- **Component contribution is uneven.** Ablation (`results/topology_ablation_report.txt`)
  shows *prediction* is the dominant useful component (mean +4.2% latency, up to +15% on
  scale-free), while *centrality* and *burst detection* are negligible on uniform grid /
  Erdos-Renyi topologies. The default `gamma=0.05` reflects this.
- **Computational cost.** GPAR recomputes potentials and alternate paths per flow per
  time step; runtime grows super-linearly with network size.
- **Gradient learning** optimises a surrogate loss rather than back-propagating through
  routing outcomes; it is best described as guided online weight tuning, not deep RL.
- The simulator uses an abstract utilisation/queueing model, not packet-level ns-3-style
  simulation.
