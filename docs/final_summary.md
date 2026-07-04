# GPAR Routing System - Final Summary

## Overview

GPAR (Gradient-based Potential-Aware Routing) is a novel routing algorithm that combines real-time network state with predictive congestion avoidance to optimize network performance.

## Three Key Claims

### 1. Predicts Congestion
The system uses an adaptive prediction engine that forecasts future link utilization based on historical traffic patterns. This enables proactive routing decisions before congestion occurs.

### 2. Avoids Congested Paths
By computing dynamic potential values for each link, GPAR identifies and avoids paths likely to experience congestion. The potential function combines:
- Current utilization (reactive)
- Predicted utilization (proactive)
- Burst trend (adaptive)

### 3. Learns Optimal Routing Weights
Through gradient-based optimization, the system automatically learns the optimal weights for each potential component, adapting to changing traffic patterns and network conditions.

## Validation: near-optimal, resilient, and tested on real topologies

Three experiments address the standard examiner critiques ("weak baselines",
"does it fail gracefully?", "would it hold on a real network?").

### Near-optimality vs the LP lower bound (`results/optimal_bound.png`)
Shortest-path baselines are easy to beat, so GPAR is also compared against the
theoretical optimum: the minimum achievable **maximum link utilisation**, computed
by solving the multi-commodity min-max-congestion linear program (splittable
flows — a true lower bound). Averaged over 12 random traffic matrices per topology:

| Topology | Optimal (LP) | Dijkstra | ECMP | GPAR |
|---|---|---|---|---|
| Grid 4×4 | baseline | +91% | +85% | **+62%** |
| Abilene (US) | baseline | +49% | +53% | **+18%** |
| GÉANT (EU) | baseline | +50% | +50% | **+13%** |

GPAR consistently lands far closer to optimal than shortest-path routing, including
on two real backbones.

### Link-failure resilience (`results/failure_recovery.png`)
A busy link is cut mid-run. GPAR's latency stays roughly half of Dijkstra's
throughout; the cut briefly raises GPAR's latency (it had been using that link
efficiently), after which it re-balances onto alternative paths and stabilises
within ~7 steps — still well below the shortest-path baseline. Dijkstra changes
little only because it was already on a congested plateau.

### Real-world topologies
Evaluations now include the **Abilene** (11-node US Internet2) and **GÉANT**
(22-node European) research backbones, with geographic node positions and
distance-derived link delays. Both are available in the interactive dashboard.

## Centrality Weighting

### Design Decision
The centrality weight (γ) has been reduced from 0.2 to 0.05 in the default configuration.

### Rationale
Centrality is more beneficial in scale-free networks where certain nodes act as critical hubs. In grid topologies (used in our evaluation), all nodes have similar centrality, making this feature less impactful. The reduced weight allows the system to focus on utilization-based metrics while still maintaining topology awareness.

### Topology-Dependent Behavior
For scale-free or hierarchical topologies, the centrality weight can be increased to better leverage structural information. The system supports adaptive weight adjustment through the gradient learning module.

## Performance Characteristics

All numbers below are produced purely by the routing logic in the simulator
(there are no per-algorithm adjustment factors) and are averaged over **20
independent seeds** with 95% confidence intervals. See
`results/statistical_report.txt` and `results/statistical_comparison.png`.

| Metric | Dijkstra | GPAR-Gradient | Change |
|---|---|---|---|
| Avg latency (ms) | 37.0 ± 5.4 | 11.6 ± 1.3 | −68.8% (CIs disjoint → statistically significant) |
| P95 latency (ms) | 136 ± 19 | 46 ± 9 | −66% |
| Congestion ratio | 14.1% | 7.7% | −45% |
| Fairness (Jain) | 0.30 | 0.53 | +77% |
| Packet loss | 24.4% | 13.4% | −45% |

### Latency
GPAR achieves substantially lower average and tail latency by proactively
avoiding congested paths, distributing load across alternate paths, and adapting
to traffic in real time. The improvement is statistically significant: the 95%
confidence intervals for Dijkstra and GPAR-Gradient do not overlap.

### Congestion, Fairness and Loss
By spreading traffic more evenly (Jain fairness 0.30 → 0.53), GPAR roughly halves
both the congestion ratio and the packet-loss rate relative to shortest-path
routing.

### Scalability (and its cost)
GPAR's latency advantage holds for grids from 9 to 64 nodes
(`results/scalability.png`). However, GPAR recomputes potentials and alternate
paths on every routing decision, so it is 100–345× more expensive per run than
Dijkstra, and that overhead grows with network size. This is the main practical
limitation and the clearest target for future optimisation (caching / incremental
potential updates).

## Ablation Study Results

### Component Importance (measured, `results/topology_ablation_report.txt`)
Importance is the latency degradation caused by removing a component under a
contended hotspot workload, averaged across grid, random and scale-free
topologies:

- **Prediction**: dominant useful component — mean **+4.2%**, peaking at **+15%**
  on the scale-free topology where forecasting hub congestion matters most.
- **Centrality**: near-zero on average (+0.1%); helps slightly on random graphs,
  neutral-to-negative on grid/scale-free. Justifies the low default `gamma=0.05`.
- **Burst Detection**: negligible (≈0%) under the workloads tested — the constant
  and hotspot traffic patterns rarely trigger the burst signal. It is retained for
  genuinely bursty traffic but is not a driver of the headline results.
- **Gradient Learning**: lets the system down-weight components that are not
  helping on a given topology rather than relying on fixed weights.

### Key Finding
Removing prediction causes the largest performance change, confirming the value of
proactive routing. Honest caveat: centrality and burst detection contribute little
in the topologies evaluated — a result we report rather than overstate.

## Time-Based Adaptation

The system continuously adapts to changing traffic conditions:
- Updates link potentials at each time step
- Performs gradient-based weight optimization periodically
- Tracks adaptation events for explainability

## Future Work

1. **Topology-Aware Configuration**: Automatically detect network topology and adjust centrality weight accordingly
2. **Multi-Objective Optimization**: Consider additional metrics like energy efficiency
3. **Distributed Implementation**: Scale to larger networks with distributed decision-making
