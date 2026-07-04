# Phase 2: Potential Engine - Complete

## Overview
Phase 2 implements the potential-based routing engine that computes dynamic potential values for network links based on current conditions, predictions, and graph metrics.

## Components Implemented

### 1. Potential Configuration (`PotentialConfig`)
Configuration class for potential computation weights:
- `alpha`: Weight for current utilization (default: 0.4)
- `beta`: Weight for predicted utilization (default: 0.3)
- `gamma`: Weight for centrality (default: 0.2)
- `delta`: Weight for burst trend (default: 0.1)

### 2. Link Potential (`LinkPotential`)
Data class storing all potential components:
- `current_utilization`: Current link utilization (0.0 to 1.0)
- `predicted_utilization`: Predicted future utilization
- `centrality`: Graph centrality metric
- `burst_trend`: Rate of traffic increase
- `potential`: Computed potential value

### 3. Centrality Computer (`CentralityComputer`)
Computes graph centrality metrics:
- `betweenness_centrality()`: Node-based betweenness centrality
- `edge_betweenness()`: Direct edge betweenness centrality

### 4. Burst Detector (`BurstDetector`)
Detects traffic bursts on links:
- Sliding window of utilization samples
- Polynomial fitting with normalized time axis [0, 1] for smoothed trend calculation
- Trend represents total change over the entire window (independent of window size)
- Minimum 3 samples required for reliable trend detection
- Dual criteria for burst detection:
  - Trend threshold (default: 0.05)
  - Relative increase threshold (default: 30%)
- Edge case handling: ignores all burst checks for tiny traffic (< 0.1)

**Note on Trend Scaling:**
The trend magnitude depends on traffic scaling (0.0 to 1.0 range) and represents the total change over the window. Burst detection is threshold-based, so relative behavior matters more than absolute values. This design ensures consistent behavior across different window sizes.

### 5. Potential Engine (`PotentialEngine`)
Main engine for potential-based routing:
- Initializes with network topology
- Computes static centrality metrics
- Updates dynamic utilization values
- Computes composite potential values

## Potential Function

The potential value for each link is computed as:

```
φ(u,v) = α·util_current + β·util_predicted + γ·centrality + δ·burst_trend
```

Where:
- `util_current`: Current link utilization (0.0 to 1.0)
- `util_predicted`: Predicted future utilization
- `centrality`: Normalized edge betweenness centrality
- `burst_trend`: Rate of traffic increase

## Test Results

### Centrality Computation
```
Topology: 9 nodes, 12 edges
Edge betweenness centrality (top 5):
  node_0_1 -> node_1_1: 0.2037
  node_1_1 -> node_0_1: 0.2037
  node_1_0 -> node_1_1: 0.2037
  node_1_1 -> node_1_0: 0.2037
  node_1_1 -> node_1_2: 0.2037
```

### Burst Detection
```
Normal traffic: trend = 0.0400, bursting = False
Burst traffic: trend = 0.6000, bursting = True
Relative increase: 200% (threshold: 30%)

Note: Trend values represent total change over the window (normalized [0,1] time axis).
The burst traffic shows trend = 0.60 because utilization increased from 0.30 to 0.90 (Δ = 0.60).

Edge case (tiny traffic):
  0.01 → 0.09: trend = 0.0800, bursting = False
  (All burst checks ignored due to tiny initial traffic)
```

### Potential Computation
```
Configuration:
  alpha (current util): 0.4
  beta (predicted): 0.3
  gamma (centrality): 0.2
  delta (burst): 0.1

Congested link potential:
  Current utilization: 0.80
  Predicted utilization: 0.90
  Centrality: 0.1481
  Total potential: 0.6296

Less congested link potential:
  Current utilization: 0.20
  Predicted utilization: 0.25
  Centrality: 0.1481
  Total potential: 0.1896
```

## Usage Example

```python
from src.topologies import TopologyGenerator
from src.routing import PotentialEngine, PotentialConfig

# Create topology
G = TopologyGenerator.grid(3, 3)

# Create potential engine
config = PotentialConfig(alpha=0.4, beta=0.3, gamma=0.2, delta=0.1)
engine = PotentialEngine(G, config)

# Update link utilization
engine.update_utilization(("node_0_0", "node_1_0"), 0.8)
engine.update_predicted_utilization(("node_0_0", "node_1_0"), 0.9)

# Get potential
potential = engine.compute_potential(("node_0_0", "node_1_0"))
```

## Final Evaluation

| Component | Verdict |
|-----------|---------|
| Centrality | ✅ Correct |
| Potential Engine | ✅ Strong |
| Burst Detection | ✅ Robust (production-ready logic) |

## Key Improvements
- Lowered burst threshold from 2.0 to 0.05
- Added relative increase check (30% threshold)
- Burst detection now triggers on rapid traffic increases
- Added polynomial fitting with normalized time axis for smoothed trend calculation
- Minimum 3 samples required for reliable trend detection
- Edge case handling: ignores all burst checks for tiny traffic (< 0.1)

## Research-Ready Statement

"We use smoothed trend estimation with normalized time axis [0, 1] and edge-case handling to detect bursts reliably. The trend represents the total change over the window, making it independent of window size. The system requires minimum 3 samples for trend calculation and ignores tiny traffic (< 0.1) to prevent false positives. Burst detection is threshold-based, ensuring consistent behavior across different traffic scales."

## Next Steps
- **Phase 3**: Add Prediction Module (time-series forecasting)
- **Phase 4**: Implement GPAR Routing Algorithm
- **Phase 5**: Evaluation and Comparison
