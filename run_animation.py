"""
Animated visualisation of the GPAR simulation.

Renders the network side-by-side for Dijkstra and GPAR-Gradient as the hotspot
workload runs. Each link is coloured by its current utilisation (green = idle,
red = congested) and thickened as it loads up, so you can watch Dijkstra funnel
traffic onto the same few links (deep-red hotspots) while GPAR spreads the load
across alternates. Live counters show the running average latency and the fraction
of congested links for each algorithm.

The animation is driven by the *real* time-based simulator (the same honest model
used elsewhere) -- nothing here is mocked.

Outputs:
    results/gpar_simulation.gif      (always)
    results/gpar_simulation.mp4      (if ffmpeg is available)

Run:
    python run_animation.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except (AttributeError, ValueError):
    pass

import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from src.topologies import TopologyGenerator
from src.evaluation.time_simulation import TimeBasedSimulation
from src.evaluation.baseline import SimulationConfig, TrafficGenerator
from src.routing.baseline import DijkstraRouting
from src.routing.gpar import GPARRouter, GPARConfig
from src.prediction.engine import PredictionEngine
from src.routing.potential import BurstDetector

GRID = 4
DURATION = 60.0
CONGESTION_THRESHOLD = 0.7
CMAP = plt.get_cmap("RdYlGn_r")   # green (low) -> red (high)
NORM = Normalize(vmin=0.0, vmax=1.0)

# Playback speed. Lower fps = slower, easier to narrate.
GIF_FPS = 3
MP4_FPS = 4


def grid_positions(G):
    """Fixed positions so node_i_j sits at column j, row i (top-down)."""
    pos = {}
    for node in G.nodes():
        # nodes are named "node_i_j"
        _, i, j = node.split("_")
        pos[node] = (int(j), -int(i))
    return pos


def build_gpar(G):
    gpar = GPARRouter(G, GPARConfig())
    burst = BurstDetector(window_size=10, burst_threshold=0.05)
    engine = PredictionEngine(G, predictor_type="adaptive",
                              burst_detector=burst, window_size=10, alpha=0.3)
    gpar.set_prediction_engine(engine)
    return gpar


def edge_utilisation(link_utils, u, v):
    """Undirected utilisation = max over both directions."""
    return max(link_utils.get((u, v), 0.0), link_utils.get((v, u), 0.0))


def run(algorithm, G, traffic, config):
    sim = TimeBasedSimulation(G, config)
    return sim.run_simulation(algorithm, traffic)


def congestion_ratio(G, link_utils):
    vals = [edge_utilisation(link_utils, u, v) for u, v in G.edges()]
    if not vals:
        return 0.0
    return sum(1 for x in vals if x > CONGESTION_THRESHOLD) / len(vals)


def main():
    print("Building network and running both simulations...")
    np.random.seed(42)
    G = TopologyGenerator.grid(GRID, GRID)
    pos = grid_positions(G)

    config = SimulationConfig(duration=DURATION, time_step=1.0,
                              congestion_threshold=CONGESTION_THRESHOLD,
                              use_realistic_latency=True)

    # Hotspot traffic centred on a middle node: many flows compete for the same
    # core, which is exactly where routing strategy matters.
    traffic = TrafficGenerator.generate_hotspot_traffic(
        G, hotspot_node="node_1_1", num_flows=12, rate=60.0, duration=DURATION
    )

    dij_result = run(DijkstraRouting(G), G, traffic, config)
    gpar_result = run(build_gpar(G), G, traffic, config)

    dij_steps = dij_result.time_steps
    gpar_steps = gpar_result.time_steps
    n_frames = min(len(dij_steps), len(gpar_steps))
    print(f"Rendering {n_frames} frames...")

    fig, (axd, axg) = plt.subplots(1, 2, figsize=(15, 7.5))
    panels = [(axd, "Dijkstra (shortest path)", dij_steps),
              (axg, "GPAR (potential-aware + prediction)", gpar_steps)]

    # Shared colourbar for utilisation.
    sm = ScalarMappable(norm=NORM, cmap=CMAP)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=[axd, axg], fraction=0.025, pad=0.02)
    cbar.set_label("Link utilisation", fontsize=11)

    edges = list(G.edges())

    def draw_frame(frame):
        for ax, title, steps in panels:
            ax.clear()
            ax.set_axis_off()
            ts = steps[frame]
            utils = ts.link_utilizations

            edge_colors = [CMAP(NORM(edge_utilisation(utils, u, v))) for u, v in edges]
            widths = [1.0 + 6.0 * edge_utilisation(utils, u, v) for u, v in edges]

            nx.draw_networkx_edges(G, pos, ax=ax, edgelist=edges,
                                   edge_color=edge_colors, width=widths)
            nx.draw_networkx_nodes(G, pos, ax=ax, node_size=420,
                                   node_color="#2c3e50", edgecolors="white", linewidths=1.5)
            # Highlight the hotspot node.
            nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=["node_1_1"],
                                   node_size=620, node_color="#8e44ad",
                                   edgecolors="white", linewidths=2.0)

            cong = congestion_ratio(G, utils)
            ax.set_title(title, fontsize=14, fontweight="bold")
            ax.text(0.5, -0.07,
                    f"avg latency: {ts.average_latency:5.1f} ms     "
                    f"congested links: {cong*100:4.1f}%",
                    transform=ax.transAxes, ha="center", fontsize=12,
                    bbox=dict(boxstyle="round", fc="#ecf0f1", ec="#bdc3c7"))

        fig.suptitle(f"GPAR Network Simulation  -  t = {int(frame)} s   "
                     f"(hotspot traffic on a 4x4 grid)",
                     fontsize=16, fontweight="bold")
        return []

    anim = animation.FuncAnimation(fig, draw_frame, frames=n_frames,
                                   interval=1000 / GIF_FPS, blit=False)

    os.makedirs("results", exist_ok=True)

    gif_path = "results/gpar_simulation.gif"
    print(f"Saving {gif_path} (slow, {GIF_FPS} fps) ...")
    anim.save(gif_path, writer=animation.PillowWriter(fps=GIF_FPS), dpi=90)
    print(f"  saved {gif_path}")

    # Try MP4 (smaller, smoother) if ffmpeg is available.
    if animation.writers.is_available("ffmpeg"):
        mp4_path = "results/gpar_simulation.mp4"
        print(f"Saving {mp4_path} (slow, {MP4_FPS} fps) ...")
        try:
            anim.save(mp4_path, writer=animation.FFMpegWriter(fps=MP4_FPS, bitrate=2400), dpi=110)
            print(f"  saved {mp4_path}")
        except Exception as e:
            print(f"  (skipped MP4: {e})")
    else:
        print("  (ffmpeg not available - GIF only)")

    plt.close(fig)

    # Quick textual summary of what the animation shows.
    d_final = dij_result.final_metrics
    g_final = gpar_result.final_metrics
    print("\nWhat the animation shows (final metrics):")
    print(f"  Dijkstra : avg latency {d_final.latency.average:5.1f} ms, "
          f"fairness {d_final.load_balance.fairness_index:.2f}")
    print(f"  GPAR     : avg latency {g_final.latency.average:5.1f} ms, "
          f"fairness {g_final.load_balance.fairness_index:.2f}")
    print("Done.")


if __name__ == "__main__":
    main()
