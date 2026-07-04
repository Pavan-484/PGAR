"""
Single-network animated demo of GPAR's live adaptation.

Shows ONE network (GPAR) running over time. Links are coloured by utilisation
(green = idle, red = congested). Whenever GPAR makes a *proactive reroute* -- it
predicts a link on a flow's current path is about to congest and moves the flow
onto a fresh path -- the new path is flashed in magenta and the event is logged
in the side panel. Running counters track how many proactive reroutes and normal
path changes have happened.

This is driven by the real time-based simulator: the highlighted reroutes are the
actual decisions GPAR made (from result.adaptation_events), not staged.

Output:
    results/gpar_single_network.gif
    results/gpar_single_network.mp4   (if ffmpeg is available)

Run:
    python run_animation_single.py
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
from matplotlib.gridspec import GridSpec
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from src.topologies import TopologyGenerator
from src.evaluation.time_simulation import TimeBasedSimulation
from src.evaluation.baseline import SimulationConfig, TrafficGenerator
from src.routing.gpar import GPARRouter, GPARConfig
from src.prediction.engine import PredictionEngine
from src.routing.potential import BurstDetector

GRID = 4
DURATION = 60.0
CONGESTION_THRESHOLD = 0.7
CMAP = plt.get_cmap("RdYlGn_r")
NORM = Normalize(vmin=0.0, vmax=1.0)
REROUTE_COLOR = "#d81b9a"     # magenta for proactive reroutes

# Playback speed. Lower fps = slower, easier to narrate. At GIF_FPS=3 each
# simulation second is shown for ~0.33 s, so the 60 s sim plays over ~20 s.
GIF_FPS = 3                   # frames per second in the saved GIF
MP4_FPS = 4                   # frames per second in the saved MP4
HIGHLIGHT_WINDOW = 4          # frames a reroute stays highlighted (longer = more visible)


def grid_positions(G):
    pos = {}
    for node in G.nodes():
        _, i, j = str(node).split("_")
        pos[node] = (int(j), -int(i))
    return pos


def edge_util(link_utils, u, v):
    return max(link_utils.get((u, v), 0.0), link_utils.get((v, u), 0.0))


def path_edges(path):
    return [(str(path[i]), str(path[i + 1])) for i in range(len(path) - 1)]


def short(node):
    """node_i_j -> 'i,j' for compact on-graph labels."""
    _, i, j = str(node).split("_")
    return f"{i},{j}"


def main():
    print("Running GPAR simulation...")
    np.random.seed(42)
    G = TopologyGenerator.grid(GRID, GRID)
    pos = grid_positions(G)

    config = SimulationConfig(duration=DURATION, time_step=1.0,
                              congestion_threshold=CONGESTION_THRESHOLD,
                              use_realistic_latency=True)
    traffic = TrafficGenerator.generate_hotspot_traffic(
        G, hotspot_node="node_1_1", num_flows=12, rate=60.0, duration=DURATION
    )

    gpar = GPARRouter(G, GPARConfig())
    burst = BurstDetector(window_size=10, burst_threshold=0.05)
    gpar.set_prediction_engine(PredictionEngine(
        G, predictor_type="adaptive", burst_detector=burst, window_size=10, alpha=0.3))

    result = TimeBasedSimulation(G, config).run_simulation(gpar, traffic)
    steps = result.time_steps
    n_frames = len(steps)

    # Map each flow to its (source, destination) so we can label reroutes.
    flow_endpoints = {p.name: (str(p.source), str(p.destination)) for p in traffic}

    # Index proactive reroute events by integer timestep.
    events_by_t = {}
    for ev in result.adaptation_events:
        if ev.get("reason") == "proactive":
            events_by_t.setdefault(int(ev["time"]), []).append(ev)

    print(f"Rendering {n_frames} frames "
          f"({len(result.adaptation_events)} adaptation events, "
          f"{sum(len(v) for v in events_by_t.values())} proactive)...")

    edges = list(G.edges())

    fig = plt.figure(figsize=(16, 8))
    gs = GridSpec(1, 2, width_ratios=[2.4, 1.05], wspace=0.28)
    ax_net = fig.add_subplot(gs[0])
    ax_log = fig.add_subplot(gs[1])

    sm = ScalarMappable(norm=NORM, cmap=CMAP)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_net, fraction=0.046, pad=0.01)
    cbar.set_label("Link utilisation", fontsize=11)

    # Precompute, for every frame, the cumulative counters and a snapshot of the
    # event log. This makes draw_frame idempotent -- matplotlib re-runs every frame
    # for each output file (GIF then MP4), so mutating state inside the callback
    # would double-count. Indexing precomputed arrays avoids that entirely.
    all_events_by_t = {}
    for ev in result.adaptation_events:
        all_events_by_t.setdefault(int(ev["time"]), []).append(ev)

    cum_proactive_by_frame = [0] * n_frames
    cum_normal_by_frame = [0] * n_frames
    log_by_frame = [[] for _ in range(n_frames)]
    _p = _n = 0
    _running_log = []
    for f in range(n_frames):
        for ev in all_events_by_t.get(f, []):
            if ev.get("reason") == "proactive":
                _p += 1
                flow = ev["flow"].replace("hotspot_flow_", "F")
                src, dst = flow_endpoints.get(
                    ev["flow"], (str(ev["new_path"][0]), str(ev["new_path"][-1])))
                _running_log.append(f"t={f:>2}s  >> {flow:<3} {short(src)}->{short(dst)}")
            elif ev.get("reason") in ("normal", "load_balance"):
                _n += 1
        cum_proactive_by_frame[f] = _p
        cum_normal_by_frame[f] = _n
        log_by_frame[f] = list(_running_log)
    total_proactive = _p

    def draw_frame(frame):
        ax_net.clear()
        ax_net.set_axis_off()
        ts = steps[frame]
        utils = ts.link_utilizations

        # Base network: links coloured/sized by utilisation.
        edge_colors = [CMAP(NORM(edge_util(utils, u, v))) for u, v in edges]
        widths = [1.0 + 6.0 * edge_util(utils, u, v) for u, v in edges]
        nx.draw_networkx_edges(G, pos, ax=ax_net, edgelist=edges,
                               edge_color=edge_colors, width=widths)

        # Highlight proactive reroutes from the last few frames so they linger.
        active_reroutes = []
        for t in range(max(0, frame - HIGHLIGHT_WINDOW + 1), frame + 1):
            active_reroutes.extend(events_by_t.get(t, []))
        for ev in active_reroutes[:3]:   # cap to avoid clutter
            new_edges = path_edges(ev["new_path"])
            valid = [(u, v) for (u, v) in new_edges if G.has_edge(u, v)]
            if valid:
                nx.draw_networkx_edges(G, pos, ax=ax_net, edgelist=valid,
                                       edge_color=REROUTE_COLOR, width=7.0, alpha=0.9)

        # Source markers for the flows being rerouted (green rings), so the
        # magenta path can be read as "flow F: src -> dst".
        labelled_src = []
        for ev in active_reroutes[:2]:   # cap callouts to keep it readable
            src, dst = flow_endpoints.get(
                ev["flow"], (str(ev["new_path"][0]), str(ev["new_path"][-1])))
            if src in pos and src not in labelled_src:
                labelled_src.append(src)
                nx.draw_networkx_nodes(G, pos, ax=ax_net, nodelist=[src],
                                       node_size=900, node_color="none",
                                       edgecolors="#1e8449", linewidths=3.0)
                flow = ev["flow"].replace("hotspot_flow_", "F")
                x, y = pos[src]
                ax_net.annotate(f"{flow}: {short(src)} -> {short(dst)}",
                                xy=(x, y), xytext=(x, y + 0.34), ha="center",
                                fontsize=10, fontweight="bold", color="#1e8449",
                                bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                          ec="#1e8449", alpha=0.9))

        # Nodes + hotspot.
        nx.draw_networkx_nodes(G, pos, ax=ax_net, node_size=460,
                               node_color="#2c3e50", edgecolors="white", linewidths=1.5)
        nx.draw_networkx_nodes(G, pos, ax=ax_net, nodelist=["node_1_1"],
                               node_size=680, node_color="#8e44ad",
                               edgecolors="white", linewidths=2.0)

        # Compact "i,j" labels on every node + a HOTSPOT tag.
        nx.draw_networkx_labels(G, pos, labels={n: short(n) for n in G.nodes()},
                                ax=ax_net, font_size=8, font_color="white")
        hx, hy = pos["node_1_1"]
        ax_net.annotate("HOTSPOT", xy=(hx, hy), xytext=(hx, hy - 0.40),
                        ha="center", fontsize=10, fontweight="bold", color="#8e44ad")

        # Headroom so callouts above the top row / below the hotspot aren't clipped.
        ax_net.set_xlim(-0.6, GRID - 0.4)
        ax_net.set_ylim(-(GRID - 1) - 0.6, 0.6)

        if active_reroutes:
            ax_net.set_title("GPAR  -  PROACTIVE REROUTE", fontsize=16,
                             fontweight="bold", color=REROUTE_COLOR)
        else:
            ax_net.set_title("GPAR  -  potential-aware routing", fontsize=16,
                             fontweight="bold", color="#2c3e50")

        # Side panel: counters + scrolling log.
        ax_log.clear()
        ax_log.set_axis_off()
        ax_log.set_xlim(0, 1)
        ax_log.set_ylim(0, 1)
        ax_log.text(0.10, 0.97, f"t = {frame} s", fontsize=15, fontweight="bold",
                    va="top")
        cong = (sum(1 for u, v in edges if edge_util(utils, u, v) > CONGESTION_THRESHOLD)
                / max(1, len(edges)))
        ax_log.text(0.10, 0.90,
                    f"avg latency:   {ts.average_latency:5.1f} ms\n"
                    f"congested links: {cong*100:4.1f}%\n"
                    f"proactive reroutes: {cum_proactive_by_frame[frame]}\n"
                    f"normal path changes: {cum_normal_by_frame[frame]}",
                    fontsize=12, va="top", family="monospace")

        ax_log.text(0.10, 0.66, "Event log", fontsize=13, fontweight="bold", va="top")
        recent = log_by_frame[frame][-9:]
        ax_log.text(0.10, 0.60, "\n".join(recent) if recent else "(no reroutes yet)",
                    fontsize=10.5, va="top", family="monospace", color=REROUTE_COLOR)

        # Legend for the magenta highlight.
        ax_log.text(0.10, 0.06, "■", color=REROUTE_COLOR, fontsize=14, va="bottom")
        ax_log.text(0.16, 0.065, "= path GPAR just rerouted onto",
                    fontsize=10.5, va="bottom")

        fig.suptitle("GPAR Live Adaptation  (hotspot traffic on a 4x4 grid)",
                     fontsize=17, fontweight="bold")
        return []

    anim = animation.FuncAnimation(fig, draw_frame, frames=n_frames,
                                   interval=1000 / GIF_FPS, blit=False)

    os.makedirs("results", exist_ok=True)
    gif_path = "results/gpar_single_network.gif"
    print(f"Saving {gif_path} (slow, {GIF_FPS} fps) ...")
    anim.save(gif_path, writer=animation.PillowWriter(fps=GIF_FPS), dpi=90)
    print(f"  saved {gif_path}")

    if animation.writers.is_available("ffmpeg"):
        mp4_path = "results/gpar_single_network.mp4"
        print(f"Saving {mp4_path} (slow, {MP4_FPS} fps) ...")
        try:
            anim.save(mp4_path, writer=animation.FFMpegWriter(fps=MP4_FPS, bitrate=2400), dpi=110)
            print(f"  saved {mp4_path}")
        except Exception as e:
            print(f"  (skipped MP4: {e})")

    plt.close(fig)
    print(f"\nGPAR made {total_proactive} proactive reroutes over {int(DURATION)}s.")
    print("Done.")


if __name__ == "__main__":
    main()
