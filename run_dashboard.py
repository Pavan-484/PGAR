"""
Interactive GPAR dashboard (local web app).

Starts a small local web server and opens a browser dashboard where you can:
  - pick a topology (grid / random / scale-free) and its size,
  - set the traffic (number of flows, rate, duration),
  - choose which algorithms to compare,
  - press "Run Simulation" and then play / pause / scrub through the result,
  - watch link congestion build up, GPAR's proactive reroutes fire, and the
    latency / congestion / fairness metrics update live.

Everything runs locally and offline (no internet, no external JS). The simulation
itself is the same honest engine used by the rest of the project -- the dashboard
just drives it and visualises the output.

Run:
    python run_dashboard.py
    # then open http://127.0.0.1:8000  (it opens automatically)
"""

import sys
import os
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import networkx as nx

from src.topologies import TopologyGenerator
from src.evaluation.time_simulation import TimeBasedSimulation
from src.evaluation.baseline import SimulationConfig, TrafficGenerator
from src.routing.baseline import DijkstraRouting, BellmanFordRouting, ECMPRouting
from src.routing.gpar import GPARRouter, GPARConfig
from src.prediction.engine import PredictionEngine
from src.routing.potential import BurstDetector

HOST = "127.0.0.1"
PORT = 8000
CONGESTION_THRESHOLD = 0.7
WEBDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webapp")


# --------------------------------------------------------------------------- #
# Simulation backend
# --------------------------------------------------------------------------- #
def build_topology(topo, size):
    """Return (G, positions{node:(x,y) in [0,1]}, hotspot_node, labels{node:str})."""
    size = int(size)
    if topo == "grid":
        n = max(2, min(size, 10))
        G = TopologyGenerator.grid(n, n)
        pos = {}
        for node in G.nodes():
            _, i, j = str(node).split("_")
            i, j = int(i), int(j)
            x = j / (n - 1) if n > 1 else 0.5
            y = i / (n - 1) if n > 1 else 0.5
            pos[node] = (x, y)
        hotspot = f"node_{n // 2}_{n // 2}"
        labels = {node: f"{node.split('_')[1]},{node.split('_')[2]}" for node in G.nodes()}
    elif topo in ("abilene", "geant"):
        # Real-world backbone topologies with geographic node positions.
        G = TopologyGenerator.abilene() if topo == "abilene" else TopologyGenerator.geant()
        pos = {node: (G.nodes[node]["x"], G.nodes[node]["y"]) for node in G.nodes()}
        hotspot = max(G.degree, key=lambda kv: kv[1])[0]
        labels = {node: G.nodes[node].get("label", str(node)) for node in G.nodes()}
    else:
        n = max(6, min(size, 40))
        if topo == "scale_free":
            G = TopologyGenerator.scale_free(n, m=2, seed=42)
        else:  # random
            G = TopologyGenerator.random_graph(n, 0.25, seed=42)
        raw = nx.spring_layout(G, seed=42)
        xs = [p[0] for p in raw.values()]
        ys = [p[1] for p in raw.values()]
        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)
        dx = (maxx - minx) or 1.0
        dy = (maxy - miny) or 1.0
        pos = {node: ((raw[node][0] - minx) / dx, (raw[node][1] - miny) / dy)
               for node in G.nodes()}
        hotspot = max(G.degree, key=lambda kv: kv[1])[0]
        labels = {node: str(node) for node in G.nodes()}
    return G, pos, str(hotspot), labels


def make_algorithm(name, G):
    if name == "Dijkstra":
        return DijkstraRouting(G)
    if name == "Bellman-Ford":
        return BellmanFordRouting(G)
    if name == "ECMP":
        return ECMPRouting(G, num_paths=3)
    if name == "GPAR":
        gpar = GPARRouter(G, GPARConfig())
        burst = BurstDetector(window_size=10, burst_threshold=0.05)
        gpar.set_prediction_engine(PredictionEngine(
            G, predictor_type="adaptive", burst_detector=burst,
            window_size=10, alpha=0.3))
        return gpar
    raise ValueError(f"Unknown algorithm: {name}")


def edge_util(link_utils, u, v):
    return max(link_utils.get((u, v), 0.0), link_utils.get((v, u), 0.0))


def short_label(labels, node):
    return labels.get(str(node), str(node))


def run_simulation(params):
    topo = params.get("topology", "grid")
    size = int(params.get("size", 4))
    num_flows = int(params.get("num_flows", 12))
    rate = float(params.get("rate", 60.0))
    duration = float(params.get("duration", 60.0))
    algos = params.get("algorithms", ["Dijkstra", "GPAR"])

    np.random.seed(42)
    G, pos, hotspot, labels = build_topology(topo, size)
    edges = [(str(u), str(v)) for u, v in G.edges()]
    num_flows = min(num_flows, G.number_of_nodes() - 1)   # cap for small graphs

    config = SimulationConfig(duration=duration, time_step=1.0,
                              congestion_threshold=CONGESTION_THRESHOLD,
                              use_realistic_latency=True)
    traffic = TrafficGenerator.generate_hotspot_traffic(
        G, hotspot_node=hotspot, num_flows=num_flows, rate=rate, duration=duration)
    flow_endpoints = {p.name: (str(p.source), str(p.destination)) for p in traffic}

    results = {}
    for algo in algos:
        np.random.seed(42)
        instance = make_algorithm(algo, G)
        res = TimeBasedSimulation(G, config).run_simulation(instance, traffic)

        frames = []
        for ts in res.time_steps:
            utils = ts.link_utilizations
            util_arr = [round(edge_util(utils, u, v), 3) for u, v in edges]
            cong = (sum(1 for x in util_arr if x > CONGESTION_THRESHOLD)
                    / max(1, len(util_arr)))
            frames.append({
                "t": int(ts.time),
                "util": util_arr,
                "lat": round(float(ts.average_latency), 2),
                "cong": round(cong, 4),
            })

        events = []
        for ev in res.adaptation_events:
            src, dst = flow_endpoints.get(
                ev["flow"], (str(ev["new_path"][0]), str(ev["new_path"][-1])))
            events.append({
                "t": int(ev["time"]),
                "flow": ev["flow"].replace("hotspot_flow_", "F"),
                "src": short_label(labels, src),
                "dst": short_label(labels, dst),
                "reason": ev.get("reason", "normal"),
                "path": [str(n) for n in ev["new_path"]],
            })

        fm = res.final_metrics
        results[algo] = {
            "frames": frames,
            "events": events,
            "final": {
                "latency": round(fm.latency.average, 2),
                "p95": round(fm.latency.p95, 2),
                "congestion": round(fm.congestion.ratio, 4),
                "fairness": round(fm.load_balance.fairness_index, 3),
                "packet_loss": round(fm.reliability.packet_loss_rate, 4),
            },
        }

    return {
        "topology": topo,
        "hotspot": hotspot,
        "nodes": [{"id": str(n), "x": pos[n][0], "y": pos[n][1],
                   "label": labels[n], "hotspot": (str(n) == hotspot)}
                  for n in G.nodes()],
        "edges": [{"u": u, "v": v} for u, v in edges],
        "results": results,
        "params": {"topology": topo, "size": size, "num_flows": num_flows,
                   "rate": rate, "duration": duration},
    }


# --------------------------------------------------------------------------- #
# HTTP server
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # keep the console clean during the demo

    def _send(self, code, body, content_type="application/json"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            try:
                with open(os.path.join(WEBDIR, "index.html"), "r", encoding="utf-8") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            except FileNotFoundError:
                self._send(404, "index.html not found", "text/plain")
        elif path in ("/api/stats", "/api/optimal", "/api/failure"):
            # Precomputed experiment summaries (JSON) for the Results tab.
            fname, gen = {
                "/api/stats": ("statistical.json", "run_statistical_evaluation.py"),
                "/api/optimal": ("optimal_bound.json", "run_optimal_bound.py"),
                "/api/failure": ("failure_recovery.json", "run_failure_experiment.py"),
            }[path]
            fpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    self._send(200, f.read())
            except FileNotFoundError:
                self._send(404, json.dumps({"error": f"{fname} not found. Run: python {gen}"}))
        else:
            self._send(404, "Not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/simulate":
            self._send(404, json.dumps({"error": "not found"}))
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            params = json.loads(self.rfile.read(length) or b"{}")
            data = run_simulation(params)
            self._send(200, json.dumps(data))
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._send(500, json.dumps({"error": str(e)}))


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}"
    print("=" * 70)
    print("  GPAR Interactive Dashboard")
    print("=" * 70)
    print(f"  Serving at: {url}")
    print("  Opening your browser... (press Ctrl+C here to stop)")
    print("=" * 70)
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down. Bye!")
        server.shutdown()


if __name__ == "__main__":
    main()
