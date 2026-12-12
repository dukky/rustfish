#!/usr/bin/env python3
"""Decompose an equal-time Elo gap into a speed term and a search-per-node term.

Reads the JSONL written by node_scaling.py (cells of engine X at r*N nodes vs
X at N nodes), prints Elo per doubling for each cell, fits Elo per doubling as
a linear function of log2(N) per engine, and splits a peer gap:

    Elo_time(us vs peer) = Elo_nodes(us@N vs peer@N) - Elo_speed

with two orderings of the speed term (N = our nodes per move at the time
control, r = peer NPS / our NPS):
    (a) our scaling:  Elo(us@rN vs us@N)
    (b) peer scaling: Elo(peer@rN vs peer@N)
The difference between (a) and (b) is the interaction (scaling) term.

    python3 scripts/diag/speed_search_decompose.py --cells cells.jsonl \
        --us rustduck --peer clover --nps-ratio 1.79 --n 200000 \
        --equal-node -95 --equal-node-pm 12 --equal-time -110 --equal-time-pm 13

Engines are recognised by a substring of the cell's engine path. Python stdlib.
"""
import argparse
import json
import math


def fit(points):
    """Weighted least squares y = a + b*x; points are (x, y, sd)."""
    sw = sum(1 / s ** 2 for _, _, s in points)
    sx = sum(x / s ** 2 for x, _, s in points)
    sy = sum(y / s ** 2 for _, y, s in points)
    sxx = sum(x * x / s ** 2 for x, _, s in points)
    sxy = sum(x * y / s ** 2 for x, y, s in points)
    det = sw * sxx - sx * sx
    if len(points) < 2 or det <= 0:
        x, y, s = points[0]
        return y, 0.0, s, 0.0
    a = (sxx * sy - sx * sxy) / det
    b = (sw * sxy - sx * sy) / det
    return a, b, math.sqrt(sxx / det), math.sqrt(sw / det)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--us", default="rust")
    ap.add_argument("--peer", default="clover")
    ap.add_argument("--nps-ratio", type=float, required=True)
    ap.add_argument("--n", type=float, default=200000, help="our nodes per move at the time control")
    ap.add_argument("--equal-node", type=float)
    ap.add_argument("--equal-node-pm", type=float, default=0)
    ap.add_argument("--equal-time", type=float)
    ap.add_argument("--equal-time-pm", type=float, default=0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.cells) if l.strip()]
    rows = [r for r in rows if "error" not in r and r["a"] == r["b"]]
    per = {}
    print("| cell | games | ratio | Elo (95% CI) | Elo per doubling |")
    print("|---|---:|---:|---|---:|")
    for r in rows:
        eng = a.us if a.us in r["a"] else a.peer if a.peer in r["a"] else r["a"]
        d = math.log2(r["a_nodes"] / r["b_nodes"])
        mid = math.log2(math.sqrt(r["a_nodes"] * r["b_nodes"]))
        per.setdefault(eng, []).append((mid, r["elo"] / d, r["pm"] / 1.96 / d, r))
        print(f"| {r['cell']} | {r['games']} | {r['a_nodes'] / r['b_nodes']:.2f} | "
              f"{r['elo']:+.1f} [{r['ci95'][0]:+.1f}, {r['ci95'][1]:+.1f}] | {r['elo'] / d:.1f} +/- {r['pm'] / d:.1f} |")

    models = {}
    for eng, pts in per.items():
        aa, bb, sa, sb = fit([(x, y, s) for x, y, s, _ in pts])
        models[eng] = (aa, bb)
        print(f"\n{eng}: Elo/doubling = {aa:.1f} + {bb:.2f} * log2(geo-mean nodes)"
              f"  (slope per node doubling {bb:+.2f} +/- {1.96 * sb:.2f})")
        for n in (75e3, 150e3, 300e3, 600e3, 1.2e6):
            print(f"   at {n / 1e3:.0f}k: {aa + bb * math.log2(n):.1f} Elo/doubling")

    def speed(eng, n0, r):
        aa, bb = models[eng]
        # integrate Elo/doubling over log2 nodes from n0 to r*n0
        x0, x1 = math.log2(n0), math.log2(n0 * r)
        return aa * (x1 - x0) + bb * (x1 ** 2 - x0 ** 2) / 2

    r = a.nps_ratio
    print(f"\nSpeed term for NPS ratio {r:.2f} at our N = {a.n / 1e3:.0f}k:")
    for eng in models:
        print(f"   {eng} scaling: {speed(eng, a.n, r):.1f} Elo")
    if a.equal_node is not None and a.equal_time is not None:
        implied = a.equal_node - a.equal_time
        print(f"\nequal-node {a.equal_node:+.1f} +/- {a.equal_node_pm:.1f}; equal-time {a.equal_time:+.1f} "
              f"+/- {a.equal_time_pm:.1f}; implied speed term {implied:.1f} "
              f"+/- {math.hypot(a.equal_node_pm, a.equal_time_pm):.1f}")


if __name__ == "__main__":
    main()
