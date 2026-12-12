#!/usr/bin/env python3
"""Fixed-node match cells for the speed-vs-search study (12 Dec 2026).

Runs a list of fastchess matches one after another, each between two
engine/node-budget pairs, and appends one JSON line per cell with the
pentanomial counts and the Elo estimate (95% CI) of side A over side B.
Fixed-node games are immune to CPU load, so the cells can share a busy
machine.

Cell syntax (repeatable --cell):
    NAME,A_PATH,A_NODES,B_PATH,B_NODES,GAMES

    python3 scripts/diag/node_scaling.py --fastchess ./fastchess \
        --book UHO_Lichess_4852_v1.epd --concurrency 8 --out cells.jsonl \
        --cell us-200k-x2,./rustduck,400000,./rustduck,200000,1000 \
        --cell cl-200k-x2,./clover,400000,./clover,200000,1000

Settings match the CI peer match: UHO_Lichess_4852_v1, random order,
paired openings (-repeat), Hash 16, 1 thread, draw adjudication at move 40
(8 moves within 10 cp), resign at 600 cp for 3 moves. Engines are given
OwnBook=false only if they are rustduck/rustfish (by file name).
Python stdlib only; Elo math from scripts/sprt.py.
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sprt  # noqa: E402


def engine_args(name, path, nodes):
    args = ["-engine", f"cmd={path}", f"name={name}", f"nodes={nodes}"]
    if "rust" in os.path.basename(path):
        args.append("option.OwnBook=false")
    return args


def run_cell(a, cell, logdir):
    name, a_path, a_nodes, b_path, b_nodes, games = cell.split(",")
    pairs = int(games) // 2
    log = os.path.join(logdir, f"{name}.log")
    cmd = [a.fastchess,
           *engine_args("A", a_path, a_nodes),
           *engine_args("B", b_path, b_nodes),
           "-each", "proto=uci", f"option.Hash={a.hash}", "option.Threads=1",
           "-rounds", str(pairs), "-repeat",
           "-concurrency", str(a.concurrency),
           "-openings", f"file={a.book}", "format=epd", "order=random",
           "-srand", str(a.seed),
           "-draw", "movenumber=40", "movecount=8", "score=10",
           "-resign", "movecount=3", "score=600",
           "-recover", "-ratinginterval", "0"]
    if a.pgn:
        cmd += ["-pgnout", f"file={os.path.join(logdir, name + '.pgn')}"]
    t0 = time.time()
    with open(log, "w") as fh:
        subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=False)
    ptnml = sprt.ptnml_from_fastchess_log(log)
    elo, lo, hi = sprt.elo_estimate(ptnml)
    return {"cell": name, "a": a_path, "a_nodes": int(a_nodes), "b": b_path,
            "b_nodes": int(b_nodes), "ptnml": list(ptnml), "games": 2 * sum(ptnml),
            "elo": round(elo, 1), "ci95": [round(lo, 1), round(hi, 1)],
            "pm": round((hi - lo) / 2, 1), "seconds": round(time.time() - t0)}


def ptnml_from_pgn(path):
    """Pentanomial counts for side A from complete game pairs (same Round tag)
    of a fastchess PGN; used for cells stopped early (no final log line)."""
    import re
    text = open(path, encoding="utf-8", errors="replace").read()
    pairs = {}
    for rnd, white, res in re.findall(
            r'\[Round "([^"]*)"\]\s*\[White "([^"]*)"\].*?\[Result "([^"]*)"\]', text, re.S):
        pts = {"1-0": 2, "0-1": 0, "1/2-1/2": 1}.get(res)
        if pts is None:
            continue
        pairs.setdefault(rnd, []).append(pts if white == "A" else 2 - pts)
    ptnml = [0] * 5
    for games in pairs.values():
        if len(games) == 2:
            ptnml[sum(games)] += 1
    return ptnml


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--pgn-ptnml":
        ptnml = ptnml_from_pgn(sys.argv[2])
        elo, lo, hi = sprt.elo_estimate(ptnml)
        print(json.dumps({"pgn": sys.argv[2], "ptnml": ptnml, "games": 2 * sum(ptnml),
                          "elo": round(elo, 1), "ci95": [round(lo, 1), round(hi, 1)],
                          "pm": round((hi - lo) / 2, 1)}))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fastchess", required=True)
    ap.add_argument("--book", required=True)
    ap.add_argument("--cell", action="append", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--hash", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1212)
    ap.add_argument("--out", required=True, help="JSONL, appended")
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--pgn", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.logdir, exist_ok=True)
    for cell in a.cell:
        try:
            res = run_cell(a, cell, a.logdir)
        except (ValueError, OSError) as exc:
            res = {"cell": cell, "error": str(exc)}
        print(json.dumps(res), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
