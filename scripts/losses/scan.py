#!/usr/bin/env python3
"""Reference scan: evaluate game positions with a neutral UCI engine (WDL).

Input: games JSONL from extract.py. For every game, positions 0..N (before
each ply, plus the final position) are searched with `go nodes <n>` on one
engine process per worker (hash kept within a game, `ucinewgame` between
games), with the game's move list so repetitions are seen.

Output JSONL, one row per game: {"id", "evals": [[idx, stm_white, cp, mate,
w, d, l, depth, pv], ...]}. WDL is the reference's own model (per mille,
side to move).

Losses: stop once our expected score stays below --stop-below for 3
positions (decided). Draws: only those passing the "from better" pre-filter
(our printed eval and the opponent's negated eval both >= --better-cp at
some ply) are scanned, to the end or --max-plies.

Usage: scan.py --engine SF --nodes 250000 --workers 3 games.jsonl out.jsonl
       [--only ids.txt] [--positions idx-list-json]   (refine mode)
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys


class Engine:
    def __init__(self, path, hash_mb, nice):
        cmd = [path]
        if nice:
            cmd = ["nice", "-n", str(nice)] + cmd
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("uci")
        self.wait("uciok")
        self.send("setoption name Threads value 1")
        self.send("setoption name Hash value %d" % hash_mb)
        self.send("setoption name UCI_ShowWDL value true")
        self.ready()

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def wait(self, tok):
        lines = []
        while True:
            l = self.p.stdout.readline()
            if not l:
                raise RuntimeError("engine died")
            l = l.strip()
            lines.append(l)
            if l.startswith(tok):
                return lines

    def ready(self):
        self.send("isready")
        self.wait("readyok")

    def new_game(self):
        self.send("ucinewgame")
        self.ready()

    def search(self, fen0, moves, nodes):
        pos = "position fen " + fen0
        if moves:
            pos += " moves " + " ".join(moves)
        self.send(pos)
        self.send("go nodes %d" % nodes)
        lines = self.wait("bestmove")
        best = lines[-1].split()[1] if len(lines[-1].split()) > 1 else None
        info = None
        for l in reversed(lines):
            if l.startswith("info") and " pv " in l and " score " in l and ("multipv 1 " in l or "multipv" not in l):
                if "lowerbound" in l or "upperbound" in l:
                    if info is None:
                        info = l
                    continue
                info = l
                break
        return parse_info(info, best)


def parse_info(l, best):
    r = {"cp": None, "mate": None, "w": None, "d": None, "l": None, "depth": None, "pv": [best] if best else []}
    if not l:
        return r
    t = l.split()
    for i, x in enumerate(t):
        if x == "depth":
            r["depth"] = int(t[i + 1])
        elif x == "score":
            if t[i + 1] == "cp":
                r["cp"] = int(t[i + 2])
            else:
                r["mate"] = int(t[i + 2])
        elif x == "wdl":
            r["w"], r["d"], r["l"] = int(t[i + 1]), int(t[i + 2]), int(t[i + 3])
        elif x == "pv":
            r["pv"] = t[i + 1:i + 13]
            break
    if r["pv"] and best and r["pv"][0] != best:
        r["pv"] = [best]
    return r


def exp_score(r):
    """Expected score for the side to move, from WDL (fallback: mate/cp)."""
    if r["w"] is not None:
        return (r["w"] + r["d"] / 2) / 1000.0
    if r["mate"] is not None:
        return 1.0 if r["mate"] > 0 else 0.0
    if r["cp"] is not None:
        return 1 / (1 + 10 ** (-r["cp"] / 400))
    return 0.5


G_ENGINE = None
G_ARGS = None


def init_worker(args):
    global G_ENGINE, G_ARGS
    G_ARGS = args
    G_ENGINE = Engine(args.engine, args.hash, args.nice)


def run_game(task):
    g, positions = task
    a = G_ARGS
    eng = G_ENGINE
    eng.new_game()
    moves = [p["uci"] for p in g["plies"]]
    us_white = g["us_white"]
    n = len(moves)
    idxs = positions if positions is not None else list(range(0, min(n, a.max_plies) + 1))
    evals = []
    low = 0
    flat = 0
    for i in idxs:
        fen = g["plies"][i]["fen"] if i < n else g["final"]
        stm_white = fen.split()[1] == "w"
        r = eng.search(g["fen0"], moves[:i], a.nodes)
        e = exp_score(r)
        e_us = e if stm_white == us_white else 1 - e
        evals.append([i, stm_white, r["cp"], r["mate"], r["w"], r["d"], r["l"], r["depth"], r["pv"], round(e_us, 4)])
        if positions is None and g["score_us"] == 0.0:
            low = low + 1 if e_us < a.stop_below else 0
            if low >= 3:
                break
        if positions is None and g["score_us"] == 0.5:
            # draws: stop once the game has sat at a dead draw for --flat plies
            flat = flat + 1 if abs(e_us - 0.5) < 0.06 else 0
            if flat >= a.flat:
                break
    return {"id": g["id"], "nodes": a.nodes, "evals": evals}


def better_prefilter(g, cp):
    pl = g["plies"]
    for i in range(len(pl) - 1):
        if pl[i]["us"] and pl[i]["ev"] is not None and pl[i + 1]["ev"] is not None:
            if pl[i]["ev"] >= cp and -pl[i + 1]["ev"] >= cp:
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--nodes", type=int, default=250000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--hash", type=int, default=64)
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--stop-below", type=float, default=0.05)
    ap.add_argument("--better-cp", type=int, default=80)
    ap.add_argument("--flat", type=int, default=16)
    ap.add_argument("--positions", help="JSON {game_id: [idx,...]} (refine mode)")
    ap.add_argument("games")
    ap.add_argument("out")
    a = ap.parse_args()
    games = [json.loads(l) for l in open(a.games)]
    pos = json.load(open(a.positions)) if a.positions else None
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            done.add(json.loads(l)["id"])
    tasks = []
    for g in games:
        if g["id"] in done:
            continue
        if pos is not None:
            if g["id"] in pos:
                tasks.append((g, pos[g["id"]]))
            continue
        if g["score_us"] == 0.5 and not better_prefilter(g, a.better_cp):
            continue
        tasks.append((g, None))
    print("tasks %d (done %d)" % (len(tasks), len(done)), file=sys.stderr, flush=True)
    with mp.Pool(a.workers, initializer=init_worker, initargs=(a,)) as pool, open(a.out, "a") as out:
        for k, r in enumerate(pool.imap_unordered(run_game, tasks)):
            out.write(json.dumps(r) + "\n")
            out.flush()
            if (k + 1) % 25 == 0:
                print("done %d/%d" % (k + 1, len(tasks)), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
