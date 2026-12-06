#!/usr/bin/env python3
"""Targeted position suite: does rustfish find the defence when slightly behind?

Built from Stockfish per-move loss records of real games (records made by a
sfloss-style script: {"g": "<pgn>:<index>", "ply", "eng", "before", "loss",
"pieces"}; "before" is Stockfish's eval for the mover, "loss" what the move
cost; plies count from the PGN's FEN header; PGNs use UCI notation).

  build  pick rustfish moves that lost > --min-loss with "before" in a band
         (the blunder set) and a seeded sample of moves in the same band that
         lost <= --max-control-loss (the control set); reconstruct the FENs,
         and label each with Stockfish's best move and score at --sf-nodes.
         Blunders whose played move no longer loses > --confirm-loss at the
         label depth are dropped (the 300k-node records are noisy).
  run    let an engine choose a move in every position at each --nodes count,
         score each chosen move with Stockfish (`go nodes N searchmoves mv`,
         cached in the suite's cache file) and report how often the choice is
         within --tolerance cp of Stockfish's best, per set and node count.

Stdlib only. Engine processes: one engine plus one Stockfish at a time.

  python3 scripts/behind_suite.py build --records a.jsonl --pgn-dir DIR \\
      --stockfish $(which stockfish) --out tmp/behind/suite.json
  python3 scripts/behind_suite.py run --suite tmp/behind/suite.json \\
      --engine ./target/release/rustfish --stockfish $(which stockfish) \\
      --nodes 50000,200000,1000000 [--option Name=value ...] [--label main]
"""
import argparse, json, os, random, re, subprocess, sys, threading

def pgn_games(path):
    txt = open(path, errors="replace").read()
    for block in re.split(r"\n\s*\n(?=\[Event )", txt):
        hdr = dict(re.findall(r'\[(\w+) "([^"]*)"\]', block))
        body = re.sub(r"\[[^\]]*\]", "", block)
        body = re.sub(r"\{[^}]*\}", "", body)
        moves = [t for t in body.split() if re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?", t)]
        if moves and "White" in hdr:
            yield hdr, moves

class Uci:
    def __init__(self, exe, options=()):
        self.p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci"); self.wait("uciok")
        for o in options:
            k, v = o.split("=", 1)
            self.send(f"setoption name {k} value {v}")
        self.send("isready"); self.wait("readyok")
    def send(self, s): self.p.stdin.write(s + "\n")
    def wait(self, tok):
        out = []
        while True:
            l = self.p.stdout.readline()
            if not l: raise RuntimeError("engine died")
            out.append(l)
            if l.startswith(tok): return out
    def go(self, fen, nodes, searchmoves=None, new=True):
        if new:
            self.send("ucinewgame"); self.send("isready"); self.wait("readyok")
        self.send(f"position fen {fen}")
        self.send(f"go nodes {nodes}" + (f" searchmoves {searchmoves}" if searchmoves else ""))
        sc, best = None, None
        for l in self.wait("bestmove"):
            m = re.search(r"score (cp|mate) (-?\d+)", l)
            if m and " upperbound" not in l and " lowerbound" not in l:
                v = int(m.group(2))
                sc = max(-3000, min(3000, v)) if m.group(1) == "cp" else (3000 if v > 0 else -3000)
            if l.startswith("bestmove"): best = l.split()[1]
        return best, sc
    def fen(self, fen0, moves):
        pos = f"position fen {fen0}" if fen0 else "position startpos"
        if moves: pos += " moves " + " ".join(moves)
        self.send(pos); self.send("d"); self.send("isready")
        for l in self.wait("readyok"):
            if l.startswith("Fen:"): return l.split(None, 1)[1].strip()
    def quit(self):
        try: self.send("quit"); self.p.wait(5)
        except Exception: self.p.kill()

def build(a):
    recs = []
    for f in a.records:
        recs += [json.loads(l) for l in open(f)]
    lo, hi = a.band
    band = [r for r in recs if r["eng"] == a.name and lo <= r["before"] <= hi
            and a.min_pieces <= (r["pieces"] or 0) <= a.max_pieces]
    blunders = [r for r in band if r["loss"] > a.min_loss]
    good = [r for r in band if r["loss"] <= a.max_control_loss]
    rng = random.Random(a.seed)
    control = rng.sample(good, min(len(good), int(len(blunders) * a.control_ratio)))
    games = {}
    def game(gid):
        p, i = gid.rsplit(":", 1)
        if p not in games:
            games[p] = list(pgn_games(os.path.join(a.pgn_dir, os.path.basename(p))))
        return games[p][int(i)]
    tasks = [(kind, n, len(rs), r) for kind, rs in (("blunder", blunders), ("control", control))
             for n, r in enumerate(rs)]
    for kind, n, tot, r in tasks:  # parse PGNs before the threads start
        game(r["g"])
    results, lock = {}, threading.Lock()
    def worker(mine):
        sf = Uci(a.stockfish, ["Hash=64", "Threads=1"])
        for t, (kind, n, tot, r) in mine:
            hdr, moves = game(r["g"])
            fen = sf.fen(hdr.get("FEN"), moves[:r["ply"]])
            played = moves[r["ply"]]
            best, best_sc = sf.go(fen, a.sf_nodes)
            if best == played:
                played_sc = best_sc
            else:
                _, played_sc = sf.go(fen, a.sf_nodes, searchmoves=played)
            lost = best_sc - played_sc
            keep = lost > a.confirm_loss if kind == "blunder" else lost <= a.tolerance
            with lock:
                print(f"{kind} {n+1}/{tot} {r['g']} ply {r['ply']} best {best} {best_sc} "
                      f"played {played} {played_sc} {'keep' if keep else 'drop'}", flush=True)
                if keep:
                    results[t] = {"set": kind, "g": r["g"], "ply": r["ply"], "fen": fen, "played": played,
                                  "best": best, "best_score": best_sc, "played_score": played_sc,
                                  "pieces": r["pieces"]}
        sf.quit()
    ts = [threading.Thread(target=worker, args=(list(enumerate(tasks))[w::a.workers],))
          for w in range(a.workers)]
    for t in ts: t.start()
    for t in ts: t.join()
    out = [results[t] for t in sorted(results)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"sf_nodes": a.sf_nodes, "positions": out}, open(a.out, "w"), indent=0)
    print(f"wrote {a.out}: {sum(p['set']=='blunder' for p in out)} blunders, "
          f"{sum(p['set']=='control' for p in out)} controls")

def run(a):
    suite = json.load(open(a.suite))
    pos = suite["positions"]
    if a.limit: pos = pos[:a.limit]
    cache_path = a.suite + ".cache.json"
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    for p in pos:  # seed the cache with the labels
        cache.setdefault(f"{p['fen']}|{p['best']}", p["best_score"])
        cache.setdefault(f"{p['fen']}|{p['played']}", p["played_score"])
    nodes = [int(x) for x in a.nodes.split(",")]
    eng = Uci(a.engine, ["Hash=16", "OwnBook=false"] + a.option)
    choices = {}
    for n in nodes:
        for i, p in enumerate(pos):
            mv, _ = eng.go(p["fen"], n)
            choices[(n, i)] = mv
    eng.quit()
    sf = None
    for (n, i), mv in choices.items():
        k = f"{pos[i]['fen']}|{mv}"
        if k not in cache:
            sf = sf or Uci(a.stockfish, ["Hash=64", "Threads=1"])
            _, cache[k] = sf.go(pos[i]["fen"], suite["sf_nodes"], searchmoves=mv)
    if sf: sf.quit()
    if os.path.exists(cache_path):  # merge: another run may have written meanwhile
        for k, v in json.load(open(cache_path)).items():
            cache.setdefault(k, v)
    tmp = f"{cache_path}.{os.getpid()}"
    json.dump(cache, open(tmp, "w"))
    os.replace(tmp, cache_path)
    res = {"label": a.label, "options": a.option, "tolerance": a.tolerance, "by_nodes": {}}
    print(f"== {a.label}  {' '.join(a.option)}  (hit = within {a.tolerance} cp of SF best)")
    for n in nodes:
        row = {}
        for s in ("blunder", "control"):
            idx = [i for i, p in enumerate(pos) if p["set"] == s]
            loss = [pos[i]["best_score"] - cache[f"{pos[i]['fen']}|{choices[(n, i)]}"] for i in idx]
            hits = sum(l <= a.tolerance for l in loss)
            same = sum(choices[(n, i)] == pos[i]["played"] for i in idx)
            row[s] = {"n": len(idx), "hits": hits, "repeat_played": same,
                      "mean_loss": round(sum(max(0, min(l, 1000)) for l in loss) / max(1, len(idx)), 1)}
        res["by_nodes"][n] = row
        b, c = row["blunder"], row["control"]
        print(f"nodes {n:>8}: blunder {b['hits']:>3}/{b['n']} ({100*b['hits']/max(1,b['n']):5.1f}%) "
              f"mean loss {b['mean_loss']:6.1f} repeats {b['repeat_played']:>3} | "
              f"control {c['hits']:>3}/{c['n']} ({100*c['hits']/max(1,c['n']):5.1f}%) mean loss {c['mean_loss']:6.1f}")
    if a.json:
        res["choices"] = {f"{n}:{i}": mv for (n, i), mv in choices.items()}
        with open(a.json, "a") as f: f.write(json.dumps(res) + "\n")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--records", nargs="+", required=True)
    b.add_argument("--pgn-dir", required=True)
    b.add_argument("--stockfish", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--name", default="rustfish", help="engine name in the records")
    b.add_argument("--band", type=int, nargs=2, default=[-200, -30])
    b.add_argument("--min-pieces", type=int, default=0)
    b.add_argument("--max-pieces", type=int, default=32)
    b.add_argument("--min-loss", type=int, default=100)
    b.add_argument("--max-control-loss", type=int, default=10)
    b.add_argument("--control-ratio", type=float, default=1.0)
    b.add_argument("--confirm-loss", type=int, default=60)
    b.add_argument("--tolerance", type=int, default=50)
    b.add_argument("--sf-nodes", type=int, default=1000000)
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--workers", type=int, default=1, help="Stockfish processes")
    r = sub.add_parser("run")
    r.add_argument("--suite", required=True)
    r.add_argument("--engine", required=True)
    r.add_argument("--stockfish", required=True)
    r.add_argument("--nodes", default="50000,200000,1000000")
    r.add_argument("--option", action="append", default=[])
    r.add_argument("--label", default="engine")
    r.add_argument("--tolerance", type=int, default=50)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--json", help="append results (with every choice) to this JSONL file")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else run(a)

if __name__ == "__main__":
    main()
