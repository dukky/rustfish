#!/usr/bin/env python3
"""tmlog data generation: deep fixed-node search per position, child searches for loss labels.
Positions: `extract` quiet FENs from ladder PGNs (move >= 12, non-pawn material >= 20).
usage: gen.py engine positions.txt out.jsonl start step T"""
import json, subprocess, sys
eng, posf, outf, start, step, T = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
DEEP = 8 * T
p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
def send(s): p.stdin.write(s + "\n"); p.stdin.flush()
def go(pos, nodes):
    send("ucinewgame"); send(pos); send(f"go nodes {nodes}")
    logs, score = [], None
    while True:
        l = p.stdout.readline()
        if not l: sys.exit("engine died")
        if l.startswith("info string tmlog"):
            t = l.split()[3:]
            logs.append({t[i]: t[i+1] for i in range(0, len(t), 2)})
        elif l.startswith("info depth") and " score " in l:
            t = l.split(); i = t.index("score")
            v = int(t[i+2]); score = max(-2000, min(2000, v)) if t[i+1] == "cp" else (2000 if v > 0 else -2000)
        elif l.startswith("bestmove"):
            return logs, score, l.split()[1]
send("uci"); send("setoption name Hash value 64"); send("isready")
while p.stdout.readline().strip() != "readyok": pass
fens = [l.strip() for l in open(posf) if l.strip()]
done = set()
try:
    for l in open(outf): done.add(json.loads(l)["fen"])
except FileNotFoundError: pass
with open(outf, "a") as out:
    for fen in fens[start::step]:
        if fen in done: continue
        logs, _, best = go(f"position fen {fen}", DEEP)
        for r in logs:
            for k in r:
                if k != "bm": r[k] = int(r[k])
        cands = {r["bm"] for r in logs if r["nodes"] >= T // 16} | {best}
        child = {}
        if len(cands) > 1:
            for m in sorted(cands):
                _, s, _ = go(f"position fen {fen} moves {m}", DEEP)
                child[m] = -s if s is not None else None
        out.write(json.dumps({"fen": fen, "T": T, "best": best, "it": logs, "child": child}) + "\n"); out.flush()
send("quit")
