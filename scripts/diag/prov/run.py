#!/usr/bin/env python3
"""Fixed-depth run over a position list with per-position diag counters.

run.py <engine> <positions> <depth> <out.jsonl> [setoption name=value ...]
"""
import json, os, subprocess, sys, time

eng, posf, depth, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
opts = sys.argv[5:]
diag = out + ".diag"
env = dict(os.environ, RF_DIAG=diag)
p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, bufsize=1)

def send(x):
    p.stdin.write(x + "\n"); p.stdin.flush()

def wait(tok):
    lines = []
    while True:
        l = p.stdout.readline()
        if not l:
            sys.exit("engine died")
        lines.append(l)
        if l.startswith(tok):
            return lines

send("uci"); wait("uciok")
send("setoption name Hash value 64")
for o in opts:
    n, v = o.split("=", 1)
    send(f"setoption name {n} value {v}")
send("isready"); wait("readyok")
prev = None
with open(posf) as f, open(out, "w") as fo:
    for i, line in enumerate(f):
        pos = line.strip()
        if not pos:
            continue
        send("ucinewgame"); send(pos); send(f"go depth {depth}")
        t0 = time.time()
        ls = wait("bestmove")
        dt = time.time() - t0
        send("isready"); wait("readyok")
        cur = None
        for _ in range(100):
            try:
                cur = json.load(open(diag)); break
            except Exception:
                time.sleep(0.01)
        nodes = score = None
        for l in ls:
            t = l.split()
            if "nodes" in t and "depth" in t:
                nodes = int(t[t.index("nodes") + 1])
                if "cp" in t:
                    score = int(t[t.index("cp") + 1])
        delta = {k: [a - (prev[k][j] if prev else 0) for j, a in enumerate(v)] for k, v in cur.items()}
        prev = cur
        fo.write(json.dumps({"i": i, "nodes": nodes, "score": score, "best": ls[-1].split()[1], "sec": dt, "c": delta}) + "\n")
        fo.flush()
send("quit")
