#!/usr/bin/env python3
"""Small paired match runner with score adjudication (diagnostic screens only).

match.py <engA> <engB> <openings(position lines)> <movetime_ms> <workers> <out.jsonl> [max_openings]
Each opening is played twice (A white, then B white). Win adjudication: both
engines report |score| >= 700 cp (same sign, white POV) for 4 plies in a row, or
a mate score. Draw: after 40 played plies, |score| <= 12 for 16 plies in a row,
or 240 played plies. 0000 bestmove: loss for the side to move if it reported a
mate score, else draw.
"""
import json, math, subprocess, sys, threading, queue

A, B, OPEN, MT, W, OUT = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
MAXO = int(sys.argv[7]) if len(sys.argv) > 7 else 10**9

class Eng:
    def __init__(self, path):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci"); self.wait("uciok")
        self.send("setoption name Hash value 16")
        self.send("isready"); self.wait("readyok")
    def send(self, x):
        self.p.stdin.write(x + "\n"); self.p.stdin.flush()
    def wait(self, tok):
        out = []
        while True:
            l = self.p.stdout.readline()
            if not l:
                raise RuntimeError("engine died")
            out.append(l)
            if l.startswith(tok):
                return out
    def go(self, pos):
        self.send(pos); self.send(f"go movetime {MT}")
        ls = self.wait("bestmove")
        sc = None
        for l in ls:
            t = l.split()
            if "score" in t:
                i = t.index("score")
                if t[i + 1] == "cp":
                    sc = int(t[i + 2])
                elif t[i + 1] == "mate":
                    m = int(t[i + 2])
                    sc = 100000 if m > 0 else -100000
        return ls[-1].split()[1], sc
    def close(self):
        try:
            self.send("quit")
        except Exception:
            pass

def stm_white(spec):
    toks = spec.split()
    if toks[1] == "startpos":
        w = True
        moves = toks[toks.index("moves") + 1:] if "moves" in toks else []
    else:
        w = toks[3] == "w"
        moves = toks[toks.index("moves") + 1:] if "moves" in toks else []
    return w if len(moves) % 2 == 0 else not w

def play(white, black, spec):
    """Returns result for white: 1, 0.5, 0."""
    for e in (white, black):
        e.send("ucinewgame")
    moves = []
    wtm = stm_white(spec)
    big = small = 0
    last_sign = None
    for ply in range(240):
        e = white if wtm else black
        pos = spec + ((" moves " if " moves " not in spec else " ") + " ".join(moves) if moves else "")
        mv, sc = e.go(pos)
        if mv in ("0000", "(none)"):
            if sc is not None and abs(sc) >= 100000:
                return 0.0 if wtm else 1.0
            return 0.5
        wsc = None if sc is None else (sc if wtm else -sc)
        if wsc is not None and abs(wsc) >= 100000:
            return 1.0 if wsc > 0 else 0.0
        if wsc is not None and abs(wsc) >= 700:
            big = big + 1 if (big == 0 or (wsc > 0) == last_sign) else 1
            last_sign = wsc > 0
            if big >= 4:
                return 1.0 if last_sign else 0.0
        else:
            big = 0
            last_sign = None
        if wsc is not None and abs(wsc) <= 12 and ply >= 40:
            small += 1
            if small >= 16:
                return 0.5
        else:
            small = 0
        moves.append(mv)
        wtm = not wtm
    return 0.5

openings = [l.strip() for l in open(OPEN) if l.strip()][:MAXO]
jobs = queue.Queue()
for i, o in enumerate(openings):
    jobs.put((i, o))
results = {}
lock = threading.Lock()
fo = open(OUT, "w")

def worker():
    a, b = Eng(A), Eng(B)
    while True:
        try:
            i, o = jobs.get_nowait()
        except queue.Empty:
            break
        r1 = play(a, b, o)          # A white
        r2 = 1.0 - play(b, a, o)    # B white -> A's score
        with lock:
            results[i] = (r1, r2)
            fo.write(json.dumps({"i": i, "a": [r1, r2]}) + "\n"); fo.flush()
    a.close(); b.close()

ts = [threading.Thread(target=worker) for _ in range(W)]
for t in ts: t.start()
for t in ts: t.join()

pairs = [sum(v) for v in results.values()]  # A score per pair, 0..2
n = len(pairs)
mean = sum(pairs) / n / 2
var = sum((p / 2 - mean) ** 2 for p in pairs) / (n - 1)
se = math.sqrt(var / n)
elo = lambda s: -400 * math.log10(1 / min(max(s, 1e-6), 1 - 1e-6) - 1)
penta = [sum(1 for p in pairs if abs(p - k / 2) < 1e-9) for k in range(5)]
print(f"pairs {n} score {mean:.4f} elo {elo(mean):+.1f} [{elo(mean - 1.96 * se):+.1f}, {elo(mean + 1.96 * se):+.1f}] ptnml {penta}")
