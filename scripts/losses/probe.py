#!/usr/bin/env python3
"""Probe decisive-mistake positions with our engine, a peer (black box) and
the reference.

Input: mistakes JSONL from mistakes.py (fen0, moves = game moves up to the
position, move = our game move, best = reference best move, e_pre = the
reference's expected score for the mover before the move).

Per position, all searches fresh (ucinewgame), Threads 1, game history
passed so repetitions count:
  ours:  go nodes 200k / 1M / 4M (4M keeps the per-iteration trace)
         after-move searches: our engine searches the position after the
         game move and after the reference move, at 200k and 1M, so we can
         tell "did not search the good move enough at the root" (it scores
         the reference move higher when searched directly) from "does not
         see it even when searching that line" (eval / horizon).
  peer:  go nodes 200k / 1M / 4M (trace), black box.
  ref:   expected score after every distinct candidate move (engine choices
         and trace PV moves from depth 6 on), 1M nodes each.

Output JSONL, one row per input row with the raw results.

Usage: probe.py --ours R --peer C --ref SF --workers 3 in.jsonl out.jsonl
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import threading


class Engine:
    def __init__(self, path, hash_mb, nice, wdl=False, options=()):
        cmd = [path]
        if nice:
            cmd = ["nice", "-n", str(nice)] + cmd
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci")
        self.wait("uciok")
        self.send("setoption name Threads value 1")
        self.send("setoption name Hash value %d" % hash_mb)
        if wdl:
            self.send("setoption name UCI_ShowWDL value true")
        for o in options:
            k, v = o.split("=", 1)
            self.send("setoption name %s value %s" % (k, v))
        self.ready()

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def wait(self, tok, timeout=600):
        lines = []
        res = {}

        def rd():
            while True:
                l = self.p.stdout.readline()
                if not l:
                    res["dead"] = True
                    return
                l = l.strip()
                lines.append(l)
                if l.startswith(tok):
                    return

        t = threading.Thread(target=rd, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive() or res.get("dead"):
            raise RuntimeError("engine timeout/died waiting for %s" % tok)
        return lines

    def ready(self):
        self.send("isready")
        self.wait("readyok", 60)

    def go(self, fen0, moves, nodes):
        self.send("ucinewgame")
        self.ready()
        pos = "position fen " + fen0
        if moves:
            pos += " moves " + " ".join(moves)
        self.send(pos)
        self.send("go nodes %d" % nodes)
        lines = self.wait("bestmove")
        best = lines[-1].split()[1]
        trace = []
        for l in lines:
            if not l.startswith("info") or " pv " not in l or " score " not in l:
                continue
            if "lowerbound" in l or "upperbound" in l:
                continue
            t = l.split()
            r = {}
            for i, x in enumerate(t):
                if x == "depth":
                    r["depth"] = int(t[i + 1])
                elif x == "nodes":
                    r["nodes"] = int(t[i + 1])
                elif x == "score":
                    if t[i + 1] == "cp":
                        r["cp"] = int(t[i + 2])
                    else:
                        m = int(t[i + 2])
                        r["cp"] = (100000 - abs(m)) * (1 if m > 0 else -1)
                elif x == "wdl":
                    r["wdl"] = [int(t[i + 1]), int(t[i + 2]), int(t[i + 3])]
                elif x == "pv":
                    r["pv"] = t[i + 1:i + 9]
                    break
            if "pv" in r and "depth" in r:
                trace.append(r)
        last = trace[-1] if trace else {}
        return {"best": best, "depth": last.get("depth"), "cp": last.get("cp"), "wdl": last.get("wdl"),
                "pv": last.get("pv"), "trace": trace}

    def close(self):
        try:
            self.send("quit")
            self.p.wait(5)
        except Exception:
            self.p.kill()


def exp_score(r):
    if r.get("wdl"):
        w, d, l = r["wdl"]
        return (w + d / 2) / 1000.0
    cp = r.get("cp") or 0
    return 1 / (1 + 10 ** (-cp / 400))


E = {}
A = None


def init(args):
    global A
    A = args
    E["ours"] = Engine(args.ours, args.hash, args.nice, options=args.ours_option or ())
    E["peer"] = Engine(args.peer, args.hash, args.nice)
    E["ref"] = Engine(args.ref, 64, args.nice, wdl=True)
    note_pids()


def note_pids():
    with open(A.out + ".pids", "a") as f:
        for e in E.values():
            f.write("%d\n" % e.p.pid)


def compact(r, keep_trace=False):
    o = {k: r[k] for k in ("best", "depth", "cp", "pv")}
    if keep_trace:
        o["trace"] = [[t["depth"], t.get("nodes"), t["pv"][0], t.get("cp")] for t in r["trace"]]
    return o


def restart(name):
    try:
        E[name].p.kill()
    except Exception:
        pass
    a = A
    if name == "ours":
        E[name] = Engine(a.ours, a.hash, a.nice, options=a.ours_option or ())
    elif name == "peer":
        E[name] = Engine(a.peer, a.hash, a.nice)
    else:
        E[name] = Engine(a.ref, 64, a.nice, wdl=True)
    note_pids()


def go(name, fen0, moves, nodes):
    for attempt in range(2):
        try:
            return E[name].go(fen0, moves, nodes)
        except RuntimeError:
            restart(name)
    return {"best": None, "depth": None, "cp": None, "pv": None, "trace": []}


def probe(row):
    fen0, mv = row["fen0"], row["moves"]
    out = {"key": row["key"]}
    o = {}
    for n in A.ours_nodes:
        o[str(n)] = compact(go("ours", fen0, mv, n), keep_trace=(n == max(A.ours_nodes)))
    out["ours"] = o
    after = {}
    for m in {row["move"], row["best"]}:
        after[m] = {}
        for n in A.after_nodes:
            r = go("ours", fen0, mv + [m], n)
            after[m][str(n)] = {"cp": (-r["cp"] if r["cp"] is not None else None), "depth": r["depth"]}
    out["ours_after"] = after
    p = {}
    for n in A.peer_nodes:
        p[str(n)] = compact(go("peer", fen0, mv, n), keep_trace=(n == max(A.peer_nodes)))
    out["peer"] = p
    cands = set([row["move"], row["best"]])
    for src in (o, p):
        for k, r in src.items():
            if r["best"]:
                cands.add(r["best"])
            for t in r.get("trace", []):
                if t[0] >= 6:
                    cands.add(t[2])
    ref = {}
    known = row.get("ref_after", {})
    for m in sorted(cands):
        if m in known:
            ref[m] = known[m]
            continue
        r = go("ref", fen0, mv + [m], A.ref_nodes)
        ref[m] = round(1 - exp_score(r), 4)
    out["ref_after"] = ref
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--ours-option", action="append")
    ap.add_argument("--peer", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--hash", type=int, default=16)
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--ours-nodes", default="200000,1000000,4000000")
    ap.add_argument("--peer-nodes", default="200000,1000000,4000000")
    ap.add_argument("--after-nodes", default="200000,1000000")
    ap.add_argument("--ref-nodes", type=int, default=1000000)
    ap.add_argument("inp")
    ap.add_argument("out")
    a = ap.parse_args()
    a.ours_nodes = [int(x) for x in a.ours_nodes.split(",")]
    a.peer_nodes = [int(x) for x in a.peer_nodes.split(",")]
    a.after_nodes = [int(x) for x in a.after_nodes.split(",")]
    rows = [json.loads(l) for l in open(a.inp)]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["key"] for l in open(a.out)}
    rows = [r for r in rows if r["key"] not in done]
    print("rows %d" % len(rows), file=sys.stderr, flush=True)
    with mp.Pool(a.workers, initializer=init, initargs=(a,)) as pool, open(a.out, "a") as f:
        for k, r in enumerate(pool.imap_unordered(probe, rows)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if (k + 1) % 20 == 0:
                print("done %d/%d" % (k + 1, len(rows)), file=sys.stderr, flush=True)
    # engines we started (Clover can hang on quit): kill them by PID
    if os.path.exists(a.out + ".pids"):
        for l in open(a.out + ".pids"):
            try:
                pid = int(l)
                cmd = open("/proc/%d/cmdline" % pid, "rb").read().decode(errors="replace")
                if any(os.path.basename(x) in cmd for x in (a.ours, a.peer, a.ref)):
                    os.kill(pid, 9)
            except (OSError, ValueError):
                pass
        os.unlink(a.out + ".pids")


if __name__ == "__main__":
    main()
