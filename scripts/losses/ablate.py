#!/usr/bin/env python3
"""Mechanism ablations on decisive-mistake positions at equal nodes.

For every arm (a set of UCI options for a `--features tune` build) and every
position, run one fresh `go nodes N` and record the move; then score every
new move with the reference (expected score after the move, 1M nodes).
A position is "fixed" by an arm when its move loses < thr against the
reference's pre-move expected score. Compare arms with the base arm (same
binary, defaults) and a dummy arm (a tiny perturbation: the noise floor of
"different tree, same strength").

Usage:
  ablate.py run --ours R --ref SF --arms arms.json --mistakes m.jsonl
                --probe p.jsonl [--keys keys.txt] --workers 3 out-prefix
  ablate.py report --arms arms.json --mistakes m.jsonl --probe p.jsonl out-prefix
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe import Engine, exp_score  # noqa: E402

A = None


def run_arm(task):
    arm, rows = task
    a = A
    opts = ["%s=%s" % kv for kv in arm.get("options", {}).items()]
    eng = Engine(a.ours, a.hash, a.nice, options=opts)
    out = []
    for r in rows:
        try:
            res = eng.go(r["fen0"], r["moves"], arm.get("nodes", a.nodes))
        except RuntimeError:
            eng.p.kill()
            eng = Engine(a.ours, a.hash, a.nice, options=opts)
            continue
        out.append({"key": r["key"], "arm": arm["name"], "move": res["best"], "depth": res["depth"]})
    try:
        eng.close()
    except Exception:
        eng.p.kill()
    return out


def run_ref(task):
    a = A
    eng = Engine(a.ref, 64, a.nice, wdl=True)
    out = []
    for r, m in task:
        res = eng.go(r["fen0"], r["moves"] + [m], a.ref_nodes)
        out.append({"key": r["key"], "move": m, "e": round(1 - exp_score(res), 4)})
    eng.close()
    return out


def init(args):
    global A
    A = args


def chunks(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def load(a):
    ms = {json.loads(l)["key"]: json.loads(l) for l in open(a.mistakes)}
    pr = {}
    for l in open(a.probe):
        r = json.loads(l)
        pr[r["key"]] = r
    return ms, pr


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--ours")
    ap.add_argument("--ref")
    ap.add_argument("--arms", required=True)
    ap.add_argument("--mistakes", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--keys")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--nodes", type=int, default=200000)
    ap.add_argument("--ref-nodes", type=int, default=1000000)
    ap.add_argument("--hash", type=int, default=16)
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--thr", type=float, default=0.10)
    ap.add_argument("prefix")
    a = ap.parse_args()
    arms = json.load(open(a.arms))
    ms, pr = load(a)
    keys = [k for k in ms if k in pr]
    if a.keys:
        want = set(open(a.keys).read().split())
        keys = [k for k in keys if k in want]
    rows = [ms[k] for k in keys]
    known = {k: dict(pr[k]["ref_after"]) for k in keys}
    if os.path.exists(a.prefix + ".ref.jsonl"):
        for l in open(a.prefix + ".ref.jsonl"):
            r = json.loads(l)
            known.setdefault(r["key"], {})[r["move"]] = r["e"]
    if a.stage == "run":
        done = set()
        if os.path.exists(a.prefix + ".moves.jsonl"):
            done = {(json.loads(l)["key"], json.loads(l)["arm"]) for l in open(a.prefix + ".moves.jsonl")}
        tasks = []
        for arm in arms:
            todo = [r for r in rows if (r["key"], arm["name"]) not in done]
            for c in chunks(todo, 25):
                tasks.append((arm, c))
        print("arm tasks %d, positions %d" % (len(tasks), len(rows)), file=sys.stderr, flush=True)
        with mp.Pool(a.workers, initializer=init, initargs=(a,)) as pool, open(a.prefix + ".moves.jsonl", "a") as f:
            for res in pool.imap_unordered(run_arm, tasks):
                for r in res:
                    f.write(json.dumps(r) + "\n")
                f.flush()
        need = []
        byk = {r["key"]: r for r in rows}
        seen = set()
        for l in open(a.prefix + ".moves.jsonl"):
            r = json.loads(l)
            if r["move"] and r["move"] not in known.get(r["key"], {}) and (r["key"], r["move"]) not in seen:
                seen.add((r["key"], r["move"]))
                need.append((byk[r["key"]], r["move"]))
        print("ref evals %d" % len(need), file=sys.stderr, flush=True)
        with mp.Pool(a.workers, initializer=init, initargs=(a,)) as pool, open(a.prefix + ".ref.jsonl", "a") as f:
            for res in pool.imap_unordered(run_ref, chunks(need, 20)):
                for r in res:
                    f.write(json.dumps(r) + "\n")
                f.flush()
        print("ABLATE_DONE", file=sys.stderr)
    else:
        moves = {}
        for l in open(a.prefix + ".moves.jsonl"):
            r = json.loads(l)
            moves[(r["key"], r["arm"])] = r
        base = arms[0]["name"]
        fixed = {}
        for arm in arms:
            for k in keys:
                r = moves.get((k, arm["name"]))
                if not r or not r["move"] or r["move"] not in known.get(k, {}):
                    continue
                fixed[(k, arm["name"])] = ms[k]["e_pre"] - known[k][r["move"]] < a.thr
        print("| arm | options | n | fixed | rate [95%] | vs base: gains / losses | net | mean depth |")
        print("|---|---|---|---|---|---|---|---|")
        for arm in arms:
            ks = [k for k in keys if (k, arm["name"]) in fixed and (k, base) in fixed]
            f = sum(fixed[(k, arm["name"])] for k in ks)
            g = sum(1 for k in ks if fixed[(k, arm["name"])] and not fixed[(k, base)])
            lo = sum(1 for k in ks if not fixed[(k, arm["name"])] and fixed[(k, base)])
            ds = [moves[(k, arm["name"])]["depth"] for k in ks if moves[(k, arm["name"])]["depth"]]
            ci = wilson(f, len(ks))
            print("| %s | %s | %d | %d | %.0f%% [%.0f, %.0f] | +%d / -%d | %+d | %.1f |" % (
                arm["name"], ", ".join("%s=%s" % kv for kv in arm.get("options", {}).items()) + (
                    " nodes=%d" % arm["nodes"] if "nodes" in arm else ""),
                len(ks), f, 100 * f / max(1, len(ks)), 100 * ci[0], 100 * ci[1], g, lo, g - lo,
                sum(ds) / max(1, len(ds))))


if __name__ == "__main__":
    main()
