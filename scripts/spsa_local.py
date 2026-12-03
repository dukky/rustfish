#!/usr/bin/env python3
"""Run SPSA on one machine: the same chains, merge and state as spsa.yml.

Each round runs `--shards` independent chains from the same theta in parallel
(each chain's fastchess uses `--concurrency` threads), then merges them with
`spsa.py merge` (mean by default). State, per-round results and a markdown log
go to --out; rerunning with the same --out resumes after the last full round.

  python3 scripts/spsa_local.py --engine ./rustfish --params tune/x.json \\
      --out runs/x --fastchess ./fastchess --book UHO_Lichess_4852_v1.epd \\
      --shards 5 --concurrency 2 --iters 40 --pairs 6 --rounds 1 --tc 8+0.08
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spsa  # noqa: E402
import sprt  # noqa: E402


def run_chain(a, base, rnd, shard, out):
    st = json.loads(json.dumps(base))
    st.pop("pending", None)
    st.update(seed=f"{a.seed}-r{rnd}-s{shard}", iterations_run=0, ptnml=[0] * 5)
    limit = a.tc if a.tc.startswith("nodes=") else f"tc={a.tc}"
    log = os.path.join(out, f"r{rnd}-s{shard}.log")
    for i in range(a.iters):
        plus, minus = spsa.perturb(st)
        cmd = [a.fastchess,
               "-engine", f"cmd={a.engine}", "name=plus", *spsa.fastchess_args(plus).split(),
               "-engine", f"cmd={a.engine}", "name=minus", *spsa.fastchess_args(minus).split(),
               "-each", "proto=uci", limit, f"option.Hash={a.hash}", "option.OwnBook=false",
               "-rounds", str(a.pairs), "-repeat", "-concurrency", str(a.concurrency),
               "-openings", f"file={a.book}", "format=epd", "order=random",
               "-srand", str(zlib.crc32(f"{a.seed}:{rnd}:{shard}:{i}".encode()) % 2**31),
               "-draw", "movenumber=40", "movecount=8", "score=10",
               "-resign", "movecount=3", "score=600",
               "-recover", "-ratinginterval", "0"]
        batch = os.path.join(out, f"batch-s{shard}.log")
        with open(batch, "w") as fh:
            subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
        try:
            ptnml = sprt.ptnml_from_fastchess_log(batch)
        except (ValueError, OSError, TypeError) as exc:
            st.pop("pending", None)
            st["skipped"] = st.get("skipped", 0) + 1
            with open(log, "a") as fh:
                fh.write(f"iter {i}: no result ({exc})\n")
            continue
        r = spsa.update(st, ptnml)
        with open(log, "a") as fh:
            fh.write(f"iter {i}: ptnml {ptnml} W-L {r:+d}\n")
    spsa.save(os.path.join(out, f"r{rnd}-s{shard}.json"), st)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fastchess", required=True)
    ap.add_argument("--book", required=True)
    ap.add_argument("--shards", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--tc", default="8+0.08")
    ap.add_argument("--hash", type=int, default=16)
    ap.add_argument("--combine", choices=("mean", "sum"), default="mean")
    ap.add_argument("--seed", default="local")
    a = ap.parse_args()
    a.engine, a.fastchess, a.book = map(os.path.abspath, (a.engine, a.fastchess, a.book))
    os.makedirs(a.out, exist_ok=True)
    state_path = os.path.join(a.out, "state.json")
    state = spsa.load(state_path if os.path.exists(state_path) else a.params)
    done = len(state.get("history", [])) if os.path.exists(state_path) else 0
    for rnd in range(done + 1, a.rounds + 1):
        threads = [threading.Thread(target=run_chain, args=(a, state, rnd, s, a.out))
                   for s in range(a.shards)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        shards = [spsa.load(os.path.join(a.out, f"r{rnd}-s{s}.json")) for s in range(a.shards)]
        new = spsa.merge(state, shards, a.combine)
        spsa.save(os.path.join(a.out, f"result-r{rnd}.json"), new)
        spsa.save(state_path, new)
        with open(os.path.join(a.out, "summary.md"), "a") as fh:
            fh.write(f"# round {rnd}\n\n" + spsa.summary_markdown(state, new))
        state = new
        print(f"round {rnd}/{a.rounds} merged", flush=True)


if __name__ == "__main__":
    main()
