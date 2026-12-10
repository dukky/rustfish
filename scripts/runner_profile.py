#!/usr/bin/env python3
"""Profile a CI runner before it plays games, and optionally scale a time control.

Game workflows run this on every play shard (stdlib only; run with `python3 -I`
because scripts/queue.py shadows the stdlib queue). It records:

- CPU model, logical CPUs, threads per core and L3 as lscpu reports it (a VM's
  view: on shared hosts other tenants may use the same L3);
- the fastchess concurrency and the L3 per concurrently running game;
- a short fixed rustfish `bench` (a fraction of a second), once alone and once
  with `concurrency` copies at the same time (what games see under load).

With `--sf10` it also runs the Stockfish 10 `bench` (default settings: 1 thread,
16 MB hash, depth 13, signature 3939338), the benchmark CCRL uses to find a
machine's equivalent of its reference time control (2'+1" on an i7-4770K,
https://computerchess.org.uk/ccrl/404/about.html). The reference speed is the
i7-4770K figure posted by a CCRL member (1,917,886 nps,
https://talkchess.com/viewtopic.php?p=918869); CCRL publishes no official
number. factor = reference nps / measured nps; the scaled tc is base*factor +
inc*factor.

Modes for the factor:
  ccrl    the median of 3 single runs on an otherwise idle runner (how a tester
          benches a machine, as far as public information says);
  loaded  the mean per-process nps of `concurrency` simultaneous runs (includes
          shared-L3, memory bandwidth and clock effects under full load).

Writes a markdown block to --summary, a JSON record to --json, and with
--tc prints the scaled tc (or the unchanged tc when no --sf10) on stdout.
"""

import argparse
import json
import re
import statistics
import subprocess
import sys

SF10_SIGNATURE = 3939338
REF_NPS = 1917886          # SF10 bench on an i7-4770K (see the module docstring)
FACTOR_RANGE = (0.33, 3.0)  # outside this something is broken: refuse to scale


def lscpu():
    info = {}
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return info
    for line in out.splitlines():
        key, _, val = line.partition(":")
        info[key.strip()] = val.strip()
    return info


def l3_mib(text):
    """'32 MiB (1 instance)' -> 32.0; '1.5 MiB' -> 1.5; KiB/GiB too."""
    m = re.match(r"([\d.]+)\s*([KMG])i?B", text or "")
    if not m:
        return None
    return float(m.group(1)) * {"K": 1 / 1024, "M": 1, "G": 1024}[m.group(2)]


def run_many(cmd, stdin, copies, timeout):
    """Start `copies` processes at once; return their combined stdout+stderr."""
    procs = [subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) for _ in range(copies)]
    outs = []
    for p in procs:
        out, _ = p.communicate(stdin, timeout=timeout)
        outs.append(out)
    return outs


def parse_bench(out):
    nodes = re.search(r"Nodes searched\s*:\s*(\d+)", out)
    nps = re.search(r"Nodes/second\s*:\s*(\d+)", out)
    return (int(nodes.group(1)) if nodes else None, int(nps.group(1)) if nps else None)


def bench(cmd, stdin, copies, timeout=300):
    res = [parse_bench(o) for o in run_many(cmd, stdin, copies, timeout)]
    if any(n is None for _, n in res):
        raise SystemExit(f"bench output not understood for {cmd}")
    return res


def scale_tc(tc, factor):
    """'120+1' -> '93.4+0.779'; '40/120+1' keeps the move count."""
    moves, _, clock = tc.rpartition("/")
    base, _, inc = clock.partition("+")
    fmt = lambda x: f"{x:.3f}".rstrip("0").rstrip(".")
    scaled = fmt(float(base) * factor) + (f"+{fmt(float(inc) * factor)}" if inc else "")
    return f"{moves}/{scaled}" if moves else scaled


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="", help="shard label for the summary")
    ap.add_argument("--concurrency", type=int, required=True, help="fastchess -concurrency")
    ap.add_argument("--engine", help="rustfish binary for the short bench")
    ap.add_argument("--sf10", help="Stockfish 10 binary: measure the CCRL speed factor")
    ap.add_argument("--mode", choices=["ccrl", "loaded"], default="ccrl")
    ap.add_argument("--tc", help="time control to scale; printed on stdout")
    ap.add_argument("--summary", help="append markdown here (e.g. $GITHUB_STEP_SUMMARY)")
    ap.add_argument("--json", help="write the record here")
    a = ap.parse_args()

    cpu = lscpu()
    l3 = cpu.get("L3 cache", "")
    rec = {
        "label": a.label,
        "model": cpu.get("Model name", "unknown"),
        "cpus": int(cpu.get("CPU(s)", "0") or 0),
        "threads_per_core": cpu.get("Thread(s) per core", ""),
        "l3": l3,
        "concurrency": a.concurrency,
    }
    mib = l3_mib(l3)
    if mib is not None:
        rec["l3_mib_per_game"] = round(mib / max(1, a.concurrency), 2)

    if a.engine:
        alone = bench([a.engine], "bench\nquit\n", 1)
        loaded = bench([a.engine], "bench\nquit\n", a.concurrency)
        rec["rustfish_bench_nodes"] = alone[0][0]
        rec["rustfish_nps_alone"] = alone[0][1]
        rec["rustfish_nps_loaded"] = round(statistics.mean(n for _, n in loaded))

    tc_out = a.tc
    if a.sf10:
        singles = [bench([a.sf10, "bench"], "", 1)[0] for _ in range(3)]
        loaded = bench([a.sf10, "bench"], "", a.concurrency)
        if any(n != SF10_SIGNATURE for n, _ in singles + loaded):
            raise SystemExit(f"Stockfish 10 bench signature is not {SF10_SIGNATURE}: wrong build")
        rec["sf10_nps_alone"] = round(statistics.median(n for _, n in singles))
        rec["sf10_nps_loaded"] = round(statistics.mean(n for _, n in loaded))
        rec["mode"] = a.mode
        measured = rec["sf10_nps_alone"] if a.mode == "ccrl" else rec["sf10_nps_loaded"]
        factor = REF_NPS / measured
        if not FACTOR_RANGE[0] <= factor <= FACTOR_RANGE[1]:
            raise SystemExit(f"speed factor {factor:.3f} outside {FACTOR_RANGE}: refusing to scale")
        rec["ref_nps"] = REF_NPS
        rec["factor"] = round(factor, 4)
        if a.tc:
            tc_out = scale_tc(a.tc, factor)
            rec["tc"] = a.tc
            rec["tc_scaled"] = tc_out

    if a.summary:
        rows = [f"#### Runner {a.label}".rstrip(),
                "",
                f"- CPU: {rec['model']}, {rec['cpus']} logical CPUs, threads/core {rec['threads_per_core'] or '?'}",
                f"- L3 (lscpu, VM view): {l3 or '?'}; concurrency {a.concurrency}"
                + (f"; {rec['l3_mib_per_game']} MiB L3 per concurrent game" if "l3_mib_per_game" in rec else "")]
        if a.engine:
            rows.append(f"- rustfish bench ({rec['rustfish_bench_nodes']} nodes): {rec['rustfish_nps_alone']} nps alone, "
                        f"{rec['rustfish_nps_loaded']} nps per process with {a.concurrency} at once")
        if a.sf10:
            rows.append(f"- Stockfish 10 bench: {rec['sf10_nps_alone']} nps alone (median of 3), "
                        f"{rec['sf10_nps_loaded']} nps per process with {a.concurrency} at once; "
                        f"reference i7-4770K {REF_NPS}")
            rows.append(f"- Speed factor ({a.mode}): {rec['factor']}"
                        + (f"; tc {a.tc} -> {rec['tc_scaled']}" if a.tc else ""))
        with open(a.summary, "a") as fh:
            fh.write("\n".join(rows) + "\n\n")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rec, fh, sort_keys=True)
    print(json.dumps(rec, sort_keys=True), file=sys.stderr)
    if a.tc:
        print(tc_out)


if __name__ == "__main__":
    main()
