#!/usr/bin/env python3
"""Drive the GitHub Actions test pipeline from the laptop (needs `gh`).

  sprt <branch>   (branch must already be pushed) dispatch an SPRT of <branch> vs main, follow
                  every wave to a verdict, append it to tests/sprt-log.jsonl
  ladder          dispatch the CCRL ladder on main, wait, append the rating
                  to tests/ladder-log.jsonl
  ladder-delta    play two builds through the same seeded CCRL ladder (same
                  openings, colours and anchors per game) and report the paired
                  Elo difference new - old (scripts/ladder_delta.py)
  status          show recent SPRT / ladder runs

Examples:
  python3 scripts/ci.py sprt tm-soft-limit                  # STC gainer [0, 10]
  python3 scripts/ci.py sprt tm-soft-limit --ltc            # LTC non-regression [-5, 0]
  python3 scripts/ci.py sprt tm-soft-limit --ltc --gainer   # LTC gainer [0, 10] (time management)
  python3 scripts/ci.py sprt refactor-movegen --nonreg      # must not lose [-5, 0]
  python3 scripts/ci.py sprt my-branch --no-wait            # dispatch and exit
  python3 scripts/ci.py sprt --resume <test_id>             # re-attach to a test
  python3 scripts/ci.py sprt my-net --nodes 200000          # DIAGNOSTIC: fixed nodes per move
  python3 scripts/ci.py sprt main --ltc --gainer --tb cand  # TB gain: main+Syzygy vs main
  python3 scripts/ci.py ladder --tb                         # ladder, Syzygy 3-4-5 for all engines
  python3 scripts/ci.py ladder-delta --old <sha> --new <sha> --tc 40+0.4   # paired delta
  python3 scripts/ci.py sprt lazy-smp --threads 4           # SMP: both engines at Threads=4
  python3 scripts/ci.py sprt lazy-smp --base lazy-smp --threads 4 --base-threads 1  # scaling

--nodes N plays both engines at N nodes per move (no clock): it separates eval
quality from speed. It is a diagnostic only, never an acceptance test: the run
and log entry are labelled fixed-nodes, and the queue never uses it.

--tb cand|both gives Syzygy 3-4-5 (cached on the runners, scripts/fetch_syzygy.py)
to the candidate only or to both engines; the default (none) plays without.

--threads N sets option.Threads=N for both engines (--base-threads M overrides
the base's); the workflow then plays nproc / max(N, M) games per runner at once
so the runners' 4 vCPUs are not oversubscribed. Default 1: settings unchanged.
SMP games cost about N times the runner time of 1-thread games.
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(ROOT, "tests")

with open(os.path.join(ROOT, "scripts", "queue-settings.json")) as _fh:
    _QCFG = json.load(_fh)
# The merge queue's foreground width (queue-settings.json lanes): 20 runners
# minus the background lane minus the queue's own job. A hand SPRT uses no
# more, so it fits beside the background lane; wave sizes follow the queue's
# stc / ltc-gainer modes, so the game caps match too.
FOREGROUND = 19 - int(_QCFG.get("lanes", {}).get("background_parallel", 6))


def _profile(mode):
    m = _QCFG["modes"][mode]
    return {"tc": m["tc"], "hash": m["hash"], "shards": FOREGROUND, "rounds_per_shard": m["rounds_per_shard"],
            "max_rounds_per_shard": m.get("max_rounds_per_shard", m["rounds_per_shard"])}


PROFILES = {
    # rounds_per_shard is the first wave; each later wave doubles up to the max.
    "stc": _profile("stc"),
    "ltc": _profile("ltc-gainer"),
}


def gh(*args, capture=True):
    # Read-only calls retry through network blips; dispatches never retry, so a
    # lost response can't launch a test twice.
    attempts = 1 if args[:2] == ("workflow", "run") else 6
    for attempt in range(attempts):
        res = subprocess.run(["gh", *args], cwd=ROOT, capture_output=capture, text=True)
        if res.returncode == 0:
            return res.stdout if capture else ""
        if attempt + 1 < attempts:
            time.sleep(30 * (attempt + 1))
    sys.exit(f"gh {' '.join(args)} failed:\n{res.stderr if capture else ''}")


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def append_log(name, record):
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, name), "a") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def runs_titled(workflow, needle):
    out = gh("run", "list", "--workflow", workflow, "--limit", "60",
             "--json", "databaseId,displayTitle,status,conclusion,createdAt,url")
    return [r for r in json.loads(out) if needle in r["displayTitle"]]


def wait_for_run(run_id, quiet=False):
    while True:
        info = json.loads(gh("run", "view", str(run_id), "--json", "status,conclusion"))
        if info["status"] == "completed":
            return info["conclusion"]
        if not quiet:
            print(".", end="", flush=True)
        time.sleep(60)


def download_json(run_id, artifact, filename):
    with tempfile.TemporaryDirectory() as tmp:
        # Artifacts can lag the run's completion or hit network blips; retry.
        for attempt in range(6):
            res = subprocess.run(["gh", "run", "download", str(run_id), "-n", artifact, "-D", tmp],
                                 cwd=ROOT, capture_output=True, text=True)
            if res.returncode == 0:
                with open(os.path.join(tmp, filename)) as fh:
                    return json.load(fh)
            time.sleep(30 * (attempt + 1))
        return None


def follow_sprt(test_id):
    """Wait for each wave in turn until one reports final, and return its result."""
    wave = 1
    while True:
        title = f"SPRT {test_id} wave {wave}"
        deadline = time.time() + 600
        runs = []
        while not runs:
            runs = [r for r in runs_titled("sprt.yml", f"SPRT {test_id} ")
                    if r["displayTitle"] == title]
            if not runs:
                if time.time() > deadline:
                    sys.exit(f"no run titled {title!r} appeared; check the previous wave's report job")
                time.sleep(15)
        run = runs[0]
        print(f"wave {wave}: {run['url']} ", end="", flush=True)
        conclusion = wait_for_run(run["databaseId"])
        res = download_json(run["databaseId"], "sprt-result", "sprt-result.json")
        if res is None:
            sys.exit(f"\nwave {wave} ended {conclusion} without a result artifact: {run['url']}")
        print(f" LLR {res['llr']:+.2f}, Elo {res['elo']:+.1f}, {res['games']} games -> {res['status']}")
        if res["final"]:
            res["url"] = run["url"]
            return res
        wave += 1


def cmd_sprt(args):
    if args.resume:
        test_id = args.resume
    else:
        branch = args.candidate or sys.exit("candidate branch required")
        remote = git("ls-remote", "origin", f"refs/heads/{branch}")
        if not remote:
            sys.exit(f"branch {branch!r} is not on origin; push it first: git push -u origin {branch}")
        local = git("rev-parse", "--verify", "--quiet", branch) if branch else ""
        if local and remote.split()[0] != local:
            print(f"warning: origin/{branch} ({remote.split()[0][:7]}) differs from local ({local[:7]})")
        profile = "ltc" if args.ltc else "stc"
        settings = dict(PROFILES[profile])
        # An LTC run confirms an STC pass, so it defaults to non-regression:
        # a real gain clears [-5, 0] in far fewer games than [0, 5].
        # --ltc alone means non-regression, but explicit --elo0/--elo1 always win
        # (gen 12 and main+TB LTCs were silently run at [-5, 0] despite --elo0 0 --elo1 5).
        explicit = args.elo0 is not None or args.elo1 is not None
        nonreg = args.nonreg or (args.ltc and not args.gainer and not explicit)
        elo0, elo1 = (-5, 0) if nonreg else (args.elo0 if args.elo0 is not None else 0,
                                             args.elo1 if args.elo1 is not None else 10)
        settings.update(elo0=elo0, elo1=elo1, max_waves=args.max_waves)
        if args.nodes:
            # Diagnostic: fixed nodes per move instead of a clock. The workflow
            # passes a tc of the form "nodes=N" to fastchess as-is.
            if args.ltc:
                sys.exit("--nodes and --ltc are exclusive")
            settings["tc"] = f"nodes={args.nodes}"
            profile = f"DIAG-nodes{args.nodes}"
        if args.tb != "none":
            # Only set when used, so default settings stay byte-identical.
            settings["tb"] = args.tb
            profile += f"-tb{args.tb}"
        base_threads = args.base_threads if args.base_threads is not None else args.threads
        if args.threads != 1 or base_threads != 1:
            # Only set when used, so default settings stay byte-identical.
            settings["threads"] = args.threads
            if base_threads != args.threads:
                settings["base_threads"] = base_threads
            profile += f"-t{args.threads}" + (f"v{base_threads}" if base_threads != args.threads else "")
        # Pin both refs to SHAs now: a test may sit queued for hours, and main
        # (or the candidate branch) moving meanwhile must not change what it tests.
        cand_sha = remote.split()[0]
        base_remote = git("ls-remote", "origin", f"refs/heads/{args.base}")
        base_sha = base_remote.split()[0] if base_remote else args.base
        settings.update(candidate_name=branch, base_name=args.base)
        stamp = datetime.datetime.now().strftime("%m%d-%H%M")
        test_id = f"{re.sub(r'[^A-Za-z0-9._-]', '-', branch)}-{profile}-{stamp}"
        gh("workflow", "run", "sprt.yml", "--ref", args.workflow_ref,
           "-f", f"test_id={test_id}", "-f", f"candidate={cand_sha}", "-f", f"base={base_sha}",
           "-f", f"settings={json.dumps(settings)}", capture=False)
        print(f"dispatched {test_id}: {branch} ({cand_sha[:7]}) vs {args.base} ({base_sha[:7]}), "
              f"{settings['tc']}, [{elo0}, {elo1}]")
        if args.no_wait:
            print(f"re-attach later with: python3 scripts/ci.py sprt --resume {test_id}")
            return
    res = follow_sprt(test_id)
    if str(res.get("tc", "")).startswith("nodes="):
        res["diagnostic"] = "fixed-nodes"
    res["logged_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    append_log("sprt-log.jsonl", res)
    verdict = {"H1": "PASSED", "H0": "FAILED"}.get(res["status"], res["status"].upper())
    if res.get("diagnostic"):
        verdict = f"DIAGNOSTIC {res['tc']} (not an acceptance test) {verdict}"
    print(f"\n{verdict}: {res['candidate']} vs {res['base']}  Elo {res['elo']:+.1f} "
          f"(95% CI {res['elo_ci95'][0]:+.1f} .. {res['elo_ci95'][1]:+.1f}), {res['games']} games")
    print("logged to tests/sprt-log.jsonl")


LADDER_ANCHORS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                           "queue-settings.json")))["ladder"]


def cmd_ladder(args):
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    gh("workflow", "run", "ccrl-ladder.yml", "--ref", args.ref,
       "-f", f"games_per_anchor={args.games}", "-f", f"tc={args.tc}",
       *(["-f", "tb=true"] if args.tb else []),
       "-f", f"max_parallel={FOREGROUND}",
       # the queue's anchor set (elite anchors); the anchors.json default is the
       # old weak set, which we now score ~100% against
       *[a for k in ("anchors_file", "anchors") for a in ("-f", f"{k}={LADDER_ANCHORS[k]}")],
       capture=False)
    time.sleep(10)
    run = json.loads(gh("run", "list", "--workflow", "ccrl-ladder.yml", "--limit", "1",
                        "--json", "databaseId,url,headSha"))[0]
    print(f"ladder {run['url']} ", end="", flush=True)
    wait_for_run(run["databaseId"])
    res = download_json(run["databaseId"], "ccrl-ladder-results", "results.json")
    if res is None:
        sys.exit(f"\nladder finished without results: {run['url']}")
    res.update(url=run["url"], sha=run["headSha"], tc=args.tc, logged_at=stamp)
    if args.tb:
        res["tb"] = "syzygy-345"
    append_log("ladder-log.jsonl", res)
    print(f"\nCCRL Blitz-scale {res['rating']:.0f} (95% CI {res['ci'][0]:.0f} .. {res['ci'][1]:.0f}), "
          f"{res['games']} games; logged to tests/ladder-log.jsonl")


def cmd_ladder_delta(args):
    """Two ladder runs with one shared seed, then the paired delta."""
    import random
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import ladder_delta
    anchors_file = os.path.join(ROOT, LADDER_ANCHORS["anchors_file"])
    anchors = args.anchors or ",".join(ladder_delta.delta_anchors(anchors_file))
    print(f"anchors: {anchors}")
    if args.games_per_anchor % 4:
        sys.exit("--games-per-anchor must be a multiple of 4 (2 shards x 2 colours)")
    old, new = git("rev-parse", args.old), git("rev-parse", args.new)
    if old == new:  # the two runs are told apart by their titles ("seed <seed> <sha>")
        sys.exit("--old and --new are the same commit")
    seed = args.seed or str(random.randrange(10 ** 8, 10 ** 9))
    # Both runs at once, each on half the foreground, so together they fit
    # beside the background lane like one ladder.
    par = max(1, FOREGROUND // 2)
    runs = {}
    for name, sha in (("old", old), ("new", new)):
        gh("workflow", "run", "ccrl-ladder.yml", "--ref", args.workflow_ref,
           "-f", f"engine_ref={sha}", "-f", f"seed={seed}", "-f", f"tc={args.tc}",
           "-f", f"games_per_anchor={args.games_per_anchor}", "-f", f"anchors={anchors}",
           "-f", f"anchors_file={LADDER_ANCHORS['anchors_file']}", "-f", f"max_parallel={par}",
           *(["-f", "tb=true"] if args.tb else []), capture=False)
    for name, sha in (("old", old), ("new", new)):
        title = f"seed {seed} {sha}"
        for _ in range(20):
            found = runs_titled("ccrl-ladder.yml", title)
            if found:
                runs[name] = found[0]
                break
            time.sleep(15)
        else:
            sys.exit(f"could not find the {name} run ({title})")
        print(f"{name} {sha[:7]}: {runs[name]['url']}")
    for name in ("old", "new"):
        wait_for_run(runs[name]["databaseId"])
    out_dir = os.path.join(ROOT, "tmp", "ladder-delta", seed)
    paths = {}
    for name in ("old", "new"):
        d = os.path.join(out_dir, name)
        os.makedirs(d, exist_ok=True)
        res = subprocess.run(["gh", "run", "download", str(runs[name]["databaseId"]),
                              "-n", "ccrl-ladder-results", "-D", d], cwd=ROOT,
                             capture_output=True, text=True)
        paths[name] = os.path.join(d, "games.jsonl")
        if res.returncode != 0 or not os.path.exists(paths[name]):
            sys.exit(f"\n{name} run has no games.jsonl: {runs[name]['url']}\n{res.stderr}")
    with open(os.path.join(ROOT, LADDER_ANCHORS["anchors_file"])) as fh:
        ccrl = {a["name"]: a["ccrl"] for a in json.load(fh)["anchors"]}
    print()
    res = ladder_delta.compare(ladder_delta.load(paths["old"]), ladder_delta.load(paths["new"]), ccrl)
    ladder_delta.report(res)
    res.update(old=dict(res["old"], sha=old, url=runs["old"]["url"]),
               new=dict(res["new"], sha=new, url=runs["new"]["url"]), seed=seed, tc=args.tc,
               anchors=anchors, games_per_anchor=args.games_per_anchor,
               logged_at=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    with open(os.path.join(out_dir, "delta.json"), "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"written to {os.path.relpath(out_dir, ROOT)}/delta.json")


def cmd_status(_args):
    for wf in ("sprt.yml", "ccrl-ladder.yml"):
        print(f"== {wf}")
        out = gh("run", "list", "--workflow", wf, "--limit", "8",
                 "--json", "displayTitle,status,conclusion,createdAt")
        for r in json.loads(out):
            print(f"  {r['createdAt'][:16]}  {r['status']:<11} {r['conclusion'] or '':<9} {r['displayTitle']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("sprt")
    sp.add_argument("candidate", nargs="?")
    sp.add_argument("--base", default="main")
    sp.add_argument("--ltc", action="store_true", help="60+0.6 instead of 10+0.1")
    sp.add_argument("--nonreg", action="store_true", help="non-regression bounds [-5, 0]")
    sp.add_argument("--gainer", action="store_true", help="with --ltc: gainer bounds instead of non-regression")
    sp.add_argument("--elo0", type=float, default=None)
    # [0, 10] while the big gains are being harvested: same 5% false-accept
    # rate, ~4x faster on borderline patches, but real +2..5 gains often fail.
    # Return to --elo1 5 once typical patches get small.
    sp.add_argument("--elo1", type=float, default=None)
    sp.add_argument("--max-waves", type=int, default=10)
    sp.add_argument("--nodes", type=int, metavar="N",
                    help="DIAGNOSTIC ONLY: fixed N nodes per move instead of a clock; never an acceptance test")
    sp.add_argument("--tb", choices=("none", "cand", "both"), default="none",
                    help="Syzygy 3-4-5 for the candidate only or both engines (default none)")
    sp.add_argument("--threads", type=int, default=1, metavar="N",
                    help="option.Threads for both engines (SMP tests; default 1)")
    sp.add_argument("--base-threads", type=int, default=None, metavar="M",
                    help="option.Threads for the base only (scaling tests; default --threads)")
    sp.add_argument("--workflow-ref", default="main",
                    help="branch whose sprt.yml runs (to try a workflow change before it lands)")
    sp.add_argument("--no-wait", action="store_true")
    sp.add_argument("--resume", metavar="TEST_ID")
    sp.set_defaults(func=cmd_sprt)

    lp = sub.add_parser("ladder")
    lp.add_argument("--ref", default="main")
    lp.add_argument("--games", type=int, default=int(LADDER_ANCHORS["games_per_anchor"]),
                    help="games per anchor (default: the queue's)")
    lp.add_argument("--tc", default="120+1")
    lp.add_argument("--tb", action="store_true", help="Syzygy 3-4-5 for rustduck and every anchor")
    lp.set_defaults(func=cmd_ladder)

    dp = sub.add_parser("ladder-delta", help="paired delta between two builds on one seeded ladder")
    dp.add_argument("--old", required=True, help="baseline sha or ref (must be pushed)")
    dp.add_argument("--new", required=True, help="candidate sha or ref (must be pushed)")
    dp.add_argument("--tc", default="40+0.4")
    dp.add_argument("--games-per-anchor", type=int, default=96)
    dp.add_argument("--anchors", help="comma-separated; default: anchors within +-120 CCRL of ~3666")
    dp.add_argument("--seed", help="fastchess seed shared by both runs (default: random)")
    dp.add_argument("--tb", action="store_true", help="Syzygy 3-4-5 for every engine")
    dp.add_argument("--workflow-ref", default="main",
                    help="branch whose ccrl-ladder.yml runs (to try a workflow change before it lands)")
    dp.set_defaults(func=cmd_ladder_delta)

    st = sub.add_parser("status")
    st.set_defaults(func=cmd_status)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
