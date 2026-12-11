#!/usr/bin/env python3
"""Paired CCRL ladder delta: the Elo difference between two engine builds that
played the same ladder schedule (same seed, anchors, tc, games per anchor).

  extract   PGNs of one ladder run -> one JSON line per game (the
            ccrl-ladder-results artifact's games.jsonl; ccrl-ladder.yml runs it)
  compare   two games.jsonl files -> rating difference new - old with a 95% CI

With the same `seed` input, ccrl-ladder.yml gives every shard the same fastchess
-srand, so round i of shard s against anchor a opens with the same book line in
both runs, and the colours inside a -repeat pair follow the same order. Games
therefore pair up by (anchor, shard, game index), where the game index is
"<round>.<1|2>" (1 = rustduck White, the first game of fastchess's pair). The
pairing checks that anchor, opening and colour agree and fails loudly if any
paired game differs: then the runs were not comparable.

The CI is a stratified bootstrap over fastchess game pairs (both colours of one
round), resampled within each anchor so the per-anchor game counts stay fixed;
each replicate refits both ratings (the ladder's ML fit) and takes the
difference. Anchor CCRL errors cancel in a difference, so they are left out.
The report also gives each run's own rating, the correlation of paired game
scores and the unpaired CI the same games would give, which shows what the
pairing bought. Stdlib only.

  python3 scripts/ladder_delta.py extract --engine rustduck games/*.pgn > games.jsonl
  python3 scripts/ladder_delta.py compare old/games.jsonl new/games.jsonl \\
      --anchors scripts/anchors-elite.json [--json delta.json]
"""
import argparse
import json
import math
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ccrl_ladder import canon, game_sd, iter_games, ml_rating  # noqa: E402

Z95 = 1.96
FILE_RE = re.compile(r"games-(.+)-(\d+)\.pgn$")
# Default delta anchors: within WINDOW of our current CCRL estimate, where a
# game says the most about a rating difference.
CURRENT_CCRL, WINDOW = 3666, 120


def delta_anchors(anchors_file, center=CURRENT_CCRL, window=WINDOW):
    with open(anchors_file) as fh:
        anchors = json.load(fh)["anchors"]
    return [a["name"] for a in anchors if abs(a["ccrl"] - center) <= window]


def extract(paths, engine="rustduck"):
    """Rows {shard, game, anchor, opening, colour, result, score} for each
    finished game in ladder PGNs named games-<anchor>-<shard>.pgn."""
    rows = []
    for path in paths:
        m = FILE_RE.search(os.path.basename(path))
        if not m:
            sys.exit(f"{path}: not a ladder PGN name (games-<anchor>-<shard>.pgn)")
        anchor, shard = m.group(1), int(m.group(2))
        for g in iter_games(path):
            white, black, result = canon(g.get("White"), engine), canon(g.get("Black"), engine), g.get("Result")
            if engine not in (white, black) or result not in ("1-0", "0-1", "1/2-1/2"):
                continue
            opp = black if white == engine else white
            if opp != anchor:
                sys.exit(f"{path}: opponent {opp!r} is not the file's anchor {anchor!r}")
            colour = "white" if white == engine else "black"
            score = 0.5 if result == "1/2-1/2" else float((result == "1-0") == (colour == "white"))
            rows.append({"shard": shard, "game": f"{g.get('Round', '?')}.{1 if colour == 'white' else 2}",
                         "anchor": anchor, "opening": g.get("FEN") or g["_opening"],
                         "colour": colour, "result": result, "score": score})
    return rows


def load(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pair(old, new):
    """{(anchor, shard, game): (old row, new row)} plus the unpaired counts.
    SystemExit if a paired game differs in anchor, opening or colour, or if a
    run has two games with the same key."""
    def index(rows, name):
        out = {}
        for r in rows:
            key = (r["anchor"], r["shard"], r["game"])
            if key in out:
                sys.exit(f"{name}: two games with key {key}: not a seeded ladder run?")
            out[key] = r
        return out
    a, b = index(old, "old"), index(new, "new")
    pairs, bad = {}, []
    for key in sorted(a.keys() & b.keys()):
        ra, rb = a[key], b[key]
        diff = [f for f in ("anchor", "opening", "colour") if ra[f] != rb[f]]
        if diff:
            bad.append(f"{key}: {', '.join(f'{f} {ra[f]!r} vs {rb[f]!r}' for f in diff)}")
        pairs[key] = (ra, rb)
    if bad:
        sys.exit(f"{len(bad)} paired games differ (different seed, anchors, tc or games per anchor?):\n  "
                 + "\n  ".join(bad[:10]))
    return pairs, len(a.keys() - b.keys()), len(b.keys() - a.keys())


def rows_for(units, ccrl, side):
    """Per-anchor rows for ml_rating/game_sd from units [(anchor, [(old, new), ...])]."""
    acc = {}
    for anchor, games in units:
        s = acc.setdefault(anchor, {"wins": 0, "draws": 0, "losses": 0})
        for g in games:
            sc = g[side]
            s["wins" if sc == 1.0 else "draws" if sc == 0.5 else "losses"] += 1
    rows = []
    for anchor, s in acc.items():
        n = s["wins"] + s["draws"] + s["losses"]
        rows.append(dict(s, anchor=anchor, ccrl=ccrl[anchor], games=n,
                         score=(s["wins"] + 0.5 * s["draws"]) / n))
    return rows


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return None if sxx == 0 or syy == 0 else sxy / math.sqrt(sxx * syy)


def compare(old, new, ccrl, boot=2000, seed=1):
    pairs, only_old, only_new = pair(old, new)
    if not pairs:
        sys.exit("no paired games")
    unknown = {k[0] for k in pairs} - ccrl.keys()
    if unknown:
        sys.exit(f"anchors not in the anchors file: {sorted(unknown)}")
    # Units: one fastchess round (both colours) per (anchor, shard, round).
    units = {}
    for (anchor, shard, game), (ra, rb) in pairs.items():
        units.setdefault((anchor, shard, game.rsplit(".", 1)[0]), []).append((ra["score"], rb["score"]))
    by_anchor = {}
    for (anchor, _, _), games in sorted(units.items()):
        by_anchor.setdefault(anchor, []).append(games)
    flat = [(a, g) for a, gs in by_anchor.items() for g in gs]

    def ratings(sample):
        return ml_rating(rows_for(sample, ccrl, 0)), ml_rating(rows_for(sample, ccrl, 1))

    r_old, r_new = ratings(flat)
    rng = random.Random(seed)
    reps = []
    for _ in range(boot):
        sample = [(a, rng.choice(gs)) for a, gs in by_anchor.items() for _ in gs]
        reps.append(ratings(sample))
    d = sorted(n - o for o, n in reps)
    mean = lambda xs: sum(xs) / len(xs)
    sd = lambda xs: math.sqrt(sum((x - mean(xs)) ** 2 for x in xs) / (len(xs) - 1))
    sd_paired = sd(d)
    sd_unpaired = math.hypot(sd([o for o, _ in reps]), sd([n for _, n in reps]))
    delta = r_new - r_old
    lo, hi = d[int(0.025 * (boot - 1))], d[int(math.ceil(0.975 * (boot - 1)))]
    xs = [o for _, gs in flat for o, _ in gs]
    ys = [n for _, gs in flat for _, n in gs]
    per_anchor = {}
    for a, gs in by_anchor.items():
        g = [x for u in gs for x in u]
        per_anchor[a] = {"games": len(g), "old_score": round(mean([o for o, _ in g]), 4),
                         "new_score": round(mean([n for _, n in g]), 4)}

    def own(side, r):
        half = Z95 * game_sd(r, rows_for(flat, ccrl, side))
        return {"rating": round(r, 1), "ci_games_only": [round(r - half, 1), round(r + half, 1)]}

    return {
        "delta": round(delta, 2),
        "ci95": [round(lo, 2), round(hi, 2)],
        "ci_method": f"stratified paired bootstrap over game pairs, {boot} resamples (percentile)",
        "sd_paired": round(sd_paired, 2),
        "sd_unpaired": round(sd_unpaired, 2),
        "ci95_unpaired_normal": [round(delta - Z95 * sd_unpaired, 2), round(delta + Z95 * sd_unpaired, 2)],
        "variance_reduction": round(1 - (sd_paired / sd_unpaired) ** 2, 3) if sd_unpaired else None,
        "correlation": None if (c := pearson(xs, ys)) is None else round(c, 3),
        "old": own(0, r_old),
        "new": own(1, r_new),
        "paired_games": len(pairs),
        "unpaired_old": only_old,
        "unpaired_new": only_new,
        "per_anchor": per_anchor,
    }


def report(res):
    print(f"paired games: {res['paired_games']} (dropped unpaired: old {res['unpaired_old']}, "
          f"new {res['unpaired_new']})")
    for side in ("old", "new"):
        r = res[side]
        print(f"{side}: {r['rating']:.1f} (95% CI from games only {r['ci_games_only'][0]:.1f} .. "
              f"{r['ci_games_only'][1]:.1f})")
    for a, s in res["per_anchor"].items():
        print(f"  {a:22s} {s['games']:5d} games  old {s['old_score']:.3f}  new {s['new_score']:.3f}")
    print(f"correlation of paired game scores: {res['correlation']}")
    print(f"sd paired {res['sd_paired']:.2f} vs unpaired {res['sd_unpaired']:.2f} "
          f"(variance reduction {res['variance_reduction']})")
    print(f"delta new - old: {res['delta']:+.2f} Elo, 95% CI [{res['ci95'][0]:+.2f}, {res['ci95'][1]:+.2f}] "
          f"(unpaired would be [{res['ci95_unpaired_normal'][0]:+.2f}, {res['ci95_unpaired_normal'][1]:+.2f}])")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("--engine", default="rustduck")
    ex.add_argument("pgns", nargs="+")
    cp = sub.add_parser("compare")
    cp.add_argument("old")
    cp.add_argument("new")
    cp.add_argument("--anchors", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                      "anchors-elite.json"))
    cp.add_argument("--boot", type=int, default=2000)
    cp.add_argument("--json", help="also write the result here")
    args = ap.parse_args()
    if args.cmd == "extract":
        for row in extract(args.pgns, args.engine):
            print(json.dumps(row, sort_keys=True))
        return
    with open(args.anchors) as fh:
        ccrl = {a["name"]: a["ccrl"] for a in json.load(fh)["anchors"]}
    res = compare(load(args.old), load(args.new), ccrl, boot=args.boot)
    report(res)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=1, sort_keys=True)
            fh.write("\n")


if __name__ == "__main__":
    main()
