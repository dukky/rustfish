#!/usr/bin/env python3
"""Aggregate decisive mistakes into categories with expected-score shares.

Inputs: mistakes JSONL (mistakes.py final), probe JSONL (probe.py), the
per-game summaries. Prints markdown tables; optionally writes an EPD set of
the decisive positions (bm = reference move, am = our game move) and a
per-mistake CSV-ish JSONL with every derived feature.

Weights: a mistake's weight is its expected-score loss (reference WDL), so
category shares are shares of the expected score we gave away through
single >= thr mistakes. Shares get bootstrap CIs over games; counts get
Wilson CIs.

Usage: analyze.py --mistakes m.jsonl --probe p.jsonl --games s.jsonl
       [--epd out.epd] [--rows rows.jsonl] [--thr 0.10]
"""
import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from board import Board, VALUE  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))


def balance(b, us_white):
    w, bl, _ = b.material()
    return (w - bl) if us_white else (bl - w)


def pv_swing(fen, pv, us_white, maxply=10):
    """Material change for us along a PV, read after our replies (settled)."""
    b = Board(fen)
    base = balance(b, us_white)
    worst = best = 0
    first = None
    for j, u in enumerate(pv[:maxply]):
        try:
            cap, chk, capv, piece = b.classify(u)
            if first is None:
                first = (cap, chk, piece)
            b.push_uci(u)
        except Exception:
            break
        # settled points: the side that started the PV has just been answered
        if j % 2 == 1:
            d = balance(b, us_white) - base
            worst = min(worst, d)
            best = max(best, d)
    return worst, best, first


def phase_name(npm):
    if npm == 0:
        return "pawn endgame"
    if npm <= 20:
        return "endgame"
    if npm <= 45:
        return "middlegame"
    return "opening/early mg"


def king_zone_attacks(b, white):
    k = b.king_sq(white)
    if k is None:
        return 0
    f0, r0 = k % 8, k // 8
    n = 0
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1, 2 if white else -2):
            f, r = f0 + df, r0 + dr
            if 0 <= f < 8 and 0 <= r < 8 and b.attacked(r * 8 + f, not white):
                n += 1
    return n


def passers(b, white):
    """Passed pawns of a side: list of relative ranks (2..7)."""
    out = []
    me, them = ("P", "p") if white else ("p", "P")
    for s, p in enumerate(b.b):
        if p != me:
            continue
        f, r = s % 8, s // 8
        blocked = False
        for ff in (f - 1, f, f + 1):
            if not 0 <= ff < 8:
                continue
            rng = range(r + 1, 8) if white else range(0, r)
            for rr in rng:
                if b.b[rr * 8 + ff] == them:
                    blocked = True
        if not blocked:
            out.append(r + 1 if white else 8 - r)
    return out


def ok(ref_after, move, e_pre, thr):
    if move is None or move not in ref_after:
        return None
    return e_pre - ref_after[move] < thr


def fix_depth(trace, ref_after, e_pre, thr):
    """First (depth, nodes) from which every later iteration's move is OK."""
    res = None
    for t in trace:
        d, n, m = t[0], t[1], t[2]
        good = ok(ref_after, m, e_pre, thr)
        if good:
            if res is None:
                res = (d, n)
        else:
            res = None
    return res


def features(m, p, thr):
    us_white = m["fen"].split()[1] == "w"
    b = Board(m["fen"])
    f = {"key": m["key"], "gid": m["gid"], "score_us": m["score_us"], "loss": m["loss"], "first": m["first"],
         "e_pre": m["e_pre"], "e_post": m["e_post"], "fen": m["fen"], "move": m["move"], "san": m["san"],
         "best": m["best"]}
    f["npm"] = b.phase()
    f["phase"] = phase_name(f["npm"])
    f["mat"] = balance(b, us_white)
    f["in_check"] = b.in_check()
    cap, chk, capv, piece = b.classify(m["move"])
    f["our_capture"], f["our_check"], f["our_piece"] = cap, chk, piece
    if m["best"]:
        bc, bk, _, bp = b.classify(m["best"])
        f["best_capture"], f["best_check"], f["best_piece"] = bc, bk, bp
    nb = Board(m["next_fen"])
    rp = m["ref_post"]
    worst, _, first = pv_swing(m["next_fen"], rp["pv"] or [], us_white)
    _, gain, bfirst = pv_swing(m["fen"], m["ref_pre"]["pv"] or [], us_white)
    f["refute_swing"] = worst
    f["refute_first"] = first
    f["missed_gain"] = gain
    allowed_mate = rp["mate"] is not None and rp["mate"] > 0
    missed_mate = m["ref_pre"]["mate"] is not None and m["ref_pre"]["mate"] > 0
    if allowed_mate or missed_mate:
        tac = "mate"
    elif worst <= -2:
        tac = "tactic: forcing refutation" if first and (first[0] or first[1]) else "tactic: quiet-move refutation"
    elif gain >= 2:
        tac = "missed winning shot" if bfirst and (bfirst[0] or bfirst[1]) else "missed quiet win of material"
    else:
        tac = "positional (no material swing in ref PV)"
    f["tactical"] = tac
    f["tactic_bin"] = "tactical" if tac != "positional (no material swing in ref PV)" else "quiet/positional"
    post_cp = rp["cp"]
    f["draw_allowed"] = (rp["mate"] is None and post_cp == 0 and m["e_pre"] >= 0.6 and 0.45 <= m["e_post"] <= 0.55)
    f["halfmove"] = m["halfmove"]
    f["kz_us"] = king_zone_attacks(b, us_white)
    f["kz_them"] = king_zone_attacks(b, not us_white)
    pu, pt = passers(b, us_white), passers(b, not us_white)
    f["passers_us"], f["passers_them"] = len(pu), len(pt)
    f["race"] = bool(pu and pt and max(pu) >= 5 and max(pt) >= 5)
    f["their_far_passer"] = bool(pt and max(pt) >= 6)
    # our printed eval vs reference after the move (us POV, cp)
    if m["our_ev"] is not None and post_cp is not None and abs(m["our_ev"]) < 5000:
        sf_us = -post_cp  # post position: opponent to move
        f["ev_gap"] = m["our_ev"] - sf_us
    else:
        f["ev_gap"] = None
    if p:
        ra = p["ref_after"]
        o, c = p["ours"], p["peer"]
        for name, src in (("ours", o), ("peer", c)):
            for n, r in src.items():
                f["%s_%s_ok" % (name, n)] = ok(ra, r["best"], m["e_pre"], thr)
                f["%s_%s_depth" % (name, n)] = r["depth"]
                f["%s_%s_move" % (name, n)] = r["best"]
            big = max(src, key=int)
            fd = fix_depth(src[big].get("trace", []), ra, m["e_pre"], thr)
            f["%s_fix" % name] = fd
        f["reproduces"] = o[min(o, key=int)]["best"] == m["move"]
        af = p["ours_after"]
        for n in ("200000", "1000000"):
            try:
                bcp, mcp = af[m["best"]][n]["cp"], af[m["move"]][n]["cp"]
                f["after_pref_best_%s" % n] = (bcp - mcp) if (bcp is not None and mcp is not None) else None
            except KeyError:
                f["after_pref_best_%s" % n] = None
    return f


def depth_class(f):
    if f.get("ours_200000_ok") is None:
        return "unprobed"
    if f["ours_200000_ok"] and not f["reproduces"]:
        return "A. not reproduced fresh (ours@200k OK)"
    if f["ours_200000_ok"]:
        return "A. not reproduced fresh (ours@200k OK)"
    peer = f.get("peer_200000_ok")
    if not peer:
        if f.get("peer_4000000_ok") or f.get("peer_1000000_ok"):
            return "B. both miss at 200k (peer fixes by 4M)"
        return "C. both miss at 200k and peer at 4M (hard)"
    if f.get("ours_1000000_ok"):
        return "D. peer@200k OK, ours fixes at 1M (5x)"
    if f.get("ours_4000000_ok"):
        return "E. peer@200k OK, ours fixes only at 4M (20x)"
    return "F. peer@200k OK, ours wrong even at 4M"


def boot_share(rows, key, weight="loss", iters=1000, seed=1):
    games = defaultdict(list)
    for r in rows:
        games[r["gid"]].append(r)
    gids = list(games)
    cats = sorted({key(r) for r in rows})
    rnd = random.Random(seed)
    samples = {c: [] for c in cats}
    for _ in range(iters):
        tot = defaultdict(float)
        s = 0.0
        for _g in range(len(gids)):
            for r in games[gids[rnd.randrange(len(gids))]]:
                tot[key(r)] += r[weight]
                s += r[weight]
        for c in cats:
            samples[c].append(tot[c] / s if s else 0)
    out = {}
    for c in cats:
        v = sorted(samples[c])
        out[c] = (v[int(0.025 * iters)], v[int(0.975 * iters) - 1])
    return out


def table(rows, key, title, total_w, n_all):
    print("\n### %s\n" % title)
    print("| category | mistakes | share of count [95%] | exp. score lost | share of loss [95% boot] |")
    print("|---|---|---|---|---|")
    ci = boot_share(rows, key)
    agg = defaultdict(lambda: [0, 0.0])
    for r in rows:
        agg[key(r)][0] += 1
        agg[key(r)][1] += r["loss"]
    for c, (k, w) in sorted(agg.items(), key=lambda x: -x[1][1]):
        lo, hi = wilson(k, n_all)
        print("| %s | %d | %.0f%% [%.0f, %.0f] | %.2f | %.0f%% [%.0f, %.0f] |" % (
            c, k, 100 * k / n_all, 100 * lo, 100 * hi, w, 100 * w / total_w, 100 * ci[c][0], 100 * ci[c][1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mistakes", nargs="+", required=True)
    ap.add_argument("--probe", nargs="+", default=[])
    ap.add_argument("--games", nargs="+", required=True)
    ap.add_argument("--epd")
    ap.add_argument("--rows")
    ap.add_argument("--thr", type=float, default=0.10)
    ap.add_argument("--first-only", action="store_true")
    a = ap.parse_args()
    ms = [json.loads(l) for path in a.mistakes for l in open(path)]
    pr = {}
    for path in a.probe:
        for l in open(path):
            r = json.loads(l)
            pr[r["key"]] = r
    summ = [json.loads(l) for path in a.games for l in open(path)]
    rows = [features(m, pr.get(m["key"]), a.thr) for m in ms if (m["first"] or not a.first_only)]
    for r in rows:
        r["depth_class"] = depth_class(r)

    # game-level accounting
    losses = [s for s in summ if s["score_us"] == 0.0]
    draws = [s for s in summ if s["score_us"] == 0.5]
    print("## Games\n")
    print("| set | games | with >=1 our mistake | no single mistake | mean e_start | our big-mistake loss | our small drops | peer mistakes (gain for us) |")
    print("|---|---|---|---|---|---|---|---|")
    for name, S in (("losses", losses), ("draws from better", draws)):
        if not S:
            continue
        w = sum(1 for s in S if s["ours"])
        big = sum(x[1] for s in S for x in s["ours"])
        small = sum(s["small_us"] for s in S)
        th = sum(x[1] for s in S for x in s["theirs"])
        print("| %s | %d | %d (%.0f%%) | %d | %.3f | %.1f | %.1f | %.1f |" % (
            name, len(S), w, 100 * w / len(S), len(S) - w, sum(s["e_start"] for s in S) / len(S), big, small, th))
    nl = [s for s in losses if not s["ours"]]
    if nl:
        print("\nLosses with no single >= %.2f mistake: %d; mean e_start %.3f (book-lost: e_start < 0.3: %d)" % (
            a.thr, len(nl), sum(s["e_start"] for s in nl) / len(nl), sum(1 for s in nl if s["e_start"] < 0.3)))
    peerm = sum(len(s["theirs"]) for s in summ)
    ourm = sum(len(s["ours"]) for s in summ)
    print("\nMistakes >= %.2f in these games: ours %d, peer %d (peer mistakes are only counted in our non-wins)." % (a.thr, ourm, peerm))

    total_w = sum(r["loss"] for r in rows)
    n = len(rows)
    print("\n## Mistakes analysed: %d (expected score lost %.1f)" % (n, total_w))
    table(rows, lambda r: r["depth_class"], "Who finds the fix, at what budget", total_w, n)
    table(rows, lambda r: r["tactical"], "Nature of the mistake (reference PVs)", total_w, n)
    table(rows, lambda r: r["phase"], "Phase", total_w, n)
    table(rows, lambda r: "%s / %s" % (r["tactic_bin"], r["depth_class"][:1]), "Tactical x budget class", total_w, n)
    table(rows, lambda r: "%s / %s" % (r["phase"], r["tactic_bin"]), "Phase x tactical", total_w, n)
    table(rows, lambda r: ("draw result" if r["score_us"] == 0.5 else "loss"), "Game result", total_w, n)

    # extra flags
    def frac(pred, S):
        k = sum(1 for r in S if pred(r))
        lo, hi = wilson(k, len(S))
        return "%d/%d (%.0f%% [%.0f, %.0f])" % (k, len(S), 100 * k / max(1, len(S)), 100 * lo, 100 * hi)

    probed = [r for r in rows if r.get("ours_200000_ok") is not None]
    gap = [r for r in probed if r["depth_class"][0] in "DEF"]
    print("\n### Flags\n")
    print("- our move was a capture: %s; a check: %s; we were in check: %s" % (
        frac(lambda r: r["our_capture"], rows), frac(lambda r: r["our_check"], rows), frac(lambda r: r["in_check"], rows)))
    print("- reference best move capture: %s; check: %s" % (
        frac(lambda r: r.get("best_capture"), rows), frac(lambda r: r.get("best_check"), rows)))
    print("- allowed a dead draw (ref 0.00 after, from >= 0.6): %s" % frac(lambda r: r["draw_allowed"], rows))
    print("- halfmove clock >= 50 at the mistake: %s" % frac(lambda r: r["halfmove"] >= 50, rows))
    print("- passed-pawn race (both sides passer on rel. rank >= 5): %s; their passer on 6th/7th: %s" % (
        frac(lambda r: r["race"], rows), frac(lambda r: r["their_far_passer"], rows)))
    print("- our king zone attacked on >= 4 squares: %s" % frac(lambda r: r["kz_us"] >= 4, rows))
    evg = [r["ev_gap"] for r in rows if r["ev_gap"] is not None]
    if evg:
        evg.sort()
        print("- our printed eval minus reference after the move (cp, us POV): median %d, p25 %d, p75 %d; >= +100: %s" % (
            evg[len(evg) // 2], evg[len(evg) // 4], evg[3 * len(evg) // 4],
            frac(lambda r: r["ev_gap"] is not None and r["ev_gap"] >= 100, rows)))
    if probed:
        print("- fresh 200k reproduces our game move: %s" % frac(lambda r: r["reproduces"], probed))
        print("- peer@200k avoids the mistake: %s; peer@1M: %s; peer@4M: %s" % (
            frac(lambda r: r["peer_200000_ok"], probed), frac(lambda r: r.get("peer_1000000_ok"), probed),
            frac(lambda r: r.get("peer_4000000_ok"), probed)))
        print("- ours@200k avoids: %s; ours@1M: %s; ours@4M: %s" % (
            frac(lambda r: r["ours_200000_ok"], probed), frac(lambda r: r.get("ours_1000000_ok"), probed),
            frac(lambda r: r.get("ours_4000000_ok"), probed)))
    if gap:
        print("\nPer-node gap cases (peer@200k OK, ours@200k not; n=%d):" % len(gap))
        print("- searched directly, our engine prefers the reference move at 200k: %s; at 1M: %s" % (
            frac(lambda r: (r.get("after_pref_best_200000") or -1) > 0, gap),
            frac(lambda r: (r.get("after_pref_best_1000000") or -1) > 0, gap)))
        fx = [(r["ours_fix"], r["peer_fix"]) for r in gap if r.get("ours_fix") and r.get("peer_fix")]
        if fx:
            rat = sorted(o[1] / max(1, c[1]) for o, c in fx)
            print("- nodes to settle on a good move, ours / peer (4M traces, n=%d): median %.1fx, p25 %.1fx, p75 %.1fx" % (
                len(fx), rat[len(rat) // 2], rat[len(rat) // 4], rat[3 * len(rat) // 4]))
            od = sorted(o[0] for o, c in fx)
            cd = sorted(c[0] for o, c in fx)
            print("- depth at which it settles: ours median %d, peer median %d" % (od[len(od) // 2], cd[len(cd) // 2]))
        print("- tactical share: %s" % frac(lambda r: r["tactic_bin"] == "tactical", gap))
    if a.rows:
        with open(a.rows, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    if a.epd:
        with open(a.epd, "w") as f:
            for r in sorted(rows, key=lambda r: -r["loss"]):
                if not r["best"]:
                    continue
                b = Board(r["fen"])
                epd = " ".join(r["fen"].split()[:4])
                f.write('%s bm %s; am %s; id "%s"; c0 "ref loss %.2f e %.2f->%.2f; %s; %s; class %s"; '
                        'c1 "full fen %s"; c4 "%s"; c5 "%s";\n' % (
                            epd, b.uci_to_san(r["best"]), b.uci_to_san(r["move"]), r["key"], r["loss"],
                            r["e_pre"], r["e_post"], r["phase"], r["tactical"], r["depth_class"],
                            r["fen"], r["move"], r["best"]))


if __name__ == "__main__":
    main()
