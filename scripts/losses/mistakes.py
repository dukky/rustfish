#!/usr/bin/env python3
"""Find mistakes from reference scans.

Stage "candidates": from the coarse scan, list positions (i, i+1) around
every move (either side) whose expected-score swing is >= --cand; write a
positions JSON for scan.py --positions (refine at higher nodes).

Stage "final": overlay the refine evals on the coarse scan; a mistake is a
move whose mover loses >= --thr expected score (reference WDL, both
positions at refine nodes). Writes mistakes JSONL (our mistakes, for
probe.py) and a per-game summary JSONL.

Usage:
  mistakes.py candidates games.jsonl scan.jsonl pos.json
  mistakes.py final games.jsonl scan.jsonl refine.jsonl mistakes.jsonl games-summary.jsonl
"""
import json
import sys


def load_scan(path):
    out = {}
    for l in open(path):
        r = json.loads(l)
        out.setdefault(r["id"], {})
        for e in r["evals"]:
            out[r["id"]][e[0]] = e
    return out


def keep_game(g, ev, better):
    """Losses always; draws only if we were 'better' (e_us >= better) at some point."""
    if g["score_us"] == 0.0:
        return True
    return g["score_us"] == 0.5 and any(e[-1] >= better for e in ev.values())


def fix_rule50(g, ev):
    """Positions with halfmove clock >= 100 are draws (claim); the reference
    searches on from them, so pin their expected score to 0.5."""
    n = len(g["plies"])
    for i, e in ev.items():
        fen = g["plies"][i]["fen"] if i < n else g["final"]
        if int(fen.split()[4]) >= 100:
            e = list(e)
            e[-1] = 0.5
            ev[i] = e
    return ev


def swings(g, ev):
    """Yield (i, mover_is_us, loss_for_mover) for consecutive evaluated positions."""
    for i, p in enumerate(g["plies"]):
        if i in ev and i + 1 in ev:
            a, b = ev[i][-1], ev[i + 1][-1]
            loss = (a - b) if p["us"] else (b - a)
            yield i, p["us"], loss


def candidates(games, scan, out, cand=0.07, better=0.7):
    pos = {}
    for g in games:
        ev = scan.get(g["id"])
        if not ev or not keep_game(g, ev, better):
            continue
        ev = fix_rule50(g, dict(ev))
        s = set()
        for i, us, loss in swings(g, ev):
            if loss >= cand:
                s.update((i, i + 1))
        if s:
            pos[g["id"]] = sorted(s)
    json.dump(pos, open(out, "w"))
    print("games %d positions %d" % (len(pos), sum(len(v) for v in pos.values())), file=sys.stderr)


def final(games, scan, refine, mout, gout, thr=0.10, better=0.7):
    nm = 0
    with open(mout, "w") as mf, open(gout, "w") as gf:
        for g in games:
            ev = scan.get(g["id"])
            if not ev or not keep_game(g, ev, better):
                continue
            ref = refine.get(g["id"], {})
            ev2 = dict(ev)
            ev2.update(ref)
            ev2 = fix_rule50(g, ev2)
            ours, theirs = [], []
            small_us = 0.0
            for i, us, loss in swings(g, ev2):
                fine = i in ref and i + 1 in ref
                if us and 0 < loss < thr:
                    small_us += loss
                if loss >= thr and fine:
                    (ours if us else theirs).append((i, round(loss, 4)))
            idxs = sorted(ev2)
            summ = {
                "id": g["id"], "score_us": g["score_us"], "us_white": g["us_white"],
                "e_start": ev2[idxs[0]][-1], "e_max": max(e[-1] for e in ev2.values()),
                "plies": len(g["plies"]), "scanned_to": idxs[-1],
                "ours": ours, "theirs": theirs, "small_us": round(small_us, 3),
                "term": g["term"],
            }
            gf.write(json.dumps(summ) + "\n")
            for k, (i, loss) in enumerate(ours):
                p = g["plies"][i]
                pre, post = ev2[i], ev2[i + 1]
                best = pre[8][0] if pre[8] else None
                row = {
                    "key": "%s:%d" % (g["id"], i), "gid": g["id"], "i": i, "first": k == 0,
                    "score_us": g["score_us"], "fen": p["fen"], "fen0": g["fen0"],
                    "moves": [q["uci"] for q in g["plies"][:i]],
                    "move": p["uci"], "san": p["san"], "our_ev": p["ev"], "our_depth": p["d"],
                    "best": best, "e_pre": pre[-1], "e_post": post[-1], "loss": loss,
                    "ref_pre": {"cp": pre[2], "mate": pre[3], "pv": pre[8]},
                    "ref_post": {"cp": post[2], "mate": post[3], "pv": post[8]},
                    "next_fen": g["plies"][i + 1]["fen"] if i + 1 < len(g["plies"]) else g["final"],
                    "opp_reply": g["plies"][i + 1]["uci"] if i + 1 < len(g["plies"]) else None,
                    "opp_ev": g["plies"][i + 1]["ev"] if i + 1 < len(g["plies"]) else None,
                    "ref_after": {p["uci"]: post[-1]},
                    "halfmove": int(p["fen"].split()[4]),
                }
                if best and best != p["uci"]:
                    row["ref_after"][best] = pre[-1]
                mf.write(json.dumps(row) + "\n")
                nm += 1
    print("our mistakes %d" % nm, file=sys.stderr)


def main():
    stage = sys.argv[1]
    games = [json.loads(l) for l in open(sys.argv[2])]
    scan = load_scan(sys.argv[3])
    if stage == "candidates":
        candidates(games, scan, sys.argv[4])
    else:
        final(games, scan, load_scan(sys.argv[4]), sys.argv[5], sys.argv[6])


if __name__ == "__main__":
    main()
