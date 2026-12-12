#!/usr/bin/env python3
"""Parse peer-match PGNs (fastchess) into per-game JSONL with FENs and evals.

Usage: extract.py --us rustfish --run 48784918531 out.jsonl games-*.pgn

Keeps losses and draws (draws are filtered later by the reference scan:
"draws from better"). Every ply records the FEN before the move, the move in
SAN and UCI, the mover, and the mover's printed score (cp, mover POV; mate
scores as +-(100000 - n)) and depth.
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from board import Board  # noqa: E402

TAG = re.compile(r'^\[(\w+) "(.*)"\]')
MOVE = re.compile(r"([NBRQK]?[a-h]?[1-8]?x?[a-h][1-8](?:=[NBRQ])?[+#]?|O-O-O[+#]?|O-O[+#]?)\s*(\{[^}]*\})?")
EVAL = re.compile(r"\{([+-]?)(M?)([0-9.]+)/(\d+)")


def parse_games(text):
    games = []
    cur = None
    body = []
    for line in text.splitlines():
        m = TAG.match(line)
        if m:
            if cur is not None and body:
                cur["_body"] = " ".join(body)
                games.append(cur)
                cur, body = None, []
            if cur is None:
                cur = {}
            cur[m.group(1)] = m.group(2)
        elif line.strip() and cur is not None:
            body.append(line.strip())
    if cur is not None and body:
        cur["_body"] = " ".join(body)
        games.append(cur)
    return games


def parse_eval(c):
    if not c:
        return None, None
    m = EVAL.match(c)
    if not m:
        return None, None
    sign = -1 if m.group(1) == "-" else 1
    if m.group(2) == "M":
        v = sign * (100000 - int(float(m.group(3))))
    else:
        v = int(round(sign * float(m.group(3)) * 100))
    return v, int(m.group(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--us", default="rustfish")
    ap.add_argument("--run", required=True)
    ap.add_argument("--all", action="store_true", help="keep wins too")
    ap.add_argument("out")
    ap.add_argument("pgns", nargs="+")
    a = ap.parse_args()
    n = kept = 0
    with open(a.out, "w") as out:
        for path in a.pgns:
            shard = os.path.basename(path)
            for gi, g in enumerate(parse_games(open(path).read())):
                n += 1
                us_white = g.get("White") == a.us
                if not us_white and g.get("Black") != a.us:
                    continue
                res = g.get("Result")
                score = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(res)
                if score is None:
                    continue
                score_us = score if us_white else 1 - score
                if score_us == 1.0 and not a.all:
                    continue
                body = re.sub(r"(?<![\d.+\-/])\d+\.(?:\.\.)?(?=\s|[A-Za-z])", " ", g["_body"])
                body = re.sub(r"(1-0|0-1|1/2-1/2|\*)\s*$", "", body)
                b = Board(g.get("FEN"))
                fen0 = b.fen()
                plies = []
                for mm in MOVE.finditer(body):
                    san, com = mm.group(1), mm.group(2)
                    fen = b.fen()
                    u = b.san_to_uci(san)
                    ev, dep = parse_eval(com)
                    mover_us = b.white == us_white
                    plies.append({"fen": fen, "san": san, "uci": u, "us": mover_us, "ev": ev, "d": dep})
                    b.push_uci(u)
                rec = {
                    "id": "%s:%s:%d" % (a.run, shard, gi),
                    "run": a.run,
                    "us_white": us_white,
                    "score_us": score_us,
                    "term": g.get("Termination"),
                    "fen0": fen0,
                    "final": b.fen(),
                    "plies": plies,
                }
                out.write(json.dumps(rec) + "\n")
                kept += 1
    print("games %d kept %d" % (n, kept), file=sys.stderr)


if __name__ == "__main__":
    main()
