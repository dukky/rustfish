#!/usr/bin/env python3
"""Pure static-eval comparison: rustfish's NNUE vs a peer engine's static eval.

Research diagnostic (docs/research-2026-12-11-eval-vs-clover.md). Both evals
are black-box outputs with no search: rustfish's `evalfens <file>` diagnostic
command (raw net output, side-to-move cp) and the peer's own `eval` UCI
command (Clover 9.1 prints its static eval, side-to-move cp). Stockfish at
fixed nodes labels a subset as a neutral reference (measurement only).

Subcommands (stdlib only):
  sample   32-byte trainer records (in game order) -> positions TSV, games
           segmented by piece count / result changes.
  rustfish evalfens over the positions -> `eval check tactical` per line.
  peer     `position fen` + `eval` per position -> one cp per line.
  sf       Stockfish `go nodes N` with UCI_ShowWDL -> `cp E` per line
           (resumable; mate scores clipped to +-3000 cp).
  pgn      engine-game PGNs (e.g. CCRL) -> positions TSV via a stdlib SAN
           replayer; skips games with Stockfish/Clover/rustfish.
  sfeval   Stockfish's own static eval (raw NNUE line) per position.
  analyze  fit each engine's logistic scale on half the games, report the
           metrics on the other half with game-cluster bootstrap CIs.

Example:
  python3 scripts/diag/eval_vs_clover.py sample --records val-t80-mar.bin --out pos.tsv
  python3 scripts/diag/eval_vs_clover.py rustfish --engine target/release/rustfish --pos pos.tsv --out rf.txt
  python3 scripts/diag/eval_vs_clover.py peer --engine ./Clover.9.1 --pos pos.tsv --out cl.txt
  python3 scripts/diag/eval_vs_clover.py analyze --pos pos.tsv --a rf.txt --b cl.txt --sf-pos sub.tsv --sf sf.txt
"""
import argparse
import math
import os
import random
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from head_check import rec_to_fen  # noqa: E402

REC = 32
PHASE_W = {"n": 1, "b": 1, "r": 2, "q": 4}


def phase_of(fen):
    """Non-pawn material, 0..24 (N/B 1, R 2, Q 4)."""
    return sum(PHASE_W.get(c.lower(), 0) for c in fen.split()[0])


def cmd_sample(a):
    size = os.path.getsize(a.records) // REC
    rows, gid = [], 0
    with open(a.records, "rb") as f:
        for blk in range(a.blocks):
            start = (size - a.per_block) * blk // max(1, a.blocks - 1)
            f.seek(start * REC)
            data = f.read(a.per_block * REC)
            games, cur, prev = [], [], None
            for i in range(len(data) // REC):
                r = data[i * REC:(i + 1) * REC]
                pc = bin(struct.unpack_from("<Q", r, 0)[0]).count("1")
                res = r[26]
                if prev is not None and (pc > prev[0] or res != prev[1]):
                    games.append(cur)
                    cur = []
                cur.append(r)
                prev = (pc, res)
            games.append(cur)
            for g in games[1:-1]:  # drop the partial games at block edges
                gid += 1
                for r in g:
                    fen = rec_to_fen(r)
                    stm_black = r[27] == 1
                    res_w = r[26] / 2.0
                    cp_w = struct.unpack_from("<h", r, 24)[0]
                    res = 1.0 - res_w if stm_black else res_w
                    cp = -cp_w if stm_black else cp_w
                    rows.append(f"{gid}\t{fen}\t{res}\t{cp}\t{phase_of(fen)}")
    with open(a.out, "w") as o:
        o.write("\n".join(rows) + "\n")
    print(f"{len(rows)} positions, {gid} games")


# ------------------------------------------------------- PGN (SAN replayer)
# Minimal stdlib board for replaying engine-game PGNs (neutral source run).
# Squares 0..63 = a1..h8; pieces 'PNBRQK' white, lowercase black.
KN = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
KG = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
SL = {"B": KG[1::2], "R": KG[0::2], "Q": KG}


class Board:
    def __init__(self):
        r = "RNBQKBNR"
        self.b = list(r) + ["P"] * 8 + [None] * 32 + ["p"] * 8 + list(r.lower())
        self.w, self.cr, self.ep = True, "KQkq", None

    def own(self, pc, white):
        return pc is not None and pc.isupper() == white

    def attacked(self, sq, by_white):
        f, r = sq % 8, sq // 8
        for df, dr in KN:
            x, y = f + df, r + dr
            if 0 <= x < 8 and 0 <= y < 8 and self.b[y * 8 + x] == ("N" if by_white else "n"):
                return True
        for df, dr in KG:
            x, y = f + df, r + dr
            if 0 <= x < 8 and 0 <= y < 8 and self.b[y * 8 + x] == ("K" if by_white else "k"):
                return True
        pr = r - 1 if by_white else r + 1
        for df in (-1, 1):
            x = f + df
            if 0 <= x < 8 and 0 <= pr < 8 and self.b[pr * 8 + x] == ("P" if by_white else "p"):
                return True
        for dirs, kinds in ((SL["R"], "RQ"), (SL["B"], "BQ")):
            for df, dr in dirs:
                x, y = f + df, r + dr
                while 0 <= x < 8 and 0 <= y < 8:
                    pc = self.b[y * 8 + x]
                    if pc is not None:
                        if self.own(pc, by_white) and pc.upper() in kinds:
                            return True
                        break
                    x, y = x + df, y + dr
        return False

    def pseudo(self):
        w, out = self.w, []
        for s, pc in enumerate(self.b):
            if not self.own(pc, w):
                continue
            p, f, r = pc.upper(), s % 8, s // 8
            if p == "P":
                d = 1 if w else -1
                last = 7 if w else 0
                t = s + 8 * d
                if 0 <= t < 64 and self.b[t] is None:
                    out += [(s, t, q) for q in "QRBN"] if t // 8 == last else [(s, t, None)]
                    if r == (1 if w else 6) and self.b[t + 8 * d] is None:
                        out.append((s, t + 8 * d, None))
                for df in (-1, 1):
                    x = f + df
                    if 0 <= x < 8:
                        t = (r + d) * 8 + x
                        if (self.b[t] is not None and not self.own(self.b[t], w)) or t == self.ep:
                            out += [(s, t, q) for q in "QRBN"] if t // 8 == last else [(s, t, None)]
            elif p in "NK":
                for df, dr in (KN if p == "N" else KG):
                    x, y = f + df, r + dr
                    if 0 <= x < 8 and 0 <= y < 8 and not self.own(self.b[y * 8 + x], w):
                        out.append((s, y * 8 + x, None))
            else:
                for df, dr in SL[p]:
                    x, y = f + df, r + dr
                    while 0 <= x < 8 and 0 <= y < 8:
                        t = y * 8 + x
                        if self.own(self.b[t], w):
                            break
                        out.append((s, t, None))
                        if self.b[t] is not None:
                            break
                        x, y = x + df, y + dr
        # castling
        k = 4 if w else 60
        if self.b[k] == ("K" if w else "k") and not self.attacked(k, not w):
            for flag, rk, path, safe in (("K", k + 3, (k + 1, k + 2), (k + 1, k + 2)),
                                         ("Q", k - 4, (k - 1, k - 2, k - 3), (k - 1, k - 2))):
                fl = flag if w else flag.lower()
                if fl in self.cr and self.b[rk] == ("R" if w else "r") and all(self.b[q] is None for q in path) \
                        and not any(self.attacked(q, not w) for q in safe):
                    out.append((k, safe[1], None))
        return out

    def make(self, m):
        s, t, promo = m
        b, pc, w = self.b, self.b[m[0]], self.w
        undo = (list(b), self.w, self.cr, self.ep)
        if pc.upper() == "P" and t == self.ep:
            b[t - 8 if w else t + 8] = None
        b[t], b[s] = (promo if w else promo.lower()) if promo else pc, None
        if pc.upper() == "K" and abs(t - s) == 2:
            rf, rt = (s + 3, s + 1) if t > s else (s - 4, s - 1)
            b[rt], b[rf] = b[rf], None
        self.ep = (s + t) // 2 if pc.upper() == "P" and abs(t - s) == 16 else None
        for sq, fl in ((0, "Q"), (7, "K"), (56, "q"), (63, "k"), (4, "KQ"), (60, "kq")):
            if s == sq or t == sq:
                self.cr = "".join(c for c in self.cr if c not in fl)
        self.w = not w
        return undo

    def unmake(self, u):
        self.b, self.w, self.cr, self.ep = u

    def legal(self):
        out = []
        for m in self.pseudo():
            u = self.make(m)
            k = self.b.index("K" if not self.w else "k")
            if not self.attacked(k, self.w):
                out.append(m)
            self.unmake(u)
        return out

    def fen(self):
        rows = []
        for r in range(7, -1, -1):
            s, e = "", 0
            for f in range(8):
                pc = self.b[r * 8 + f]
                if pc is None:
                    e += 1
                else:
                    s += (str(e) if e else "") + pc
                    e = 0
            rows.append(s + (str(e) if e else ""))
        ep = "-"
        if self.ep is not None:  # only when an en-passant capture is pseudo-possible
            f, r = self.ep % 8, (4 if self.w else 3)
            if any(0 <= f + d < 8 and self.b[r * 8 + f + d] == ("P" if self.w else "p") for d in (-1, 1)):
                ep = "abcdefgh"[f] + str(self.ep // 8 + 1)
        return f"{'/'.join(rows)} {'w' if self.w else 'b'} {self.cr or '-'} {ep} 0 1"

    def san(self, tok):
        tok = tok.rstrip("+#!?")
        legal = self.legal()
        if tok in ("O-O", "O-O-O", "0-0", "0-0-0"):
            k = 4 if self.w else 60
            t = k + 2 if tok in ("O-O", "0-0") else k - 2
            c = [m for m in legal if m[0] == k and m[1] == t and self.b[k].upper() == "K"]
        else:
            promo = None
            if "=" in tok:
                tok, promo = tok.split("=")
            p = tok[0] if tok[0] in "NBRQK" else "P"
            body = tok[1:] if p != "P" else tok
            body = body.replace("x", "")
            dst = (int(body[-1]) - 1) * 8 + "abcdefgh".index(body[-2])
            dis = body[:-2]
            c = []
            for m in legal:
                pc = self.b[m[0]].upper()
                if pc != p or m[1] != dst or (m[2] or None) != (promo or None):
                    continue
                if any((ch in "abcdefgh" and m[0] % 8 != "abcdefgh".index(ch)) or
                       (ch in "12345678" and m[0] // 8 != int(ch) - 1) for ch in dis):
                    continue
                c.append(m)
        if len(c) != 1:
            raise ValueError(f"SAN {tok}: {len(c)} matches in {self.fen()}")
        return c[0]


EXCLUDE = ("stockfish", "clover", "rustfish", "rustduck")


def pgn_games(paths):
    import re
    seen = set()
    for path in paths:
        txt = open(path, encoding="latin-1").read().replace("\r", "")
        for g in re.split(r"\n\n(?=\[Event)", txt):
            tags = dict(re.findall(r'\[(\w+) "([^"]*)"\]', g))
            key = tuple(tags.get(k) for k in ("White", "Black", "Date", "Round"))
            if key in seen or "FEN" in tags:
                continue
            seen.add(key)
            body = re.sub(r"\{[^}]*\}|\([^)]*\)|\$\d+", " ", g.split("\n\n", 1)[1] if "\n\n" in g else "")
            toks = [t for t in body.split() if not re.match(r"^\d+\.+$|^(1-0|0-1|1/2-1/2|\*)$", t)]
            toks = [re.sub(r"^\d+\.+", "", t) for t in toks]
            yield tags, [t for t in toks if t]


def cmd_pgn(a):
    """Engine-game PGNs -> positions TSV (gid, fen, stm result, 0, phase).
    Skips games with an excluded engine or a non-decisive-tag result, the
    first --skip-plies plies (opening book), and samples up to --per-game
    positions evenly over the rest of the game."""
    rng = random.Random(a.seed)
    rows, gid, bad, excl = [], 0, 0, 0
    for tags, toks in pgn_games(a.pgn):
        names = (tags.get("White", "") + " " + tags.get("Black", "")).lower()
        if any(e in names for e in EXCLUDE):
            excl += 1
            continue
        if tags.get("Date", "")[:4] < a.min_year:
            continue
        res = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(tags.get("Result"))
        if res is None:
            continue
        b, fens = Board(), []
        try:
            for t in toks:
                fens.append((b.fen(), b.w))
                b.make(b.san(t))
        except (ValueError, IndexError) as e:
            bad += 1
            print("skip game:", e, file=sys.stderr)
            continue
        cand = fens[a.skip_plies:]
        if not cand:
            continue
        if len(cand) > a.per_game:
            off = rng.random()
            cand = [cand[int((i + off) * len(cand) / a.per_game)] for i in range(a.per_game)]
        gid += 1
        for fen, white in cand:
            rows.append(f"{gid}\t{fen}\t{res if white else 1.0 - res}\t0\t{phase_of(fen)}")
        if a.max_games and gid >= a.max_games:
            break
    with open(a.out, "w") as o:
        o.write("\n".join(rows) + "\n")
    print(f"{len(rows)} positions, {gid} games ({excl} excluded by engine, {bad} unparsable)")


def read_pos(path):
    out = []
    for line in open(path):
        g, fen, res, cp, ph = line.rstrip("\n").split("\t")
        out.append((int(g), fen, float(res), int(cp), int(ph)))
    return out


def cmd_rustfish(a):
    pos = read_pos(a.pos)
    with tempfile.NamedTemporaryFile("w", suffix=".fen", delete=False) as t:
        t.write("\n".join(p[1] for p in pos) + "\n")
    out = subprocess.run([a.engine], input=f"evalfens {t.name}\nquit\n", capture_output=True, text=True).stdout
    os.unlink(t.name)
    lines = [l for l in out.splitlines() if l and (l[0].isdigit() or l[0] == "-")]
    assert len(lines) == len(pos), (len(lines), len(pos))
    open(a.out, "w").write("\n".join(lines) + "\n")


def cmd_peer(a):
    pos = read_pos(a.pos)
    cmds = "".join(f"position fen {p[1]}\neval\n" for p in pos) + "quit\n"
    out = subprocess.run([a.engine], input=cmds, capture_output=True, text=True).stdout
    vals = [l.strip() for l in out.splitlines() if l.strip().lstrip("-").isdigit()]
    assert len(vals) == len(pos), (len(vals), len(pos))
    open(a.out, "w").write("\n".join(vals) + "\n")


def cmd_sfeval(a):
    """Stockfish's own static eval (`eval`): the raw NNUE line, side to move,
    internal units. Result-based metrics only (SF can't be judged vs itself)."""
    pos = read_pos(a.pos)
    cmds = "".join(f"position fen {p[1]}\neval\n" for p in pos) + "quit\n"
    out = subprocess.run([a.engine], input=cmds, capture_output=True, text=True).stdout
    vals, cur = [], "0"  # in-check positions print no NNUE line ("none (in check)"): 0, not quiet anyway
    for l in out.splitlines():
        if l.startswith("NNUE evaluation") and "internal units" in l:
            cur = l.split()[2]
        elif l.startswith("Final evaluation"):
            vals.append(cur)
            cur = "0"
    assert len(vals) == len(pos), (len(vals), len(pos))
    open(a.out, "w").write("\n".join(str(int(v)) for v in vals) + "\n")


def cmd_sf(a):
    pos = read_pos(a.pos)
    done = sum(1 for _ in open(a.out)) if os.path.exists(a.out) else 0
    p = subprocess.Popen([a.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def send(s):
        p.stdin.write(s + "\n")
        p.stdin.flush()

    def wait(tok):
        last = None
        while True:
            l = p.stdout.readline()
            if not l:
                raise SystemExit("stockfish died")
            if l.startswith("info") and " score " in l and " wdl " in l:
                last = l.split()
            if l.startswith(tok):
                return last

    send("uci"); wait("uciok")
    send(f"setoption name Threads value 1"); send(f"setoption name Hash value {a.hash}")
    send("setoption name UCI_ShowWDL value true"); send("isready"); wait("readyok")
    with open(a.out, "a") as o:
        for i in range(done, len(pos)):
            send("ucinewgame"); send(f"position fen {pos[i][1]}"); send(f"go nodes {a.nodes}")
            t = wait("bestmove")
            k = t.index("score")
            kind, v = t[k + 1], int(t[k + 2])
            cp = max(-3000, min(3000, v)) if kind == "cp" else (3000 if v > 0 else -3000)
            w = t.index("wdl")
            wi, di, li = (int(x) for x in t[w + 1:w + 4])
            o.write(f"{cp} {(wi + di / 2) / 1000:.4f}\n")
            o.flush()
    send("quit")


# ------------------------------------------------------------------ analysis

def sig(x):
    return 1 / (1 + math.exp(-max(-50.0, min(50.0, x))))


def fit_k(evals, targets, loss):
    """1-parameter scale: E = sigmoid(eval / k), golden-section on log k."""
    def f(lk):
        k = math.exp(lk)
        return sum(loss(sig(e / k), t) for e, t in zip(evals, targets))
    lo, hi = math.log(30), math.log(3000)
    g = (math.sqrt(5) - 1) / 2
    for _ in range(60):
        m1, m2 = hi - g * (hi - lo), lo + g * (hi - lo)
        if f(m1) < f(m2):
            hi = m2
        else:
            lo = m1
    return math.exp((lo + hi) / 2)


def ll(p, t):
    p = min(1 - 1e-6, max(1e-6, p))
    return -(t * math.log(p) + (1 - t) * math.log(1 - p))


def sq(p, t):
    return (p - t) ** 2


def ranks(xs):
    order = sorted(range(len(xs)), key=xs.__getitem__)
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else float("nan")


def boot(groups, stat, reps, seed=1):
    """groups: list of per-game row lists. stat(rows) -> (a, b). Returns
    point (a, b, a-b) and 95% CIs from a game-cluster bootstrap."""
    rows = [r for g in groups for r in g]
    pa, pb = stat(rows)
    rng = random.Random(seed)
    da, db, dd = [], [], []
    for _ in range(reps):
        s = [r for _ in groups for r in groups[rng.randrange(len(groups))]]
        x, y = stat(s)
        da.append(x); db.append(y); dd.append(x - y)
    ci = lambda v: (sorted(v)[int(0.025 * len(v))], sorted(v)[int(0.975 * len(v)) - 1])
    return (pa, ci(da)), (pb, ci(db)), (pa - pb, ci(dd)), len(rows)


def fmt(res, prec=4):
    (a, ca), (b, cb), (d, cd), n = res
    f = f"{{:.{prec}f}}"
    return (f"{n:6d} | {f.format(a)} [{f.format(ca[0])}, {f.format(ca[1])}] | "
            f"{f.format(b)} [{f.format(cb[0])}, {f.format(cb[1])}] | "
            f"{f.format(d)} [{f.format(cd[0])}, {f.format(cd[1])}]")


def by_game(rows, gi=0):
    d = {}
    for r in rows:
        d.setdefault(r[gi], []).append(r)
    return list(d.values())


def cmd_analyze(a):
    pos = read_pos(a.pos)
    ea = [l.split() for l in open(a.a)]
    eb = [int(l) for l in open(a.b)]
    assert len(ea) == len(pos) == len(eb)
    # row: gid, fen, result, t80cp, phase, evA, evB, stm_white
    rows = []
    for p, x, y in zip(pos, ea, eb):
        if int(x[1]) or int(x[2]):  # in check or SEE >= 0 capture/promotion: not quiet
            continue
        rows.append((p[0], p[1], p[2], p[3], p[4], int(x[0]), y, p[1].split()[1] == "w"))
    half = lambda r: (r[0] * 2654435761) % 1000 < 500
    fitset = [r for r in rows if half(r)]
    test = [r for r in rows if not half(r)]
    if a.max_test and len(test) > a.max_test:
        keep = set(sorted({r[0] for r in test}, key=lambda g: (g * 40503) % 65537)[:a.max_test // 40])
        test = [r for r in test if r[0] in keep]
    ka = fit_k([r[5] for r in fitset], [r[2] for r in fitset], ll)
    kb = fit_k([r[6] for r in fitset], [r[2] for r in fitset], ll)
    print(f"quiet positions: {len(rows)} of {len(pos)}; fit half {len(fitset)}, test half {len(test)}")
    print(f"logistic scale vs game result (fit half): {a.name_a} k={ka:.1f}, {a.name_b} k={kb:.1f}")

    def stat_ll(rs):
        n = len(rs)
        return (sum(ll(sig(r[5] / ka), r[2]) for r in rs) / n, sum(ll(sig(r[6] / kb), r[2]) for r in rs) / n)

    def stat_br(rs):
        n = len(rs)
        return (sum(sq(sig(r[5] / ka), r[2]) for r in rs) / n, sum(sq(sig(r[6] / kb), r[2]) for r in rs) / n)

    hdr = f"{'subset':28s} |      n | {a.name_a} [95% CI] | {a.name_b} [95% CI] | diff A-B [95% CI]"
    print("\n## (a) vs game results, test half (lower is better)\n" + hdr)
    phases = [("opening (phase>=18)", lambda r: r[4] >= 18), ("middlegame (8-17)", lambda r: 8 <= r[4] < 18),
              ("endgame (<8)", lambda r: r[4] < 8)]
    bands = [("|T80 cp|<150", lambda r: abs(r[3]) < 150), ("|T80 cp| 150-400", lambda r: 150 <= abs(r[3]) < 400),
             ("|T80 cp|>=400", lambda r: abs(r[3]) >= 400)]
    if a.sf and not any(r[3] for r in rows):
        # No stored score (PGN source): band by the Stockfish label, labelled rows only.
        sfc = {(p[0], p[1]): int(v.split()[0]) for p, v in zip(read_pos(a.sf_pos), open(a.sf))}
        bc = lambda r: abs(sfc.get((r[0], r[1]), 10 ** 6))
        bands = [("|SF cp|<150", lambda r: bc(r) < 150), ("|SF cp| 150-400", lambda r: 150 <= bc(r) < 400),
                 ("|SF cp|>=400", lambda r: 400 <= bc(r) < 10 ** 6)]
    elif not any(r[3] for r in rows):
        bands = []
    for mname, st in (("log-loss", stat_ll), ("Brier", stat_br)):
        for sname, flt in [("all", lambda r: True)] + phases + bands:
            sub = [r for r in test if flt(r)]
            if len(sub) < 200:
                continue
            print(f"{mname + ' ' + sname:28s} | " + fmt(boot(by_game(sub), st, a.reps)))

    if not a.sf or a.result_only:
        return
    # Reference subset: (gid, fen) -> (cp, E) from Stockfish.
    sfpos = read_pos(a.sf_pos)
    sfv = [l.split() for l in open(a.sf)]
    ref = {(p[0], p[1]): (int(v[0]), float(v[1])) for p, v in zip(sfpos, sfv)}
    rrows = [r + ref[(r[0], r[1])] for r in rows if (r[0], r[1]) in ref]  # r[8]=sf cp, r[9]=sf E
    rfit = [r for r in rrows if half(r)]
    rtest = [r for r in rrows if not half(r)]
    kra = fit_k([r[5] for r in rfit], [r[9] for r in rfit], sq)
    krb = fit_k([r[6] for r in rfit], [r[9] for r in rfit], sq)
    print(f"\nreference subset: {len(rrows)} quiet positions with Stockfish labels; fit {len(rfit)}, test {len(rtest)}")
    print(f"logistic scale vs SF expected score (fit half): {a.name_a} k={kra:.1f}, {a.name_b} k={krb:.1f}")

    def stat_sp(rs):
        y = [r[8] for r in rs]
        return spearman([r[5] for r in rs], y), spearman([r[6] for r in rs], y)

    def stat_mse(rs):
        n = len(rs)
        return (sum(sq(sig(r[5] / kra), r[9]) for r in rs) / n, sum(sq(sig(r[6] / krb), r[9]) for r in rs) / n)

    def pairs_of(rs, min_gap):
        out = []
        for g in by_game(rs):
            w = [((r[8] if r[7] else -r[8]), (r[5] if r[7] else -r[5]), (r[6] if r[7] else -r[6])) for r in g]
            for i in range(len(w)):
                for j in range(i + 1, len(w)):
                    if abs(w[i][0] - w[j][0]) >= min_gap:
                        out.append((g[0][0], w[i], w[j]))
        return out

    def stat_pair(ps):
        def acc(k):
            s = 0.0
            for _, x, y in ps:
                rd, ed = x[0] - y[0], x[k] - y[k]
                s += 1.0 if ed * rd > 0 else (0.5 if ed == 0 else 0.0)
            return s / len(ps)
        return acc(1), acc(2)

    print("\n## (b) vs Stockfish reference, test half\n" + hdr)
    rsub = [("all", lambda r: True)] + phases + [
        ("|SF cp|<150 (near-equal)", lambda r: abs(r[8]) < 150), ("|SF cp| 150-400", lambda r: 150 <= abs(r[8]) < 400),
        ("|SF cp|>=400", lambda r: abs(r[8]) >= 400)]
    for mname, st in (("Spearman", stat_sp), ("calib. MSE", stat_mse)):
        for sname, flt in rsub:
            sub = [r for r in rtest if flt(r)]
            if len(sub) < 100:
                continue
            print(f"{mname + ' ' + sname:28s} | " + fmt(boot(by_game(sub), st, a.reps)))
    print(f"\n## (c) same-game pairwise ranking accuracy vs SF (white POV, |SF gap| >= {a.min_gap} cp; higher is better)\n" + hdr)
    for sname, flt in [("all", lambda r: True), ("both |SF cp|<150", lambda r: abs(r[8]) < 150)]:
        ps = pairs_of([r for r in rtest if flt(r)], a.min_gap)
        if len(ps) < 100:
            continue
        print(f"{'pairs ' + sname:28s} | " + fmt(boot(by_game(ps), stat_pair, a.reps)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("sample"); s.add_argument("--records", required=True); s.add_argument("--out", required=True)
    s.add_argument("--blocks", type=int, default=6); s.add_argument("--per-block", type=int, default=20000)
    for n in ("rustfish", "peer", "sfeval"):
        s = sp.add_parser(n)
        s.add_argument("--engine", required=True); s.add_argument("--pos", required=True); s.add_argument("--out", required=True)
    s = sp.add_parser("sf")
    s.add_argument("--engine", required=True); s.add_argument("--pos", required=True); s.add_argument("--out", required=True)
    s.add_argument("--nodes", type=int, default=1000000); s.add_argument("--hash", type=int, default=64)
    s = sp.add_parser("analyze")
    s.add_argument("--pos", required=True); s.add_argument("--a", required=True, help="rustfish evalfens output")
    s.add_argument("--b", required=True, help="peer eval output"); s.add_argument("--sf-pos"); s.add_argument("--sf")
    s.add_argument("--name-a", default="rustfish"); s.add_argument("--name-b", default="clover")
    s.add_argument("--reps", type=int, default=200); s.add_argument("--min-gap", type=int, default=25)
    s.add_argument("--max-test", type=int, default=0)
    s.add_argument("--result-only", action="store_true", help="only (a); use when B is Stockfish's own static eval")
    s = sp.add_parser("pgn"); s.add_argument("--pgn", nargs="+", required=True); s.add_argument("--out", required=True)
    s.add_argument("--per-game", type=int, default=8); s.add_argument("--skip-plies", type=int, default=16)
    s.add_argument("--min-year", default="2025"); s.add_argument("--max-games", type=int, default=0)
    s.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    {"sfeval": cmd_sfeval, "pgn": cmd_pgn, "sample": cmd_sample, "rustfish": cmd_rustfish, "peer": cmd_peer, "sf": cmd_sf, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
