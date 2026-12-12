"""Minimal stdlib chess board for game analysis scripts.

Enough to replay PGN SAN, apply UCI moves, emit FENs and classify moves
(capture / check / promotion). Not fast; not used by the engine.
"""

FILES = "abcdefgh"
KNIGHT = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]
KING = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
ROOK_D = [(1, 0), (-1, 0), (0, 1), (0, -1)]
BISHOP_D = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}


def sq(name):
    return FILES.index(name[0]) + 8 * (int(name[1]) - 1)


def sqname(s):
    return FILES[s % 8] + str(s // 8 + 1)


class Board:
    def __init__(self, fen=None):
        self.set_fen(fen or "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")

    def set_fen(self, fen):
        parts = fen.split()
        self.b = [None] * 64
        rows = parts[0].split("/")
        for r, row in enumerate(rows):
            f = 0
            rank = 7 - r
            for ch in row:
                if ch.isdigit():
                    f += int(ch)
                else:
                    self.b[rank * 8 + f] = ch
                    f += 1
        self.white = parts[1] == "w"
        self.castle = parts[2] if len(parts) > 2 else "-"
        self.ep = None if len(parts) < 4 or parts[3] == "-" else sq(parts[3])
        self.half = int(parts[4]) if len(parts) > 4 else 0
        self.full = int(parts[5]) if len(parts) > 5 else 1

    def copy(self):
        n = Board.__new__(Board)
        n.b = self.b[:]
        n.white, n.castle, n.ep, n.half, n.full = self.white, self.castle, self.ep, self.half, self.full
        return n

    def fen(self):
        rows = []
        for rank in range(7, -1, -1):
            row, e = "", 0
            for f in range(8):
                p = self.b[rank * 8 + f]
                if p is None:
                    e += 1
                else:
                    if e:
                        row += str(e)
                        e = 0
                    row += p
            if e:
                row += str(e)
            rows.append(row)
        ep = sqname(self.ep) if self.ep is not None else "-"
        return "%s %s %s %s %d %d" % ("/".join(rows), "w" if self.white else "b", self.castle or "-", ep, self.half, self.full)

    @staticmethod
    def own(p, white):
        return p is not None and (p.isupper() == white)

    def attacked(self, s, by_white):
        f0, r0 = s % 8, s // 8
        b = self.b
        for df, dr in KNIGHT:
            f, r = f0 + df, r0 + dr
            if 0 <= f < 8 and 0 <= r < 8:
                p = b[r * 8 + f]
                if p == ("N" if by_white else "n"):
                    return True
        for df, dr in KING:
            f, r = f0 + df, r0 + dr
            if 0 <= f < 8 and 0 <= r < 8:
                p = b[r * 8 + f]
                if p == ("K" if by_white else "k"):
                    return True
        pr = r0 - 1 if by_white else r0 + 1
        if 0 <= pr < 8:
            for df in (-1, 1):
                f = f0 + df
                if 0 <= f < 8 and b[pr * 8 + f] == ("P" if by_white else "p"):
                    return True
        for dirs, kinds in ((ROOK_D, "rq"), (BISHOP_D, "bq")):
            for df, dr in dirs:
                f, r = f0 + df, r0 + dr
                while 0 <= f < 8 and 0 <= r < 8:
                    p = b[r * 8 + f]
                    if p is not None:
                        if p.isupper() == by_white and p.lower() in kinds:
                            return True
                        break
                    f += df
                    r += dr
        return False

    def king_sq(self, white):
        k = "K" if white else "k"
        for i, p in enumerate(self.b):
            if p == k:
                return i
        return None

    def in_check(self, white=None):
        if white is None:
            white = self.white
        k = self.king_sq(white)
        return k is not None and self.attacked(k, not white)

    def pseudo(self):
        """Yield (from, to, promo) pseudo-legal moves."""
        w = self.white
        b = self.b
        for s, p in enumerate(b):
            if not self.own(p, w):
                continue
            t = p.lower()
            f0, r0 = s % 8, s // 8
            if t == "p":
                d = 1 if w else -1
                last = 7 if w else 0
                start = 1 if w else 6
                r = r0 + d
                if 0 <= r < 8 and b[r * 8 + f0] is None:
                    to = r * 8 + f0
                    if r == last:
                        for pr in "qrbn":
                            yield s, to, pr
                    else:
                        yield s, to, None
                        if r0 == start and b[(r + d) * 8 + f0] is None:
                            yield s, (r + d) * 8 + f0, None
                for df in (-1, 1):
                    f = f0 + df
                    if 0 <= f < 8 and 0 <= r < 8:
                        to = r * 8 + f
                        q = b[to]
                        if (q is not None and not self.own(q, w)) or to == self.ep:
                            if r == last:
                                for pr in "qrbn":
                                    yield s, to, pr
                            else:
                                yield s, to, None
            elif t in "nk":
                for df, dr in (KNIGHT if t == "n" else KING):
                    f, r = f0 + df, r0 + dr
                    if 0 <= f < 8 and 0 <= r < 8:
                        q = b[r * 8 + f]
                        if not self.own(q, w):
                            yield s, r * 8 + f, None
                if t == "k":
                    rank = 0 if w else 7
                    if s == rank * 8 + 4 and not self.attacked(s, not w):
                        ks, qs = ("K", "Q") if w else ("k", "q")
                        if ks in self.castle and b[rank * 8 + 5] is None and b[rank * 8 + 6] is None \
                                and b[rank * 8 + 7] == ("R" if w else "r") \
                                and not self.attacked(rank * 8 + 5, not w):
                            yield s, rank * 8 + 6, None
                        if qs in self.castle and b[rank * 8 + 3] is None and b[rank * 8 + 2] is None \
                                and b[rank * 8 + 1] is None and b[rank * 8] == ("R" if w else "r") \
                                and not self.attacked(rank * 8 + 3, not w):
                            yield s, rank * 8 + 2, None
            else:
                dirs = ROOK_D if t == "r" else BISHOP_D if t == "b" else ROOK_D + BISHOP_D
                for df, dr in dirs:
                    f, r = f0 + df, r0 + dr
                    while 0 <= f < 8 and 0 <= r < 8:
                        q = b[r * 8 + f]
                        if q is None:
                            yield s, r * 8 + f, None
                        else:
                            if not self.own(q, w):
                                yield s, r * 8 + f, None
                            break
                        f += df
                        r += dr

    def legal(self):
        out = []
        for m in self.pseudo():
            n = self.copy()
            n._make(m)
            if not n.in_check(not n.white):
                out.append(m)
        return out

    def _make(self, m):
        s, to, pr = m
        b = self.b
        p = b[s]
        t = p.lower()
        cap = b[to] is not None
        if t == "p" and to == self.ep and b[to] is None:
            b[to + (-8 if self.white else 8)] = None
            cap = True
        if t == "k" and abs(to - s) == 2:
            rank = s // 8
            if to % 8 == 6:
                b[rank * 8 + 5], b[rank * 8 + 7] = b[rank * 8 + 7], None
            else:
                b[rank * 8 + 3], b[rank * 8] = b[rank * 8], None
        b[to] = p if pr is None else (pr.upper() if self.white else pr)
        b[s] = None
        self.ep = None
        if t == "p" and abs(to - s) == 16:
            self.ep = (s + to) // 2
        c = self.castle
        for sqi, rights in ((4, "KQ"), (60, "kq"), (0, "Q"), (7, "K"), (56, "q"), (63, "k")):
            if s == sqi or to == sqi:
                for ch in rights:
                    c = c.replace(ch, "")
        self.castle = c or "-"
        self.half = 0 if (t == "p" or cap) else self.half + 1
        if not self.white:
            self.full += 1
        self.white = not self.white
        return cap

    def parse_uci(self, u):
        return sq(u[0:2]), sq(u[2:4]), (u[4] if len(u) > 4 else None)

    def classify(self, u):
        """(is_capture, gives_check, captured_piece_value, mover_piece) for a UCI move."""
        s, to, pr = self.parse_uci(u)
        p = self.b[s]
        capv = 0
        if self.b[to] is not None:
            capv = VALUE[self.b[to].lower()]
        elif p is not None and p.lower() == "p" and to == self.ep:
            capv = 1
        n = self.copy()
        n._make((s, to, pr))
        return capv > 0, n.in_check(), capv, (p.lower() if p else "?")

    def push_uci(self, u):
        s, to, pr = self.parse_uci(u)
        return self._make((s, to, pr))

    def to_uci(self, m):
        return sqname(m[0]) + sqname(m[1]) + (m[2] or "")

    def san_to_uci(self, san):
        san = san.rstrip("+#!?")
        if san in ("O-O", "0-0", "O-O-O", "0-0-0"):
            rank = 0 if self.white else 7
            to = rank * 8 + (6 if san in ("O-O", "0-0") else 2)
            return sqname(rank * 8 + 4) + sqname(to)
        promo = None
        if "=" in san:
            san, promo = san.split("=")
            promo = promo.lower()
        piece = "p"
        if san[0] in "NBRQK":
            piece = san[0].lower()
            san = san[1:]
        san = san.replace("x", "")
        dest = sq(san[-2:])
        hint = san[:-2]
        cands = []
        for m in self.legal():
            if m[1] != dest or (m[2] or None) != promo:
                continue
            p = self.b[m[0]]
            if p.lower() != piece:
                continue
            fn = sqname(m[0])
            if hint and not all(h in fn for h in hint):
                continue
            cands.append(m)
        if len(cands) != 1:
            raise ValueError("SAN %s: %d candidates in %s" % (san, len(cands), self.fen()))
        return self.to_uci(cands[0])

    def material(self):
        """(white_material, black_material, piece_count) in pawn units, kings excluded."""
        w = bl = n = 0
        for p in self.b:
            if p is None:
                continue
            n += 1
            if p.isupper():
                w += VALUE[p.lower()]
            else:
                bl += VALUE[p]
        return w, bl, n

    def phase(self):
        """Non-pawn material (both sides, pawn units): >= 50 opening/middlegame..."""
        return sum(VALUE[p.lower()] for p in self.b if p is not None and p.lower() in "nbrq")

    def uci_to_san(self, u):
        s, to, pr = self.parse_uci(u)
        p = self.b[s]
        t = p.lower()
        cap = self.b[to] is not None or (t == "p" and to == self.ep)
        if t == "k" and abs(to - s) == 2:
            san = "O-O" if to % 8 == 6 else "O-O-O"
        elif t == "p":
            san = (FILES[s % 8] + "x" if cap else "") + sqname(to) + ("=" + pr.upper() if pr else "")
        else:
            others = [m for m in self.legal() if m[1] == to and m[0] != s and self.b[m[0]] == p]
            dis = ""
            if others:
                if all(m[0] % 8 != s % 8 for m in others):
                    dis = FILES[s % 8]
                elif all(m[0] // 8 != s // 8 for m in others):
                    dis = str(s // 8 + 1)
                else:
                    dis = sqname(s)
            san = t.upper() + dis + ("x" if cap else "") + sqname(to)
        n = self.copy()
        n._make((s, to, pr))
        if n.in_check():
            san += "#" if not n.legal() else "+"
        return san
