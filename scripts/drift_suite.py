#!/usr/bin/env python3
"""Drift suite: a fixed-node pre-queue screen for search changes, scored against an
outside reference (Stockfish best moves and scores; measurement only).

Positions come from our ladder/peer games: middlegame positions where we later lost,
or drew a won position (the gradual-drift stretch), plus random controls from the same
game pool. Each position carries a game-level split (dev / hold) for honest validation.

    # 1. build positions from fastchess PGNs (stdlib SAN replay)
    python3 scripts/drift_suite.py build --pgn DIR [DIR ...] --out suite.jsonl
    # 2. reference labels: Stockfish MultiPV at fixed nodes (resumable)
    python3 scripts/drift_suite.py label --suite suite.jsonl --stockfish $(which stockfish)
    # 3. one build at fixed nodes, fresh process per position, 1 thread, Hash 64
    python3 scripts/drift_suite.py run --suite suite.jsonl --engine ./rustfish --nodes 200000 \
        --parallel 2 --out base.jsonl
    # 4. score moves the reference has no score for (Stockfish searchmoves; cached)
    python3 scripts/drift_suite.py fill --suite suite.jsonl --stockfish SF base.jsonl cand.jsonl
    # 5. paired comparison (bootstrap CI over positions; positive = candidate better)
    python3 scripts/drift_suite.py compare --suite suite.jsonl base.jsonl cand.jsonl
    # 6. validation of the metric against known SPRT results
    python3 scripts/drift_suite.py validate --suite suite.jsonl --pairs pairs.json

Metrics per position (reference = Stockfish at fixed nodes, cp from the mover's view):
  loss   ref(best) - ref(chosen), clamped to [0, LOSS_CAP] cp; averaged over the move
         chosen at the full budget and at budget/2 and budget/4 (same search trace)
  ok     chosen move within OK_MARGIN cp of the reference best ("acceptable")
  best   chosen move == reference best
"""
import argparse, hashlib, json, math, os, random, re, statistics, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LOSS_CAP = 300
OK_MARGIN = 15
MATE = 3000
OUR_NAME = 'rustfish'

# ---------------------------------------------------------------- minimal chess board
FILES = 'abcdefgh'
N_DIRS = (-17, -15, -10, -6, 6, 10, 15, 17)
K_DIRS = (-9, -8, -7, -1, 1, 7, 8, 9)
B_DIRS = (-9, -7, 7, 9)
R_DIRS = (-8, -1, 1, 8)


def sqi(n):
    return FILES.index(n[0]) + 8 * (int(n[1]) - 1)


def sqn(s):
    return FILES[s % 8] + str(s // 8 + 1)


def _step_ok(a, b):
    return 0 <= b < 64 and abs(a % 8 - b % 8) <= 2


class Board:
    def __init__(self, fen):
        parts = fen.split()
        self.b = [None] * 64
        for r, row in enumerate(parts[0].split('/')):
            f = 0
            for ch in row:
                if ch.isdigit():
                    f += int(ch)
                else:
                    self.b[(7 - r) * 8 + f] = ch
                    f += 1
        self.white = parts[1] == 'w'
        self.castle = '' if parts[2] == '-' else parts[2]
        self.ep = None if parts[3] == '-' else sqi(parts[3])
        self.half = int(parts[4]) if len(parts) > 4 else 0
        self.full = int(parts[5]) if len(parts) > 5 else 1

    def fen(self):
        rows = []
        for r in range(7, -1, -1):
            row, e = '', 0
            for f in range(8):
                p = self.b[r * 8 + f]
                if p is None:
                    e += 1
                else:
                    row += (str(e) if e else '') + p
                    e = 0
            rows.append(row + (str(e) if e else ''))
        ep = '-'
        if self.ep is not None:
            pawn, d = ('P', -8) if self.white else ('p', 8)
            for df in (-1, 1):
                s = self.ep + d + df
                if 0 <= s < 64 and abs(s % 8 - self.ep % 8) == 1 and self.b[s] == pawn:
                    ep = sqn(self.ep)
        return (f"{'/'.join(rows)} {'w' if self.white else 'b'} {self.castle or '-'} {ep} "
                f"{self.half} {self.full}")

    def own(self, p, white):
        return p is not None and p.isupper() == white

    def attacked(self, s, by_white):
        b = self.b
        for d in ((-7, -9) if by_white else (7, 9)):
            t = s + d
            if 0 <= t < 64 and abs(t % 8 - s % 8) == 1 and b[t] == ('P' if by_white else 'p'):
                return True
        n, k = ('N', 'K') if by_white else ('n', 'k')
        for d in N_DIRS:
            t = s + d
            if _step_ok(s, t) and b[t] == n:
                return True
        for d in K_DIRS:
            t = s + d
            if _step_ok(s, t) and abs(t % 8 - s % 8) <= 1 and b[t] == k:
                return True
        for dirs, pcs in ((B_DIRS, ('B', 'Q') if by_white else ('b', 'q')),
                          (R_DIRS, ('R', 'Q') if by_white else ('r', 'q'))):
            for d in dirs:
                t = s
                while True:
                    nt = t + d
                    if not 0 <= nt < 64 or abs(nt % 8 - t % 8) > 1:
                        break
                    t = nt
                    if b[t] is not None:
                        if b[t] in pcs:
                            return True
                        break
        return False

    def king_sq(self, white):
        return self.b.index('K' if white else 'k')

    def in_check(self):
        return self.attacked(self.king_sq(self.white), not self.white)

    def pseudo(self):
        b, w, out = self.b, self.white, []
        for s in range(64):
            p = b[s]
            if p is None or p.isupper() != w:
                continue
            u = p.upper()
            if u == 'P':
                d = 8 if w else -8
                start, last = (1, 7) if w else (6, 0)
                t = s + d
                if 0 <= t < 64 and b[t] is None:
                    self._pawn_add(out, s, t, last)
                    if s // 8 == start and b[t + d] is None:
                        out.append((s, t + d, None))
                for df in (-1, 1):
                    t = s + d + df
                    if 0 <= t < 64 and abs(t % 8 - s % 8) == 1:
                        if (b[t] is not None and not self.own(b[t], w)) or t == self.ep:
                            self._pawn_add(out, s, t, last)
            elif u in 'NK':
                for d in (N_DIRS if u == 'N' else K_DIRS):
                    t = s + d
                    if _step_ok(s, t) and (u == 'N' or abs(t % 8 - s % 8) <= 1) and not self.own(b[t], w):
                        out.append((s, t, None))
            else:
                for d in (B_DIRS if u == 'B' else R_DIRS if u == 'R' else B_DIRS + R_DIRS):
                    t = s
                    while True:
                        nt = t + d
                        if not 0 <= nt < 64 or abs(nt % 8 - t % 8) > 1:
                            break
                        t = nt
                        if b[t] is None:
                            out.append((s, t, None))
                        else:
                            if not self.own(b[t], w):
                                out.append((s, t, None))
                            break
        for k, ks, side, rook, opp in ((4, 'KQ', w, 'R', False), (60, 'kq', not w, 'r', True)):
            if not side or b[k] != ('K' if rook == 'R' else 'k'):
                continue
            if ks[0] in self.castle and b[k + 1] is None and b[k + 2] is None and b[k + 3] == rook \
                    and not any(self.attacked(x, opp) for x in (k, k + 1, k + 2)):
                out.append((k, k + 2, None))
            if ks[1] in self.castle and b[k - 1] is None and b[k - 2] is None and b[k - 3] is None \
                    and b[k - 4] == rook and not any(self.attacked(x, opp) for x in (k, k - 1, k - 2)):
                out.append((k, k - 2, None))
        return out

    @staticmethod
    def _pawn_add(out, s, t, last):
        if t // 8 == last:
            out.extend((s, t, pr) for pr in 'qrbn')
        else:
            out.append((s, t, None))

    def push(self, m):
        s, t, pr = m
        b = self.b
        p = b[s]
        undo = (list(b), self.white, self.castle, self.ep, self.half, self.full)
        cap = b[t] is not None
        if p.upper() == 'P' and t == self.ep:
            b[t + (-8 if self.white else 8)] = None
            cap = True
        b[t] = (pr.upper() if self.white else pr) if pr else p
        b[s] = None
        if p.upper() == 'K' and abs(t - s) == 2:
            if t == s + 2:
                b[s + 1], b[s + 3] = b[s + 3], None
            else:
                b[s - 1], b[s - 4] = b[s - 4], None
        self.ep = (s + t) // 2 if p.upper() == 'P' and abs(t - s) == 16 else None
        for x, c in ((0, 'Q'), (7, 'K'), (56, 'q'), (63, 'k')):
            if s == x or t == x:
                self.castle = self.castle.replace(c, '')
        if s == 4:
            self.castle = self.castle.replace('K', '').replace('Q', '')
        if s == 60:
            self.castle = self.castle.replace('k', '').replace('q', '')
        self.half = 0 if cap or p.upper() == 'P' else self.half + 1
        if not self.white:
            self.full += 1
        self.white = not self.white
        return undo

    def pop(self, undo):
        b, self.white, self.castle, self.ep, self.half, self.full = undo
        self.b = list(b)

    def legal(self):
        res = []
        for m in self.pseudo():
            u = self.push(m)
            if not self.attacked(self.king_sq(not self.white), self.white):
                res.append(m)
            self.pop(u)
        return res

    @staticmethod
    def uci(m):
        return sqn(m[0]) + sqn(m[1]) + (m[2] or '')

    def parse_san(self, san):
        s = san.rstrip('+#!?')
        legal = self.legal()
        if s in ('O-O', '0-0', 'O-O-O', '0-0-0'):
            long_ = s.count('O') + s.count('0') == 3
            cand = [m for m in legal if self.b[m[0]].upper() == 'K' and (m[0] - m[1] if long_ else m[1] - m[0]) == 2]
        else:
            pr = None
            if '=' in s:
                s, pr = s.split('=')
                pr = pr.lower()
            piece = s[0] if s[0] in 'NBRQK' else 'P'
            body = (s[1:] if piece != 'P' else s).replace('x', '')
            dest, dis = sqi(body[-2:]), body[:-2]
            cand = [m for m in legal if m[1] == dest and self.b[m[0]].upper() == piece and m[2] == pr
                    and all((c in FILES and sqn(m[0])[0] == c) or (c.isdigit() and sqn(m[0])[1] == c) for c in dis)]
        if len(cand) != 1:
            raise ValueError(f'bad SAN {san} in {self.fen()}')
        return cand[0]

    def counts(self):
        pcs = [p for p in self.b if p]
        phase = sum({'n': 1, 'b': 1, 'r': 2, 'q': 4}.get(p.lower(), 0) for p in pcs)
        return dict(phase=min(24, phase), pawns=sum(p in 'Pp' for p in pcs),
                    queens=sum(p in 'Qq' for p in pcs))


# ---------------------------------------------------------------- PGN parsing
TAG = re.compile(r'\[(\w+)\s+"(.*)"\]')
EVAL = re.compile(r'^([+-]?)(M?)(\d+(?:\.\d+)?)/\d+')


def parse_eval(c):
    m = EVAL.match(c.strip())
    if not m:
        return None
    sign = -1 if m.group(1) == '-' else 1
    if m.group(2):
        return sign * MATE
    return sign * int(round(float(m.group(3)) * 100))


def read_pgns(paths):
    for path in paths:
        text = Path(path).read_text(errors='replace')
        for chunk in re.split(r'\n(?=\[Event )', text):
            tags = dict(TAG.findall(chunk))
            if not tags:
                continue
            body = '\n'.join(l for l in chunk.splitlines() if not l.startswith('['))
            toks = re.findall(r'\{[^}]*\}|[^\s{}]+', body)
            moves = []
            for t in toks:
                if t.startswith('{'):
                    if moves and moves[-1][1] is None:
                        moves[-1][1] = t[1:-1]
                elif re.match(r'^\d+\.+$', t) or t in ('1-0', '0-1', '1/2-1/2', '*'):
                    continue
                else:
                    t = re.sub(r'^\d+\.+', '', t)
                    if t:
                        moves.append([t, None])
            yield path, tags, moves


def game_key(path, tags):
    return f"{Path(path).name}|{tags.get('Round')}|{tags.get('GameStartTime')}|{tags.get('White')}|{tags.get('Black')}"


def h01(s):
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) / 2 ** 32


def first_persist(vals, start, cond, end=None):
    """First index k >= start with cond(v) for every non-None v in vals[k:end]."""
    end = len(vals) if end is None else end
    for k in range(start, end):
        if vals[k] is None or not cond(vals[k]):
            continue
        if all(v is None or cond(v) for v in vals[k:end]):
            return k
    return None


def cmd_build(a):
    files = []
    for d in a.pgn:
        files += sorted(Path(d).rglob('*.pgn')) if Path(d).is_dir() else [Path(d)]
    rng = random.Random(a.seed)
    drift, controls, ngames, nbad = [], [], 0, 0
    stats = dict(loss=0, wondraw=0)
    for path, tags, moves in read_pgns(files):
        if OUR_NAME not in (tags.get('White'), tags.get('Black')):
            continue
        ngames += 1
        we_white = tags['White'] == OUR_NAME
        res = tags.get('Result')
        result = 0.5 if res == '1/2-1/2' else (1.0 if (res == '1-0') == we_white else 0.0)
        board = Board(tags.get('FEN', 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'))
        own = []  # per own move: fen, own eval, opponent eval (our view), counts, book flag, fullmove
        try:
            for i, (san, com) in enumerate(moves):
                ours = board.white == we_white
                ev = parse_eval(com or '')
                if ours:
                    own.append(dict(fen=board.fen(), us=ev, book=(com or '').strip() == 'book',
                                    full=board.full, check=board.in_check(), played=None, **board.counts()))
                elif own and ev is not None:
                    own[-1]['opp'] = -ev
                m = board.parse_san(san)
                if ours:
                    own[-1]['played'] = board.uci(m)
                board.push(m)
        except (ValueError, IndexError):
            nbad += 1
            continue
        if len(own) < 12:
            continue
        opp = [o.get('opp') for o in own]
        us = [o['us'] for o in own]
        key = game_key(path, tags)
        split = 'hold' if h01('split|' + key) < a.holdout else 'dev'
        src = 'clover' if 'clover' in (tags.get('White', '') + tags.get('Black', '')) else 'ladder'

        def eligible(k):
            o = own[k]
            return (not o['book'] and o['full'] >= a.min_move and o['phase'] >= a.min_phase
                    and o['us'] is not None and abs(o['us']) < 1000)

        window, kind = None, None
        if result == 0.0:
            d = first_persist(opp, 0, lambda v: v <= -100)
            if d is not None:
                s = first_persist(opp, 0, lambda v: v <= -30, d + 1)
                if s is not None and opp[s] is not None and opp[s] > -50:
                    s2 = next((k for k in range(s, d + 1) if opp[k] is not None and opp[k] <= -50), s)
                    s = s2
                s = d - 4 if s is None else min(s, d - 1)
                window, kind = (max(0, s - a.pre), d + 1), 'loss'
                stats['loss'] += 1
        elif result == 0.5:
            p = next((k for k in range(len(own)) if us[k] is not None and opp[k] is not None
                      and us[k] >= 150 and opp[k] >= 100), None)
            if p is not None:
                e = next((k for k in range(p, len(own)) if opp[k] is not None and opp[k] <= 50), len(own) - 1)
                window, kind = (p, e + 1), 'wondraw'
                stats['wondraw'] += 1
        taken = set()
        if window:
            idx = [k for k in range(window[0], min(window[1] + 1, len(own))) if eligible(k)]
            if len(idx) > a.per_game:
                step = len(idx) / a.per_game
                idx = [idx[int(step * j + step / 2)] for j in range(a.per_game)]
            for k in idx:
                taken.add(k)
                drift.append(dict(fen=own[k]['fen'], kind=kind, src=src, split=split, game=key,
                                  played=own[k]['played'], us=us[k], opp=opp[k], full=own[k]['full'],
                                  phase=own[k]['phase'], pawns=own[k]['pawns'], queens=own[k]['queens']))
        pool = [k for k in range(len(own)) if k not in taken and eligible(k) and own[k]['full'] <= a.max_move]
        if pool:
            k = rng.choice(pool)
            controls.append(dict(fen=own[k]['fen'], kind='control', src=src, split=split, game=key,
                                 played=own[k]['played'], us=us[k], opp=opp[k], full=own[k]['full'],
                                 phase=own[k]['phase'], pawns=own[k]['pawns'], queens=own[k]['queens']))
    seen, out = set(), []
    rng.shuffle(controls)
    controls = controls[:int(len(drift) * a.control_frac)]
    for r in drift + controls:
        f4 = ' '.join(r['fen'].split()[:4])
        if f4 in seen:
            continue
        seen.add(f4)
        out.append(r)
    if a.max and len(out) > a.max:
        rng.shuffle(out)
        out = out[:a.max]
    out.sort(key=lambda r: (r['kind'], r['game'], r['full']))
    for i, r in enumerate(out):
        r['id'] = i
    with open(a.out, 'w') as f:
        for r in out:
            f.write(json.dumps(r) + '\n')
    by = {}
    for r in out:
        by[(r['kind'], r['src'], r['split'])] = by.get((r['kind'], r['src'], r['split']), 0) + 1
    print(f'games {ngames} (unparsable {nbad}); loss windows {stats["loss"]}, won-draw windows {stats["wondraw"]}')
    print(f'positions {len(out)}: ' + ', '.join(f'{"/".join(k)} {v}' for k, v in sorted(by.items())))


# ---------------------------------------------------------------- UCI helpers
def score_cp(line):
    m = re.search(r' score (cp|mate) (-?\d+)', line)
    if not m:
        return None
    v = int(m.group(2))
    if m.group(1) == 'mate':
        return MATE if v > 0 else -MATE
    return max(-MATE, min(MATE, v))


class Uci:
    """Persistent UCI process (used for the reference engine)."""

    def __init__(self, path, options=(), nice=19):
        cmd = (['nice', '-n', str(nice)] if nice else []) + [path]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send('uci')
        self.wait('uciok')
        for k, v in options:
            self.send(f'setoption name {k} value {v}')
        self.send('isready')
        self.wait('readyok')

    def send(self, s):
        self.p.stdin.write(s + '\n')
        self.p.stdin.flush()

    def wait(self, tok):
        for line in self.p.stdout:
            if line.startswith(tok):
                return line
        raise RuntimeError('engine died')

    def multipv(self, fen, nodes, searchmoves=None):
        self.send('ucinewgame')
        self.send('isready')
        self.wait('readyok')
        self.send(f'position fen {fen}')
        self.send(f'go nodes {nodes}' + (' searchmoves ' + ' '.join(searchmoves) if searchmoves else ''))
        lines = {}
        for line in self.p.stdout:
            if line.startswith('info') and ' pv ' in line:
                if ' bound' in line.split(' pv ')[0]:
                    continue
                mp = re.search(r' multipv (\d+)', line)
                k = int(mp.group(1)) if mp else 1
                lines[k] = (line.split(' pv ')[1].split()[0], score_cp(line),
                            int(re.search(r' depth (\d+)', line).group(1)))
            elif line.startswith('bestmove'):
                return line.split()[1], lines

    def close(self):
        try:
            self.send('quit')
        except BrokenPipeError:
            pass
        self.p.wait()


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def labels_path(suite):
    return Path(suite).with_name(Path(suite).stem + '-labels.jsonl')


def load_labels(suite):
    """{id: {'best': move, 'score': cp, 'scores': {move: cp}, 'depth': d}}; extra rows merge in."""
    lab = {}
    p = labels_path(suite)
    if p.exists():
        for r in load_jsonl(p):
            if 'best' in r:
                lab[r['id']] = dict(best=r['best'], score=r['score'], scores=dict(r['scores']),
                                    depth=r.get('depth'), nodes=r.get('nodes'))
        for r in load_jsonl(p):
            if 'move' in r and r['id'] in lab:
                lab[r['id']]['scores'].setdefault(r['move'], r['cp'])
    return lab


def cmd_label(a):
    suite = load_jsonl(a.suite)
    done = load_labels(a.suite)
    todo = [p for p in suite if p['id'] not in done]
    if a.reverse:  # a second labeller can work from the other end; labels merge by id
        todo = todo[::-1]
    if a.limit:
        todo = todo[:a.limit]
    print(f'{len(todo)} positions to label ({len(done)} done), nodes {a.nodes}, multipv {a.multipv}', flush=True)
    sf = Uci(a.stockfish, [('Threads', 1), ('Hash', a.hash), ('MultiPV', a.multipv)])
    t0 = time.time()
    with open(labels_path(a.suite), 'a') as f:
        for i, p in enumerate(todo):
            best, lines = sf.multipv(p['fen'], a.nodes)
            scores = {}
            for k in sorted(lines):
                mv, cp, d = lines[k]
                if cp is not None:
                    scores.setdefault(mv, cp)
            top = lines.get(1)
            f.write(json.dumps(dict(id=p['id'], best=best, score=scores.get(best, top[1] if top else 0),
                                    scores=scores, depth=top[2] if top else None, nodes=a.nodes)) + '\n')
            f.flush()
            if (i + 1) % 50 == 0:
                el = time.time() - t0
                print(f'{i + 1}/{len(todo)} {el:.0f}s, eta {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min', flush=True)
    sf.close()


# ---------------------------------------------------------------- running a build
def search_once(engine, fen, nodes, options, hash_mb, nice):
    cmd = (['nice', '-n', str(nice)] if nice else []) + [engine]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    opts = ''.join(f'setoption name {k} value {v}\n' for k, v in
                   [('Hash', hash_mb), ('OwnBook', 'false'), ('Threads', 1)] + list(options))
    p.stdin.write(f'{opts}isready\nposition fen {fen}\ngo nodes {nodes}\n')
    p.stdin.flush()
    rows, best = [], None
    for line in p.stdout:
        if line.startswith('info') and ' pv ' in line and ' depth ' in line:
            if ' bound' in line.split(' pv ')[0]:
                continue
            rows.append((int(re.search(r' depth (\d+)', line).group(1)), line.split(' pv ')[1].split()[0],
                         score_cp(line), int(re.search(r' nodes (\d+)', line).group(1))))
        elif line.startswith('bestmove'):
            best = line.split()[1]
            break
    try:
        p.stdin.write('quit\n')
        p.stdin.flush()
    except BrokenPipeError:
        pass
    p.wait()
    return best, rows


def ladder_moves(best, rows, nodes, ladder):
    """Move played at the full budget, and the PV move of the deepest completed iteration
    within budget/2, /4, ... (a fixed-node search is deterministic, so its truncated trace
    is the smaller search up to its last completed iteration)."""
    out = [best]
    for k in range(1, ladder):
        lim = nodes >> k
        inside = [r for r in rows if r[3] <= lim]
        out.append(inside[-1][1] if inside else None)
    return out


def cmd_run(a):
    suite = load_jsonl(a.suite)
    if a.split != 'all':
        suite = [p for p in suite if p['split'] == a.split]
    if a.limit:
        suite = suite[:a.limit]
    opts = [tuple(o.split('=', 1)) for o in a.option]

    def one(p):
        best, rows = search_once(a.engine, p['fen'], a.nodes, opts, a.hash, a.nice)
        return dict(id=p['id'], moves=ladder_moves(best, rows, a.nodes, a.ladder),
                    depth=rows[-1][0] if rows else 0, nodes=rows[-1][3] if rows else 0,
                    cp=rows[-1][2] if rows else None)

    t0 = time.time()
    with ThreadPoolExecutor(a.parallel) as ex:
        res = list(ex.map(one, suite))
    dt = time.time() - t0
    meta = dict(engine=a.engine, nodes=a.nodes, ladder=a.ladder, options=a.option, positions=len(res),
                seconds=round(dt, 1), parallel=a.parallel, label=a.label or Path(a.engine).name)
    with open(a.out, 'w') as f:
        f.write(json.dumps(dict(meta=meta)) + '\n')
        for r in res:
            f.write(json.dumps(r) + '\n')
    print(f'{len(res)} positions in {dt:.0f}s ({a.parallel} parallel), mean depth '
          f'{statistics.fmean(r["depth"] for r in res):.1f}')


def read_res(path):
    rows = load_jsonl(path)
    return rows[0]['meta'], {r['id']: r for r in rows[1:]}


def cmd_fill(a):
    lab = load_labels(a.suite)
    fens = {p['id']: p['fen'] for p in load_jsonl(a.suite)}
    need = set()
    for path in a.results:
        _, res = read_res(path)
        for i, r in res.items():
            if i in lab:
                for m in r['moves']:
                    if m and m not in lab[i]['scores']:
                        need.add((i, m))
    need = sorted(need)
    print(f'{len(need)} (position, move) pairs to score with searchmoves at {a.nodes} nodes', flush=True)
    if not need:
        return
    sf = Uci(a.stockfish, [('Threads', 1), ('Hash', a.hash), ('MultiPV', 1)])
    t0 = time.time()
    with open(labels_path(a.suite), 'a') as f:
        for j, (i, m) in enumerate(need):
            _, lines = sf.multipv(fens[i], a.nodes, searchmoves=[m])
            cp = lines.get(1, (None, None, None))[1]
            if cp is not None:
                f.write(json.dumps(dict(id=i, move=m, cp=cp, nodes=a.nodes)) + '\n')
                f.flush()
            if (j + 1) % 100 == 0:
                print(f'{j + 1}/{len(need)} {time.time() - t0:.0f}s', flush=True)
    sf.close()


# ---------------------------------------------------------------- scoring
def wp(cp):
    return 1.0 / (1.0 + math.exp(-cp / 200.0))


def score_res(res, lab, ids):
    """Per position: (loss cp, wp loss milli, ok, best, exact) averaged over the ladder."""
    out = {}
    for i in ids:
        L = lab[i]
        losses, wls, oks, bests, exact = [], [], [], [], 0
        floor = min(L['scores'].values()) if L['scores'] else L['score']
        for m in res[i]['moves']:
            if m is None:
                continue
            sc = L['scores'].get(m)
            if sc is None:  # unscored: at least as bad as the worst scored move
                sc = floor - 1
            else:
                exact += 1
            loss = max(0, min(LOSS_CAP, L['score'] - sc))
            losses.append(loss)
            wls.append(1000 * max(0.0, wp(L['score']) - wp(L['score'] - loss)))
            oks.append(loss <= OK_MARGIN)
            bests.append(m == L['best'])
        if losses:
            out[i] = (statistics.fmean(losses), statistics.fmean(wls), statistics.fmean(oks),
                      statistics.fmean(bests), exact / len(losses))
    return out


METRICS = ('loss', 'wpl', 'ok', 'best')


def boot_ci(vals, n=2000, seed=1):
    rng = random.Random(seed)
    k = len(vals)
    s = sorted(statistics.fmean(vals[rng.randrange(k)] for _ in range(k)) for _ in range(n))
    return s[int(0.025 * n)], s[int(0.975 * n) - 1]


def suite_ids(suite, lab, split='all', kind='all'):
    return [p['id'] for p in suite if p['id'] in lab and (split == 'all' or p['split'] == split)
            and (kind == 'all' or (p['kind'] == 'control') == (kind == 'control'))
            and abs(lab[p['id']]['score']) <= SCORE_WINDOW]


SCORE_WINDOW = 600  # drop positions the reference already calls decided


def paired(base, cand, lab, ids):
    """Per-position deltas, positive = candidate better."""
    sb, sc = score_res(base, lab, ids), score_res(cand, lab, ids)
    common = [i for i in ids if i in sb and i in sc]
    d = {
        'loss': [sb[i][0] - sc[i][0] for i in common],
        'wpl': [sb[i][1] - sc[i][1] for i in common],
        'ok': [sc[i][2] - sb[i][2] for i in common],
        'best': [sc[i][3] - sb[i][3] for i in common],
    }
    changed = sum(base[i]['moves'][0] != cand[i]['moves'][0] for i in common)
    exact = statistics.fmean(min(sb[i][4], sc[i][4]) for i in common) if common else 0
    return common, d, changed, exact, sb, sc


def cmd_compare(a):
    suite = load_jsonl(a.suite)
    lab = load_labels(a.suite)
    mb, base = read_res(a.base)
    mc, cand = read_res(a.cand)
    ids = suite_ids(suite, lab, a.split, a.kind)
    common, d, changed, exact, sb, sc = paired(base, cand, lab, ids)
    print(f'{mc["label"]} vs {mb["label"]} at {mb["nodes"]} nodes: {len(common)} positions '
          f'({a.split}/{a.kind}), first move differs in {changed}, scored exactly {100 * exact:.0f}%')
    for k, unit in (('loss', 'cp'), ('wpl', 'milli-wp'), ('ok', 'share'), ('best', 'share')):
        m = statistics.fmean(d[k])
        lo, hi = boot_ci(d[k], a.boot)
        sd = statistics.pstdev(d[k]) or 1e-9
        print(f'  d {k:5} {m:+.4f} [{lo:+.4f}, {hi:+.4f}] {unit}  z {m / (sd / math.sqrt(len(d[k]))):+.2f}')
    print(f'  base: loss {statistics.fmean(v[0] for v in sb.values()):.2f} cp, ok '
          f'{statistics.fmean(v[2] for v in sb.values()):.3f}; cand: loss '
          f'{statistics.fmean(v[0] for v in sc.values()):.2f} cp, ok {statistics.fmean(v[2] for v in sc.values()):.3f}')


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((p - mx) * (q - my) for p, q in zip(rx, ry))
    den = math.sqrt(sum((p - mx) ** 2 for p in rx) * sum((q - my) ** 2 for q in ry))
    return num / den if den else 0.0


def cmd_validate(a):
    """pairs.json: [{"name", "base": res.jsonl, "cand": res.jsonl, "elo": float or null (dummy)}]"""
    suite = load_jsonl(a.suite)
    lab = load_labels(a.suite)
    pairs = json.load(open(a.pairs))
    for split in ('all', 'dev', 'hold'):
        for kind in ('all', 'drift', 'control'):
            if a.brief and (split, kind) not in (('all', 'all'), ('hold', 'all'), ('all', 'drift'), ('all', 'control')):
                continue
            ids = suite_ids(suite, lab, split, kind)
            rows = []
            for pr in pairs:
                _, base = read_res(pr['base'])
                _, cand = read_res(pr['cand'])
                common, d, changed, _, _, _ = paired(base, cand, lab, ids)
                zs = {}
                for k in METRICS:
                    m = statistics.fmean(d[k])
                    sd = statistics.pstdev(d[k]) or 1e-9
                    zs[k] = (m, m / (sd / math.sqrt(len(d[k]))))
                rows.append((pr, zs, changed, len(common)))
            print(f'== split {split}, kind {kind}: {rows[0][3] if rows else 0} positions')
            print(f'  {"pair":32} {"elo":>7} {"chg":>5} ' + ' '.join(f'{k + " (z)":>16}' for k in METRICS))
            for pr, zs, changed, n in sorted(rows, key=lambda r: (r[0]['elo'] is None, r[0]['elo'] or 0)):
                e = '  dummy' if pr['elo'] is None else f'{pr["elo"]:+7.2f}'
                print(f'  {pr["name"]:32} {e} {changed:5} ' + ' '.join(
                    f'{zs[k][0]:+8.3f} ({zs[k][1]:+5.1f})' for k in METRICS))
            real = [r for r in rows if r[0]['elo'] is not None]
            dums = [r for r in rows if r[0]['elo'] is None]
            if len(real) >= 3:
                print('  spearman vs SPRT elo: ' + ', '.join(
                    f'{k} {spearman([r[1][k][0] for r in real], [r[0]["elo"] for r in real]):+.2f}' for k in METRICS))
            if dums:
                print('  dummy |z| max: ' + ', '.join(f'{k} {max(abs(r[1][k][1]) for r in dums):.1f}' for k in METRICS))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    b = sp.add_parser('build')
    b.add_argument('--pgn', nargs='+', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--per-game', type=int, default=3)
    b.add_argument('--pre', type=int, default=3, help='own moves before the drift start to include')
    b.add_argument('--min-move', type=int, default=10)
    b.add_argument('--max-move', type=int, default=45)
    b.add_argument('--min-phase', type=int, default=10, help='non-pawn material phase (0..24)')
    b.add_argument('--control-frac', type=float, default=0.3)
    b.add_argument('--holdout', type=float, default=0.3)
    b.add_argument('--max', type=int, default=0)
    b.add_argument('--seed', type=int, default=1)
    lb = sp.add_parser('label')
    lb.add_argument('--suite', required=True)
    lb.add_argument('--stockfish', required=True)
    lb.add_argument('--nodes', type=int, default=3_000_000)
    lb.add_argument('--multipv', type=int, default=4)
    lb.add_argument('--hash', type=int, default=128)
    lb.add_argument('--limit', type=int, default=0)
    lb.add_argument('--reverse', action='store_true')
    r = sp.add_parser('run')
    r.add_argument('--suite', required=True)
    r.add_argument('--engine', required=True)
    r.add_argument('--nodes', type=int, default=200_000)
    r.add_argument('--ladder', type=int, default=3, help='also score the move at budget/2, /4, ...')
    r.add_argument('--option', action='append', default=[], help='UCI option Name=Value')
    r.add_argument('--hash', type=int, default=64)
    r.add_argument('--parallel', type=int, default=2)
    r.add_argument('--nice', type=int, default=19)
    r.add_argument('--split', default='all', choices=('all', 'dev', 'hold'))
    r.add_argument('--limit', type=int, default=0)
    r.add_argument('--label')
    r.add_argument('--out', required=True)
    fl = sp.add_parser('fill')
    fl.add_argument('--suite', required=True)
    fl.add_argument('--stockfish', required=True)
    fl.add_argument('--nodes', type=int, default=1_000_000)
    fl.add_argument('--hash', type=int, default=128)
    fl.add_argument('results', nargs='+')
    c = sp.add_parser('compare')
    c.add_argument('--suite', required=True)
    c.add_argument('--split', default='all', choices=('all', 'dev', 'hold'))
    c.add_argument('--kind', default='all', choices=('all', 'drift', 'control'))
    c.add_argument('--boot', type=int, default=2000)
    c.add_argument('base')
    c.add_argument('cand')
    v = sp.add_parser('validate')
    v.add_argument('--suite', required=True)
    v.add_argument('--pairs', required=True)
    v.add_argument('--brief', action='store_true')
    a = ap.parse_args()
    dict(build=cmd_build, label=cmd_label, run=cmd_run, fill=cmd_fill, compare=cmd_compare,
         validate=cmd_validate)[a.cmd](a)


if __name__ == '__main__':
    main()
