#!/usr/bin/env python3
"""Run one fresh 1-thread `go nodes N` search per position and log, per position,
every iteration's depth / seldepth / nodes from the UCI info lines, plus the
`info string nodemap {...}` line a `--features nodemap` rustfish build prints
(docs/research-2026-12-11-nodemap.md). Works for any UCI engine (peers give
info lines only), so effective branching factors can be compared black-box.

    python3 scripts/diag/nodemap_run.py --engine ./rustfish-nodemap \
        --fens scripts/diag/nodemap-fens.txt --nodes 1000000 --out nm-main.jsonl

`--select SUITE.jsonl` writes the FEN file instead: 200 middlegame positions
(phase 8..22, move >= 12) picked at a fixed stride from a drift-suite file.
"""
import argparse, json, re, subprocess, sys

INFO = re.compile(r'\bdepth (\d+)\b.*?\bnodes (\d+)\b')


def search(engine, fen, nodes, hash_mb, options=()):
    p = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    opts = ''.join(f'setoption name {k} value {v}\n' for k, v in (o.split('=', 1) for o in options))
    p.stdin.write(f'uci\n{opts}setoption name Threads value 1\nsetoption name Hash value {hash_mb}\n'
                  f'setoption name OwnBook value false\nucinewgame\nisready\n'
                  f'position fen {fen}\ngo nodes {nodes}\n')
    p.stdin.flush()
    iters, nm, best = [], None, None
    for line in p.stdout:
        if line.startswith('info string nodemap '):
            nm = json.loads(line[len('info string nodemap '):])
        elif line.startswith('info') and ' pv ' in line and ' depth ' in line and 'bound' not in line:
            m = INFO.search(line)
            sd = re.search(r'\bseldepth (\d+)', line)
            if m:
                iters.append([int(m.group(1)), int(sd.group(1)) if sd else None, int(m.group(2)),
                              line.split(' pv ')[1].split()[0]])
        elif line.startswith('bestmove'):
            best = line.split()[1]
            break
    p.stdin.write('quit\n'); p.stdin.flush()
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:  # some engines hang on quit after `go nodes`
        p.kill(); p.wait()
    return {'iters': iters, 'best': best, 'nodemap': nm}


def select(suite, n):
    rows = [json.loads(l) for l in open(suite)]
    mg = [r for r in rows if 8 <= r.get('phase', 0) <= 22 and r.get('full', 0) >= 12]
    step = max(1, len(mg) // n)
    return [r['fen'] for r in mg[::step][:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine')
    ap.add_argument('--fens', default='scripts/diag/nodemap-fens.txt')
    ap.add_argument('--nodes', type=int, default=1_000_000)
    ap.add_argument('--hash', type=int, default=64)
    ap.add_argument('--out')
    ap.add_argument('--select', help='drift-suite jsonl: write --fens and exit')
    ap.add_argument('--count', type=int, default=200)
    ap.add_argument('--option', action='append', default=[], help='UCI option name=value (repeatable)')
    ap.add_argument('--resume', action='store_true', help='append, skipping FENs already in --out')
    a = ap.parse_args()
    if a.select:
        open(a.fens, 'w').write('\n'.join(select(a.select, a.count)) + '\n')
        return
    fens = [l.strip() for l in open(a.fens) if l.strip()]
    done = set()
    if a.resume:
        try:
            done = {json.loads(l)['fen'] for l in open(a.out) if l.strip()}
        except FileNotFoundError:
            pass
    with open(a.out, 'a' if a.resume else 'w') as out:
        for i, fen in enumerate(fens):
            if fen in done:
                continue
            r = search(a.engine, fen, a.nodes, a.hash, a.option)
            r['fen'] = fen
            out.write(json.dumps(r, separators=(',', ':')) + '\n')
            out.flush()
            print(f'{i + 1}/{len(fens)} depth {r["iters"][-1][0] if r["iters"] else "-"}', file=sys.stderr)


if __name__ == '__main__':
    main()
