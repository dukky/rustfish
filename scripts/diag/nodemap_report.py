#!/usr/bin/env python3
"""Summarise nodemap_run.py output: where rustfish's nodes go, and the
effective branching factor next to peers' (black-box, from UCI info lines).

    python3 scripts/diag/nodemap_report.py --map nm-main.jsonl --peer clover=nm-clover.jsonl
"""
import argparse, json, math, statistics as st

T = ['PV', 'CUT', 'ALL']


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def add(a, b):
    if isinstance(a, list):
        return [add(x, y) for x, y in zip(a, b)]
    return a + b


def depth_at(iters, budget):
    d = 0
    for it in iters:
        if it[2] <= budget:
            d = max(d, it[0])
    return d


def ebf(iters, lo=10_000):
    """Slope of log(nodes) vs depth over iterations past `lo` nodes."""
    pts = [(it[0], math.log(it[2])) for it in iters if it[2] >= lo]
    if len(pts) < 3:
        return None
    mx = st.mean(p[0] for p in pts); my = st.mean(p[1] for p in pts)
    num = sum((x - mx) * (y - my) for x, y in pts); den = sum((x - mx) ** 2 for x, _ in pts)
    return math.exp(num / den) if den else None


def ebf_table(name, rows):
    out = []
    for b in (50_000, 200_000, 1_000_000):
        out.append(f'{st.mean(depth_at(r["iters"], b) for r in rows):.1f}')
    e = [x for x in (ebf(r['iters']) for r in rows) if x]
    sd = [it[1] for r in rows for it in r['iters'][-1:] if it[1] is not None]
    # nodes to reach fixed depths (median over positions that reached them)
    nd = []
    for d in (10, 12, 14, 16):
        v = [next((it[2] for it in r['iters'] if it[0] == d), None) for r in rows]
        v = [x for x in v if x]
        nd.append(f'{st.median(v)/1000:.0f}k ({len(v)})' if v else '-')
    print(f'| {name} | {" / ".join(out)} | {st.median(e):.2f} (gmean {math.exp(st.mean(map(math.log, e))):.2f}) | '
          f'{st.mean(sd) if sd else float("nan"):.1f} | {" | ".join(nd)} |')


def pct(a, b):
    return f'{100 * a / b:.1f}%' if b else '-'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', required=True)
    ap.add_argument('--peer', action='append', default=[])
    ap.add_argument('--maxd', type=int, default=16)
    a = ap.parse_args()
    rows = load(a.map)
    M = None
    for r in rows:
        M = r['nodemap'] if M is None else {k: (add(M[k], v) if isinstance(v, (list, int)) and k not in ('iters',) and not k.endswith('names') else v) for k, v in r['nodemap'].items()}
    tot = M['total_nodes']; q = M['q_nodes']
    nodes = M['nodes']  # [d][exp][obs]
    main_n = sum(sum(sum(o) for o in e) for e in nodes)
    drop = sum(sum(o) for o in nodes[0])
    print(f'positions {len(rows)}, total counted nodes {tot}')
    print(f'negamax entries {main_n} ({pct(main_n, tot)}), of which depth<=0 drops to qsearch {drop} ({pct(drop, tot)}; '
          f'each also counted again as a qsearch node); qsearch entries {q} ({pct(q, tot)})')
    exits = M['exit_names']; X = M['exit']
    print('\n## Nodes by requested depth (share of all counted nodes), node types, exits')
    print('| d | nodes | share | exp PV/CUT/ALL | CUT->obs cut | ALL->obs all | avg subtree CUT / ALL | ' + ' | '.join(exits) + ' |')
    for d in range(0, a.maxd + 1):
        n = sum(sum(o) for o in nodes[d])
        if not n:
            continue
        ex = [sum(nodes[d][e]) for e in range(3)]
        cc = pct(nodes[d][1][1], ex[1]); aa = pct(nodes[d][2][2], ex[2])
        sub = [M['subtree'][d][e] / ex[e] if ex[e] else 0 for e in range(3)]
        xs = ' | '.join(pct(x, n) for x in X[d])
        print(f'| {d} | {n} | {pct(n, tot)} | {"/".join(pct(x, n) for x in ex)} | {cc} | {aa} | {sub[1]:.0f} / {sub[2]:.0f} | {xs} |')
    print('\n## Observed type given expected (all depths >= 1)')
    for e in range(3):
        v = [sum(nodes[d][e][o] for d in range(1, len(nodes))) for o in range(3)]
        print(f'expected {T[e]}: observed PV/CUT/ALL ' + ' / '.join(pct(x, sum(v)) for x in v) + f'  (n={sum(v)})')
    print('\n## Sub-search costs (inclusive subtree nodes; nested, so shares overlap and do not sum)')
    for i, c in enumerate(M['cost_names']):
        n, s = M['cost'][i]
        print(f'{c:8} calls {n:>10} nodes {s:>11} {pct(s, tot):>7}  avg {s / n if n else 0:.0f}')
    print('\nre-search cost by parent depth (lmr_re / pvs_re share of all nodes):')
    cbd = M['cost_by_depth']; names = M['cost_names']
    li = names.index('lmr_re'); pi = names.index('pvs_re'); fi = names.index('first')
    for d in range(1, a.maxd + 1):
        f = cbd[d][fi]; l = cbd[d][li]; p = cbd[d][pi]
        if f[0]:
            sub = sum(M['subtree'][d])
            ov = [cbd[d][names.index(k)][1] for k in ('lmr_re', 'pvs_re', 'nmp', 'probcut', 'se')]
            print(f'  d{d}: of the work under depth-{d} nodes: lmr_re {pct(ov[0], sub)}, pvs_re {pct(ov[1], sub)}, nmp {pct(ov[2], sub)}, probcut {pct(ov[3], sub)}, se {pct(ov[4], sub)}')
            print(f'  d{d}: first {f[0]} ({pct(f[1], tot)}), lmr_re {l[0]} = {pct(l[0], f[0])} of moves ({pct(l[1], tot)} nodes), pvs_re {p[0]} ({pct(p[1], tot)})')
    print('\n## Pruning rules: fire rate (fired / eligible) by depth and expected type; eligible counts in ()')
    R = M['rule']
    for ri, rn in enumerate(M['rule_names']):
        line = []
        for d in range(1, a.maxd + 1):
            cells = []
            for e in (1, 2):
                el = sum(R[d][ri][e]); fi_ = R[d][ri][e][1]
                cells.append(f'{100 * fi_ / el:.0f}%({el})' if el else '-')
            if any(c != '-' for c in cells):
                line.append(f'd{d} {cells[0]}|{cells[1]}')
        print(f'{rn:8} (CUT|ALL): ' + '  '.join(line))
    print('\n## Fail-low move loops: moves searched / pruned per node')
    for d in range(1, a.maxd + 1):
        c, s, p = M['loop_all'][d]
        if c:
            print(f'  d{d}: nodes {c}, searched {s / c:.1f}, pruned {p / c:.1f}')
    print('\n## Cutoffs: first-move rate, mean index, by depth and expected type (PV|CUT|ALL)')
    CI = M['cut_idx']
    for d in range(1, a.maxd + 1):
        cells = []
        for e in range(3):
            v = CI[d][e]; n = sum(v)
            cells.append(f'{pct(v[0], n)} m{sum(i * x for i, x in enumerate(v)) / n:.2f} n{n}' if n else '-')
        print(f'  d{d}: ' + ' | '.join(cells))
    print('\n## Children by searched-move index: share of child subtree nodes (all depths), and mean r')
    CIdx = M['child_idx']; CR = M['child_r']
    idx_n = [sum(CIdx[d][i][0] for d in range(len(CIdx))) for i in range(len(CIdx[0]))]
    idx_s = [sum(CIdx[d][i][1] for d in range(len(CIdx))) for i in range(len(CIdx[0]))]
    S = sum(idx_s)
    groups = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 13), (13, 21), (21, 48)]
    for lo, hi in groups:
        print(f'  idx {lo}-{hi - 1}: children {sum(idx_n[lo:hi])} subtree {pct(sum(idx_s[lo:hi]), S)}')
    r_n = [sum(CR[d][r][0] for d in range(len(CR))) for r in range(len(CR[0]))]
    r_s = [sum(CR[d][r][1] for d in range(len(CR))) for r in range(len(CR[0]))]
    print('  by LMR r: ' + ', '.join(f'r{r}: {pct(r_n[r], sum(r_n))} of children, {pct(r_s[r], S)} of nodes' for r in range(len(r_n)) if r_n[r]))
    print('  late (idx>=3) children per depth: share reduced r>=1 is not split by idx; subtree share by depth:')
    for d in range(1, a.maxd + 1):
        late = sum(CIdx[d][i][1] for i in range(3, len(CIdx[d]))); allc = sum(CIdx[d][i][1] for i in range(len(CIdx[d])))
        r0 = CR[d][0][0]; rn = sum(CR[d][r][0] for r in range(len(CR[d])))
        if allc:
            print(f'    d{d}: idx>=3 subtree {pct(late, allc)}; children with r=0: {pct(r0, rn)}; mean r {sum(r * CR[d][r][0] for r in range(len(CR[d]))) / rn:.2f}')
    print('\n## TT by depth: hit rate, cutoff rate (of probes); TT move first-move cutoff rate at loop nodes')
    for d in range(0, a.maxd + 1):
        p, h, c = M['tt'][d]; tm = M['tt_move'][d]
        if p:
            print(f'  d{d}: probes {p} hit {pct(h, p)} cut {pct(c, p)}; loop nodes with TT move {tm[0]}, TT move cut {pct(tm[1], tm[0])}')
    print('\n## Iterations and aspiration')
    fails = [it[2] for r in rows for it in r['nodemap']['iters']]
    print(f'  aspiration re-searches per completed iteration: {st.mean(fails):.3f}')
    print('\n## Depth at node budgets (50k / 200k / 1M), EBF (log-nodes slope past 10k), mean final seldepth, median nodes to depth 10/12/14/16')
    print('| engine | depth 50k/200k/1M | EBF median | seldepth | d10 | d12 | d14 | d16 |')
    ebf_table('rustfish', rows)
    for p in a.peer:
        n, path = p.split('=')
        ebf_table(n, load(path))


if __name__ == '__main__':
    main()
