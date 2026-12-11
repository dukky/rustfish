import json, collections, math, random
R = [json.loads(l) for l in open('res.jsonl')]
S = collections.defaultdict(dict)
for l in open('sfpairs.jsonl'):
    r = json.loads(l); S[r['fen']][r['move']] = r['score']
by = collections.defaultdict(dict)
for r in R: by[(r['arm'], r['mode'])][r['fen']] = r['move']
fens = [f for f in S if len(S[f]) == len(set(m for (a, md), d in by.items() for ff, m in d.items() if ff == f))]
print('scored positions', len(fens))
def reg(f, m): return max(S[f].values()) - S[f][m]
random.seed(1)
for mode in ('nodes', 'depth'):
    base = [min(reg(f, by[('base', mode)][f]), 300) for f in fens]
    for arm in ('base', 'unc512', 'unc1024', 'neg1024', 'dummy1024'):
        a = [min(reg(f, by[(arm, mode)][f]), 300) for f in fens]
        d = [x - y for x, y in zip(a, base)]; n = len(d); m = sum(d) / n
        se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)
        better = sum(x < -10 for x in d); worse = sum(x > 10 for x in d)
        print(f"{mode:5s} {arm:10s} mean regret {sum(a)/n:6.1f}cp  vs base {m:+5.1f} +- {se:4.1f}  better/worse(>10cp) {better}/{worse}")
