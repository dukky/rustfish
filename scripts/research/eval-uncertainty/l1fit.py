import struct, sys, math
dumpp, n, ntr, H1, H2 = sys.argv[1], *map(int, sys.argv[2:6])
W = 5 + H1 + H2; dump = open(dumpp, 'rb').read()
rows = [struct.unpack_from('<%df' % W, dump, i*W*4) for i in range(n)]
se = sum(r[0]*r[1] for r in rows[:ntr] if abs(r[0]) < 1000); ee = sum(r[1]*r[1] for r in rows[:ntr] if abs(r[0]) < 1000); c = se/ee
sq = lambda z: min(max(z, 0.0), 1.0)**2
X = lambda r: [sq(z) for z in r[5:5+H1]] + [min(max(z, -4.0), 4.0) for z in r[5:5+H1]] + [1.0]
near = lambda r: abs(c*r[1]) < 150
tr = [r for r in rows[:ntr] if near(r)]; te = [r for r in rows[ntr:] if near(r)]
d = 2*H1 + 1; lam = 1.0
A = [[0.0]*d for _ in range(d)]; b = [0.0]*d
for r in tr:
    x = X(r); y = min(abs(r[0] - c*r[1]), 600)
    for i in range(d):
        b[i] += x[i]*y; Ai = A[i]; xi = x[i]
        for j in range(i, d): Ai[j] += xi*x[j]
for i in range(d):
    for j in range(i): A[i][j] = A[j][i]
    if i < d-1: A[i][i] += lam
M = [A[i] + [b[i]] for i in range(d)]
for j in range(d):
    p = max(range(j, d), key=lambda i: abs(M[i][j])); M[j], M[p] = M[p], M[j]
    for i in range(j+1, d):
        f = M[i][j]/M[j][j]
        if f: M[i] = [u - f*v for u, v in zip(M[i], M[j])]
w = [0.0]*d
for j in reversed(range(d)): w[j] = (M[j][d] - sum(M[j][k]*w[k] for k in range(j+1, d)))/M[j][j]
def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); rr = [0.0]*len(v)
    for k, i in enumerate(o): rr[i] = k
    return rr
def pear(a, bb):
    ma, mb = sum(a)/len(a), sum(bb)/len(bb); s = sum((x-ma)*(y-mb) for x, y in zip(a, bb))
    return s/math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in bb))
p = [sum(a*bb for a, bb in zip(X(r), w)) for r in te]; y = [min(abs(r[0]-c*r[1]), 600) for r in te]
print(f"c {c:.4f} train {len(tr)} test {len(te)} Spearman {pear(rank(p), rank(y)):+.3f} mean u {sum(p)/len(p):.1f} sd {math.sqrt(sum((v-sum(p)/len(p))**2 for v in p)/len(p)):.1f} mean y {sum(y)/len(y):.1f}")
o = sorted(range(len(p)), key=lambda i: p[i]); q = len(o)//5
for k in range(5):
    s_ = o[k*q:(k+1)*q]; print(f"  quintile {k+1}: u {sum(p[i] for i in s_)/q:.0f} err {sum(y[i] for i in s_)/q:.0f}")
sp = sorted(p); print("u p5/p50/p95", [round(sp[int(len(sp)*f)], 1) for f in (0.05, 0.5, 0.95)])
print("W_SQ", [round(v, 3) for v in w[:H1]]); print("W_LIN", [round(v, 3) for v in w[H1:2*H1]]); print("B", round(w[-1], 3))
