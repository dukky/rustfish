import struct, sys, math, random
# usage: analyse.py val.bin dump.f32 n ntr h1 h2
valp, dumpp, n, ntr, H1, H2 = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:7])
VAL = [100, 320, 330, 500, 950, 0]
PH = [0, 1, 1, 2, 4, 0]
KN = [(1,2),(2,1),(-1,2),(-2,1),(1,-2),(2,-1),(-1,-2),(-2,-1)]
KG = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]
DIAG, ORTH = KG[4:], KG[:4]
def feats(r):
    occ = int.from_bytes(r[:8], 'little'); bd = {}
    k = 0
    while occ:
        sq = (occ & -occ).bit_length() - 1; occ &= occ - 1
        p = (r[8 + k // 2] >> (4 * (k & 1))) & 15; k += 1
        bd[sq] = p  # sq 0 = a8; row = sq>>3 (0 = rank 8), col = sq&7
    stm = 1 if r[27] == 1 else 0  # 1 = black to move
    att = [[0]*64, [0]*64]; minatt = [[99]*64, [99]*64]; mob = [0, 0]
    for sq, p in bd.items():
        c, t = p >> 3, p & 7; row, col = sq >> 3, sq & 7
        tg = []
        if t == 0:
            dr = -1 if c else 1
            for dc in (-1, 1):
                rr, cc = row + dr, col + dc
                if 0 <= rr < 8 and 0 <= cc < 8: tg.append(rr*8+cc)
        elif t in (1, 5):
            for dr, dc in (KN if t == 1 else KG):
                rr, cc = row + dr, col + dc
                if 0 <= rr < 8 and 0 <= cc < 8: tg.append(rr*8+cc)
        else:
            dirs = DIAG if t == 2 else ORTH if t == 3 else KG
            for dr, dc in dirs:
                rr, cc = row + dr, col + dc
                while 0 <= rr < 8 and 0 <= cc < 8:
                    tg.append(rr*8+cc)
                    if rr*8+cc in bd: break
                    rr += dr; cc += dc
        for s in tg:
            att[c][s] += 1
            if VAL[t] < minatt[c][s] or minatt[c][s] == 99: minatt[c][s] = min(minatt[c][s], VAL[t] if t != 5 else 2000)
            if t != 0 and (s not in bd or (bd[s] >> 3) != c): mob[c] += 1
    mat = [0, 0]; cnt = [[0]*6, [0]*6]; enp = [0, 0]; kzone = [0, 0]; incheck = 0; tension = 0; shield = [0, 0]
    for sq, p in bd.items():
        c, t = p >> 3, p & 7
        mat[c] += VAL[t]; cnt[c][t] += 1
        if t != 5 and att[1-c][sq] and (minatt[1-c][sq] < VAL[t] or not att[c][sq]): enp[c] += 1
        if t == 5:
            if att[1-c][sq] and c == stm: incheck = 1
            row, col = sq >> 3, sq & 7
            for dr, dc in KG:
                rr, cc = row + dr, col + dc
                if 0 <= rr < 8 and 0 <= cc < 8:
                    kzone[c] += att[1-c][rr*8+cc]
                    q = bd.get(rr*8+cc)
                    if q is not None and q == (c << 3) and (rr - row) == (-1 if c else 1): shield[c] += 1
        if t == 0 and att[1-c][sq] and any(bd.get(s) == ((1-c) << 3) for s in [sq] if att[c][sq] or True): pass
    for sq, p in bd.items():
        if p & 7 == 0:
            c = p >> 3; row, col = sq >> 3, sq & 7; dr = -1 if c else 1
            for dc in (-1, 1):
                rr, cc = row + dr, col + dc
                if 0 <= rr < 8 and 0 <= cc < 8 and bd.get(rr*8+cc) is not None and (bd[rr*8+cc] >> 3) != c: tension += 1
    us, th = stm, 1 - stm
    phase = sum(PH[t]*(cnt[0][t]+cnt[1][t]) for t in range(6))
    return dict(phase=phase, pieces=len(bd), pawns=cnt[0][0]+cnt[1][0], matimb=mat[us]-mat[th],
                enp_us=enp[us], enp_th=enp[th], kz_us=kzone[us], kz_th=kzone[th], sh_us=shield[us], sh_th=shield[th],
                mob_us=mob[us], mob_th=mob[th], check=incheck, tension=tension, queens=cnt[0][4]+cnt[1][4])
# records, filtered as uncdump does
raw = open(valp, 'rb').read(n * 2 * 32)
recs = []
for i in range(0, len(raw), 32):
    r = raw[i:i+32]
    if abs(struct.unpack_from('<h', r, 24)[0]) < 3000: recs.append(r)
    if len(recs) == n: break
W = 5 + H1 + H2
dump = open(dumpp, 'rb').read()
rows = [struct.unpack_from('<%df' % W, dump, i * W * 4) for i in range(n)]
se = sum(r[0]*r[1] for r in rows[:ntr] if abs(r[0]) < 1000); ee = sum(r[1]*r[1] for r in rows[:ntr] if abs(r[0]) < 1000)
c = se / ee
sig = lambda v: 1 / (1 + math.exp(-v / 400))
T = [abs(sig(r[0]) - sig(c*r[1])) for r in rows]
CP = [min(abs(r[0] - c*r[1]), 600) for r in rows]
need = list(range(40000)) + list(range(ntr, ntr + 40000))
need = [i for i in need if abs(c*rows[i][1]) < 150] if False else need
F = {i: feats(recs[i]) for i in need}
names = list(F[0].keys())
def basic(i):
    f = F[i]; e = c*rows[i][1]
    return [abs(e), e*e/1000, abs(f['matimb'] - e)] + [float(f[k]) for k in names]
def sq(z): z = min(max(z, 0), 1); return z*z
def acts(i):
    return [sq(z) for z in rows[i][5:]] + list(rows[i][5:])
def ridge(X, y, lam=1e-3):
    d = len(X[0]) + 1; Xa = [x + [1.0] for x in X]
    mu = [sum(x[j] for x in Xa) / len(Xa) for j in range(d)]
    sd = [max(1e-9, math.sqrt(sum((x[j]-mu[j])**2 for x in Xa) / len(Xa))) for j in range(d)]
    sd[-1] = 1; mu[-1] = 0
    Z = [[(x[j]-mu[j])/sd[j] for j in range(d)] for x in Xa]
    A = [[0.0]*d for _ in range(d)]; b = [0.0]*d
    for z, t in zip(Z, y):
        for j in range(d):
            zj = z[j]; b[j] += zj*t; Aj = A[j]
            for k in range(j, d): Aj[k] += zj*z[k]
    for j in range(d):
        for k in range(j): A[j][k] = A[k][j]
        if j < d-1: A[j][j] += lam*len(Z)
    # gaussian elimination
    M = [A[j] + [b[j]] for j in range(d)]
    for j in range(d):
        piv = max(range(j, d), key=lambda i: abs(M[i][j])); M[j], M[piv] = M[piv], M[j]
        for i in range(j+1, d):
            f = M[i][j] / M[j][j]
            if f: M[i] = [a - f*bb for a, bb in zip(M[i], M[j])]
    w = [0.0]*d
    for j in reversed(range(d)): w[j] = (M[j][d] - sum(M[j][k]*w[k] for k in range(j+1, d))) / M[j][j]
    return lambda x: sum(wi*(xi-mi)/si for wi, xi, mi, si in zip(w, x + [1.0], mu, sd))
def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0]*len(v); i = 0
    while i < len(o):
        j = i
        while j+1 < len(o) and v[o[j+1]] == v[o[i]]: j += 1
        for k in range(i, j+1): r[o[k]] = (i+j)/2
        i = j+1
    return r
def pear(a, b):
    ma, mb = sum(a)/len(a), sum(b)/len(b)
    sab = sum((x-ma)*(y-mb) for x, y in zip(a, b)); return sab / math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
def r2(p, y):
    my = sum(y)/len(y); return 1 - sum((a-b)**2 for a, b in zip(p, y)) / sum((b-my)**2 for b in y)
def auc(p, lab):
    rk = rank(p); npos = sum(lab); nneg = len(lab)-npos
    return (sum(r for r, l in zip(rk, lab) if l) - npos*(npos-1)/2) / (npos*nneg)

near = lambda i: abs(c*rows[i][1]) < 150
tr2 = [i for i in range(40000) if near(i)]; te2 = [i for i in range(ntr, ntr+40000) if near(i)]
def ef(i):
    f = F[i]; return [min(abs(c*rows[i][1]), 150.0), f['enp_us'] + f['enp_th'], f['tension'], f['mob_us'] + f['mob_th']]
CPte = [CP[i] for i in te2]; rC = rank(CPte); Tte = [T[i] for i in te2]; rT = rank(Tte)
# plain least squares (unstandardised) so the coefficients are usable in the engine
X = [ef(i) + [1.0] for i in tr2]; y = [CP[i] for i in tr2]; d = 5
A = [[sum(x[a]*x[b] for x in X) for b in range(d)] for a in range(d)]; bb = [sum(x[a]*t for x, t in zip(X, y)) for a in range(d)]
M = [A[j] + [bb[j]] for j in range(d)]
for j in range(d):
    for i in range(j+1, d):
        f = M[i][j] / M[j][j]; M[i] = [p - f*q for p, q in zip(M[i], M[j])]
w = [0.0]*d
for j in reversed(range(d)): w[j] = (M[j][d] - sum(M[j][k]*w[k] for k in range(j+1, d))) / M[j][j]
print("coef |e|, enp, tension, mob, const:", [round(v, 3) for v in w])
p = [sum(a*b for a, b in zip(ef(i) + [1.0], w)) for i in te2]
print(f"engine-feature u NEAR: Spearman cp {pear(rank(p), rC):+.3f} t {pear(rank(p), rT):+.3f} AUC>100 {auc(p, [v > 100 for v in CPte]):.3f}")
o = sorted(range(len(p)), key=lambda i: p[i]); q = len(o)//5
for k in range(5):
    seg = o[k*q:(k+1)*q]; print(f"  quintile {k+1}: mean u {sum(p[i] for i in seg)/q:.0f} mean err {sum(CPte[i] for i in seg)/q:.0f}cp P(>100) {sum(CPte[i] > 100 for i in seg)/q:.3f}")
# signed: overestimate of eval vs search (relevant for RFP: eval too optimistic)
sg = [c*rows[i][1] - rows[i][0] for i in te2]
for k in range(5):
    seg = o[k*q:(k+1)*q]; print(f"  quintile {k+1}: P(eval - score > 100) {sum(sg[i] > 100 for i in seg)/q:.3f}")
