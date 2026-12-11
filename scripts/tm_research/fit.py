#!/usr/bin/env python3
"""Learned-TM kill test: out-of-fold logistic models vs the current stop rule at matched node use.
usage: fit.py data.jsonl..."""
import json, math, random, sys
STAB = [150, 120, 100, 85, 70]; DROP_M, DROP_P = 40, 125; NB, NS = 175, 75
C = 400 / math.log(10)
def es(cp): return 1 / (1 + math.exp(-cp / C))

def load(paths):
    P = []
    for path in paths:
        for l in open(path):
            d = json.loads(l)
            if not d["it"]: continue
            fen = d["fen"]; T = d["T"]; it = d["it"]; final = it[-1]["bm"]
            ch = d["child"]
            if ch and any(v is None for v in ch.values()): continue
            ref = max(es(v) for v in ch.values()) if ch else None
            def loss(m, ch=ch, ref=ref):
                if not ch: return 0.0
                return ref - es(ch[m]) if m in ch else None
            npm = sum({'n': 3, 'b': 3, 'r': 5, 'q': 9}.get(c.lower(), 0) for c in fen.split()[0])
            P.append(dict(T=T, it=it, final=final, loss=loss, npm=npm, ch=ch))
    return P

def feats(pos, k):
    it = pos["it"]; r = it[k]; T = pos["T"]
    clip = lambda x, a: max(-a, min(a, x))
    sc = clip(r["score"], 1000) / 100
    prev = it[k - 1]["score"] if k > 0 else r["score"]
    prev2 = it[k - 2]["score"] if k > 1 else prev
    changes = sum(1 for j in range(1, k + 1) if it[j]["bm"] != it[j - 1]["bm"])
    late = sum(1 for j in range(max(1, k - 1), k + 1) if it[j]["bm"] != it[j - 1]["bm"])
    st = r["static"]; st = r["score"] if st == 99999 else st
    ratio = r["nodes"] / max(1, it[k - 1]["nodes"]) if k > 0 else 2.0
    return [
        math.log2(r["nodes"] / T), r["d"] / 10, changes / 3, late, min(r["stable"], 8) / 4,
        sc, abs(sc), clip(r["score"] - prev, 300) / 100, abs(clip(r["score"] - prev, 300)) / 100,
        clip(r["score"] - prev2, 300) / 100, r["frac"] / 1000, (r["frac"] / 1000) ** 2,
        min(r["fl"], 3), min(r["fh"], 3), clip(st - r["score"], 500) / 100, abs(clip(st - r["score"], 500)) / 100,
        pos["npm"] / 62, math.log(max(2, r["nroot"])), math.log2(min(ratio, 8)),
        r["frac2"] / 1000, (r["frac"] - r["frac2"]) / 1000,
    ]
NAMES = ["log2(nodes/T)", "depth", "changes", "changes_last2", "stable", "score", "|score|", "dscore1", "|dscore1|",
         "dscore2", "frac", "frac^2", "faillows", "failhighs", "static-score", "|static-score|", "phase_npm", "log nroot", "log2 iter ratio", "frac2", "frac-frac2"]

def rows(P, lo):
    """Decision points: iterations with nodes in [T/16, 3T]."""
    X, Y, W, idx = [], [], [], []
    for pi, pos in enumerate(P):
        for k, r in enumerate(pos["it"]):
            if r["nodes"] < pos["T"] * lo or r["nodes"] > 3 * pos["T"]: continue
            L = pos["loss"](r["bm"])
            if L is None: continue
            Ln = pos["loss"](pos["it"][k + 1]["bm"]) if k + 1 < len(pos["it"]) else L
            X.append(feats(pos, k)); Y.append((1.0 if r["bm"] != pos["final"] else 0.0, L, max(0.0, L - (Ln or 0.0)))); idx.append((pi, k))
    return X, Y, idx

def fit_logit(X, y, l2=1e-3, iters=300):
    n, m = len(X), len(X[0])
    mu = [sum(x[j] for x in X) / n for j in range(m)]
    sd = [max(1e-6, math.sqrt(sum((x[j] - mu[j]) ** 2 for x in X) / n)) for j in range(m)]
    Z = [[(x[j] - mu[j]) / sd[j] for j in range(m)] for x in X]
    w = [0.0] * (m + 1); p0 = min(0.99, max(1e-4, sum(y) / n)); w[m] = math.log(p0 / (1 - p0))
    lr = 0.5
    for _ in range(iters):  # full-batch gradient descent with simple Adam
        g = [0.0] * (m + 1)
        for z, t in zip(Z, y):
            s = w[m] + sum(a * b for a, b in zip(w, z)); p = 1 / (1 + math.exp(-max(-30, min(30, s))))
            e = p - t
            for j in range(m): g[j] += e * z[j]
            g[m] += e
        for j in range(m): g[j] = g[j] / n + l2 * w[j]
        g[m] /= n
        for j in range(m + 1): w[j] -= lr * g[j]
    def pred(x):
        z = [(x[j] - mu[j]) / sd[j] for j in range(m)]
        s = w[m] + sum(a * b for a, b in zip(w, z)); return 1 / (1 + math.exp(-max(-30, min(30, s))))
    return pred, w, mu, sd

def rule_stop(pos, alpha, mod=None, pi=None):
    """Current stop rule with soft target alpha*T: returns (best move, nodes used).
    mod: optional (pred dict, gamma, mean logit): target *= exp(gamma * (logit - mean))."""
    T = pos["T"] * alpha; it = pos["it"]; hard = 3 * T
    for k, r in enumerate(it):
        if r["nodes"] > hard:
            return (it[k - 1]["bm"], hard) if k > 0 else (r["bm"], r["nodes"])
        prev = it[k - 1]["score"] if k > 0 else -10 ** 9
        t = T * STAB[min(r["stable"], 4)] / 100
        if r["d"] >= 4 and r["score"] < prev - DROP_M: t = t * DROP_P / 100
        if r["d"] >= 8: t = t * max(0, NB - r["frac"] // 10) * NS / 100 / 100
        if mod is not None and (pi, k) in mod[0]:
            q = min(1 - 1e-6, max(1e-6, mod[0][(pi, k)])); t = t * math.exp(mod[1] * (math.log(q / (1 - q)) - mod[2]))
        if r["nodes"] >= t: return r["bm"], r["nodes"]
    return it[-1]["bm"], it[-1]["nodes"]

EXP = 1.0
def model_stop(pos, pi, lam, pred_of, lo):
    T = pos["T"]; it = pos["it"]; hard = 3 * T
    for k, r in enumerate(it):
        if r["nodes"] > hard:
            return (it[k - 1]["bm"], hard) if k > 0 else (r["bm"], r["nodes"])
        if r["nodes"] < T * lo: continue
        if pred_of[(pi, k)] <= lam * (r["nodes"] / T) ** EXP: return r["bm"], r["nodes"]
    return it[-1]["bm"], it[-1]["nodes"]

def table(P, fn, grid):
    """Per position, per grid value: (cost/T, loss, wrong)."""
    out = []
    for pi, pos in enumerate(P):
        row = []
        for g in grid:
            m, n = fn(pos, pi, g); L = pos["loss"](m)
            row.append((n / pos["T"], L if L is not None else 0.0, float(m != pos["final"])))
        out.append(row)
    return out

def curve(tab, sel):
    G = len(tab[0]); out = []
    for g in range(G):
        c = l = w = 0.0
        for pi in sel:
            a, b, x = tab[pi][g]; c += a; l += b; w += x
        out.append((c / len(sel), l / len(sel), w / len(sel)))
    return out

def interp(cur, cost):
    cur = sorted(cur)
    for (c0, l0, w0), (c1, l1, w1) in zip(cur, cur[1:]):
        if c0 <= cost <= c1:
            f = (cost - c0) / (c1 - c0) if c1 > c0 else 0; return l0 + f * (l1 - l0), w0 + f * (w1 - w0)
    return None

def main():
    random.seed(7)
    QUICK = "--quick" in sys.argv; P = load([a for a in sys.argv[1:] if not a.startswith("--")]); LO = 1 / 16
    nch = sum(1 for p in P if p["ch"])
    print(f"positions {len(P)}, with a best-move change after T/16: {nch}")
    X, Y, idx = rows(P, LO)
    print(f"decision rows {len(X)}, changed {sum(y[0] for y in Y):.0f}, mean loss {sum(y[1] for y in Y)/len(Y):.5f}")
    K = 5; fold = [random.randrange(K) for _ in P]
    pred_p, pred_l, pred_g = {}, {}, {}
    for f in range(K):
        tr = [i for i, (pi, k) in enumerate(idx) if fold[pi] != f]
        te = [i for i, (pi, k) in enumerate(idx) if fold[pi] == f]
        pp, *_ = fit_logit([X[i] for i in tr], [Y[i][0] for i in tr])
        pl, *_ = fit_logit([X[i] for i in tr], [min(1.0, Y[i][1] * 10) for i in tr])  # soft target, loss*10
        pg, *_ = fit_logit([X[i] for i in tr], [min(1.0, Y[i][2] * 10) for i in tr])  # VOC: gain of one more iteration
        for i in te: pred_p[idx[i]] = pp(X[i]); pred_l[idx[i]] = pl(X[i]) / 10; pred_g[idx[i]] = pg(X[i]) / 10
    # full-data fit for coefficients
    _, wp, *_ = fit_logit(X, [y[0] for y in Y]); _, wl, *_ = fit_logit(X, [min(1.0, y[1] * 10) for y in Y])
    print("standardized coefficients (p_change, loss):")
    for nm, a, b in sorted(zip(NAMES, wp, wl), key=lambda t: -abs(t[2])): print(f"  {nm:18s} {a:+.3f} {b:+.3f}")
    # calibration / discrimination: AUC of p_change
    pos_s = [pred_p[idx[i]] for i in range(len(X)) if Y[i][0]]; neg_s = [pred_p[idx[i]] for i in range(len(X)) if not Y[i][0]]
    rs = random.sample(pos_s, min(2000, len(pos_s))); rn = random.sample(neg_s, min(4000, len(neg_s)))
    auc = sum((a > b) + 0.5 * (a == b) for a in rs for b in rn) / (len(rs) * len(rn))
    print(f"OOF AUC p_change {auc:.3f}")
    allp = list(range(len(P)))
    agrid = [0.3 + 0.05 * i for i in range(40)]
    rtab = table(P, lambda p, pi, a: rule_stop(p, a), agrid)
    rc = curve(rtab, allp)
    print("rule alpha=1: cost %.3f loss %.5f wrong %.3f" % rc[14])
    lgrid = [10 ** (-5 + 0.05 * i) for i in range(121)]
    boots = [[random.choice(allp) for _ in allp] for _ in range(10 if QUICK else 300)]
    for nm, pr in (("p_change", pred_p), ("exp_loss", pred_l), ("voc_gain", pred_g)):
        mtab = table(P, lambda p, pi, lam: model_stop(p, pi, lam, pr, LO), lgrid)
        mc = curve(mtab, allp)
        print(f"model {nm}: cost  loss_model  loss_rule  reduction  wrong_model  wrong_rule")
        for target in (0.5, 0.6, 0.8, 1.0, 1.2, 1.5):
            rl = interp(rc, target); ml = interp(mc, target)
            if rl and ml: print(f"   {target:.2f}  {ml[0]:.5f}  {rl[0]:.5f}  {100*(1-ml[0]/rl[0]):+.1f}%  {ml[1]:.3f}  {rl[1]:.3f}")
        global EXP
        for e in (0.0, 2.0):
            EXP = e; t2 = curve(table(P, lambda p, pi, lam: model_stop(p, pi, lam, pr, LO), lgrid), allp)
            print(f"   threshold exponent {e}: " + "  ".join(f"{c:.1f}:{100*(1-interp(t2,c)[0]/interp(rc,c)[0]):+.1f}%" for c in (0.6, 0.8, 1.0, 1.2) if interp(t2, c) and interp(rc, c)))
        EXP = 1.0
        vals = [math.log(min(1-1e-6, max(1e-6, v)) / (1 - min(1-1e-6, max(1e-6, v)))) for v in pr.values()]; mz = sum(vals) / len(vals)
        for gam in (0.25, 0.5, 1.0):
            htab = table(P, lambda p, pi, a: rule_stop(p, a, (pr, gam, mz), pi), agrid); hc = curve(htab, allp)
            line = "  ".join(f"{c:.1f}:{100*(1-interp(hc,c)[0]/interp(rc,c)[0]):+.1f}%" for c in (0.6, 0.8, 1.0, 1.2) if interp(hc, c) and interp(rc, c))
            hr = []
            for s_ in boots:
                a_ = interp(curve(rtab, s_), 1.0); b_ = interp(curve(htab, s_), 1.0)
                if a_ and b_: hr.append(1 - b_[0] / a_[0])
            hr.sort(); n = len(hr)
            print(f"   hybrid gamma {gam}: {line}   boot@1.0 median {100*hr[n//2]:+.1f}% 90% CI [{100*hr[int(.05*n)]:+.1f}, {100*hr[int(.95*n)]:+.1f}]")
        c1 = rc[14][0]; red = []
        for s_ in boots:
            rl = interp(curve(rtab, s_), c1); ml = interp(curve(mtab, s_), c1)
            if rl and ml and rl[0] > 0: red.append(1 - ml[0] / rl[0])
        red.sort(); n = len(red)
        if n: print(f"   bootstrap reduction at cost {c1:.3f}: median {100*red[n//2]:+.1f}%  90% CI [{100*red[int(.05*n)]:+.1f}%, {100*red[int(.95*n)]:+.1f}%]  n={n}")

if __name__ == "__main__":
    main()
