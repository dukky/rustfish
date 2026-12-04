#!/usr/bin/env python3
"""Summarise a diagpc dump: an.py <file.diag> [more.diag ...] (summed)."""
import json, sys

DB, NT, XR, RB, ST, PK = 12, 4, 12, 6, 5, 10
DL = ["d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9-10", "d11-13", "d14+"]
NTL = ["PV", "CUT", "ALL", "SEV"]
XL = ["tt", "razor", "rfp", "nmp", "probcut", "multicut", "fh0", "fhlate", "faillow", "exact", "other", "qs"]
ML = ["nmp", "pc_qs", "pc_search", "se_verify", "first_move", "lmr_reduced", "lmr_research", "late_unreduced", "pvs_research", "VERIFY(diag)"]
PL = ["lmp", "futility", "see_quiet", "see_capture", "razor", "rfp", "nmp", "probcut", "lmr(fail-low)", "-"]
SL = ["tt", "goodcap", "prioquiet", "quiet", "badcap"]

c = None
for f in sys.argv[1:]:
    d = json.load(open(f))
    if c is None:
        c = d
    else:
        for k in c:
            c[k] = [a + b for a, b in zip(c[k], d[k])]

node = c["node"]; qs = c["qs"]
neg = sum(node)
handoff = sum(node[0 * NT + t] for t in range(NT))
qn = qs[0]
total = neg + qn
verify = c["sub"][9]
print(f"total counted nodes {total/1e6:.2f}M (incl. diag verification {verify/1e6:.2f}M)")
print(f"  negamax d>=1 {100*(neg-handoff)/total:.1f}%  depth-0 handoffs {100*handoff/total:.1f}%  qsearch {100*qn/total:.1f}%")
print(f"  qsearch: tt-exact {100*qs[1]/qn:.1f}%  stand-pat cut {100*qs[2]/qn:.1f}%  moves/qnode {qs[3]/qn:.2f}  move-cut {100*qs[4]/max(qs[3],1):.1f}% of moves")
print("\n== negamax nodes by depth bucket (% of negamax d>=1), and node-type split")
for i in range(1, DB):
    n = sum(node[i * NT + t] for t in range(NT))
    if n == 0:
        continue
    print(f"{DL[i]:7s} {100*n/(neg-handoff):5.1f}%   " + "  ".join(f"{NTL[t]} {100*node[i*NT+t]/n:4.1f}%" for t in range(NT)))
ex = c["exit"]
print("\n== exits (% of nodes of that type and depth)")
for t in range(NT):
    print(f"-- {NTL[t]}")
    print("        " + "".join(f"{x:>8s}" for x in XL[:11]))
    for i in range(1, DB):
        n = node[i * NT + t]
        if n < 1000:
            continue
        print(f"{DL[i]:7s} " + "".join(f"{100*ex[(i*NT+t)*XR+r]/n:8.1f}" for r in range(11)) + f"   n={n}")
print("\n== inclusive subtree node shares (% of total counted)")
for m in range(10):
    print(f"  {ML[m]:16s} {100*c['sub'][m]/total:5.1f}%")
nmp, pc, se = c["nmp"], c["pc"], c["se"]
print("\n== NMP tries / cut%;  ProbCut nodes, moves, qs-pass, cuts;  SE tries, singular%, multicut%, negext%")
for i in range(1, DB):
    s = ""
    if nmp[i*2]:
        s += f"NMP {nmp[i*2]:8d} {100*nmp[i*2+1]/nmp[i*2]:5.1f}%  "
    if pc[i*4]:
        s += f"PC {pc[i*4]:7d} mv {pc[i*4+1]:7d} qs {pc[i*4+2]:7d} cut {pc[i*4+3]:7d} ({100*pc[i*4+3]/pc[i*4]:4.1f}% of nodes, {100*pc[i*4+3]/max(pc[i*4+2],1):4.1f}% of qs-pass)  "
    if se[i*4]:
        s += f"SE {se[i*4]:6d} sing {100*se[i*4+1]/se[i*4]:4.1f}% mc {100*se[i*4+2]/se[i*4]:4.1f}% neg {100*se[i*4+3]/se[i*4]:4.1f}%"
    if s:
        print(f"{DL[i]:7s} {s}")
lm = c["lmr"]
print("\n== late moves (idx>0) by reduction r: searched, re-search%, re-search-confirmed% (of re-searched), cut% ; per node type")
for t in range(3):
    print(f"-- {NTL[t]}")
    for i in range(1, DB):
        row = []
        for r in range(RB):
            b = ((i * 3 + t) * RB + r) * 4
            n = lm[b]
            if n < 200:
                row.append(" " * 30)
                continue
            row.append(f"r{r}:{n:8d} {100*lm[b+1]/n:4.1f} {100*lm[b+2]/max(lm[b+1],1):5.1f} {100*lm[b+3]/n:4.1f}")
        print(f"{DL[i]:7s} " + " | ".join(row))
pr = c["pr"]
print("\n== prunes: count, sampled, error% (pruned move/node would have changed the bound), big-error%")
for k in range(9):
    print(f"-- {PL[k]}")
    for i in range(DB):
        b = (k * DB + i) * 4
        if pr[b] == 0:
            continue
        smp = pr[b+1]
        er = f"{100*pr[b+2]/smp:5.2f}% big {100*pr[b+3]/smp:5.2f}%" if smp else "-"
        print(f"   {DL[i]:7s} n={pr[b]:9d} sampled={smp:7d} err={er}")
stg = c["stg"]
print("\n== searched late moves (idx>0) by stage: count, cut%, subtree nodes share of total, nodes per cut")
for i in range(1, DB):
    parts = []
    for s in range(ST):
        b = (i * ST + s) * 3
        n = stg[b]
        if n < 100:
            continue
        parts.append(f"{SL[s]} {n} cut {100*stg[b+1]/n:4.1f}% sub {100*stg[b+2]/total:4.1f}% npc {stg[b+2]/max(stg[b+1],1):6.0f}")
    print(f"{DL[i]:7s} " + " | ".join(parts))
mv = c["mv"]
print("\n== moves searched per move-loop node (excl. pruned)")
for i in range(1, DB):
    print(f"{DL[i]:7s} " + "  ".join(f"{NTL[t]} {mv[(i*3+t)*2+1]/max(mv[(i*3+t)*2],1):5.2f}" for t in range(3)))
fl = c["fl"]
print("\n== ALL fail-low nodes: mean (static eval - result)")
for i in range(1, DB):
    if fl[i*2]:
        print(f"{DL[i]:7s} n={fl[i*2]} mean {fl[i*2+1]/fl[i*2]:6.1f}")
