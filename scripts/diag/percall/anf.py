#!/usr/bin/env python3
"""Late reduced quiets: raise-alpha rate by feature bucket. anf.py <file.diag>"""
import json, sys
c = json.load(open(sys.argv[1]))
lf = c["lf"]
NF, NBK = 5, 6
FN = ["improving", "child-cutoffs-so-far", "opp-eval-swing(se+prev_se)", "parent-reduction(hindsight)", "tt-move kind x late"]
BN = [["no", "yes"], ["0", "1", "2", "3", "4", "5+"], ["<-60", "-60..-20", "-20..20", "20..60", ">60", "n/a"], ["0", "1", "2", "3", "4", "5+"],
      ["noTT idx<16", "noTT idx16+", "capTT idx<16", "capTT 16+", "quietTT <16", "quietTT 16+"]]
KL = ["d3-5", "d6-8", "d9+"]
for f in range(NF):
    print(f"== {FN[f]}: n, raised% (final score > alpha), reduced-search raised%")
    for k in range(3):
        for nt in range(2):
            row = []
            tot = [0, 0, 0]
            for b in range(NBK):
                i = (((k * 2 + nt) * NF + f) * NBK + b) * 3
                tot = [t + lf[i + j] for j, t in enumerate(tot)]
            base = 100 * tot[1] / max(tot[0], 1)
            for b in range(NBK):
                i = (((k * 2 + nt) * NF + f) * NBK + b) * 3
                n = lf[i]
                if n < 500 or b >= len(BN[f]):
                    continue
                row.append(f"{BN[f][b]}: {n} {100*lf[i+1]/n:.2f}% ({100*lf[i+2]/n:.2f})")
            print(f"  {KL[k]} {['CUT','ALL'][nt]} base {base:.2f}%  | " + " | ".join(row))
