#!/usr/bin/env python3
"""NMP (by (se-beta)/50) and razor (by (alpha-se-margin)/25) margin buckets. anmb.py <file.diag>"""
import json, sys
mb = json.load(open(sys.argv[1]))["mb"]
KN = ["NMP slack=(se-beta), 50cp buckets", "razor slack=(alpha-se-margin), 25cp buckets"]
DK = ["d1-2", "d3-5", "d6+"]
for kind in range(2):
    print("==", KN[kind], ": tries, cut% (nmp), sampled, err%")
    for k in range(3):
        for t in range(2):
            row = []
            for b in range(8):
                i = (((kind * 3 + k) * 2 + t) * 8 + b) * 4
                n = mb[i]
                if n < 200:
                    continue
                cut = f" cut {100*mb[i+1]/n:4.1f}%" if kind == 0 else ""
                err = f" err {100*mb[i+3]/mb[i+2]:5.2f}% of {mb[i+2]}" if mb[i+2] else ""
                row.append(f"b{b}: {n}{cut}{err}")
            if row:
                print(f"  {DK[k]} {['CUT','ALL'][t]} | " + " | ".join(row))
