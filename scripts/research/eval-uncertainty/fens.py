import struct, sys, random
raw = open(sys.argv[1], 'rb').read(); out = []
random.seed(7)
idx = list(range(300000, len(raw)//32)); random.shuffle(idx)
for i in idx:
    r = raw[i*32:(i+1)*32]; s = struct.unpack_from('<h', r, 24)[0]
    if abs(s) >= 150: continue
    occ = int.from_bytes(r[:8], 'little'); n = bin(occ).count('1')
    if n < 20: continue
    bd = {}; k = 0
    while occ:
        sq = (occ & -occ).bit_length() - 1; occ &= occ - 1
        bd[sq] = (r[8 + k//2] >> (4*(k & 1))) & 15; k += 1
    rows = []
    for row in range(8):
        e = 0; t = ''
        for col in range(8):
            p = bd.get(row*8+col)
            if p is None: e += 1; continue
            if e: t += str(e); e = 0
            ch = 'pnbrqk'[p & 7]; t += ch if p >> 3 else ch.upper()
        if e: t += str(e)
        rows.append(t)
    out.append("/".join(reversed(rows)) + (' b' if r[27] == 1 else ' w') + ' - - 0 1')
    if len(out) == 400: break
print('\n'.join(out))
