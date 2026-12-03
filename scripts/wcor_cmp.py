# Tangent of H_s for the wind against central and one-sided differences,
# with WCOR on and off, at the points below and above WCOR1 = 21 m/s
# (wind speed of WW3's forcing at 01h or 02h, before the correction).
import sys, glob, os, struct
import numpy as np
O, h, wf, D = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
t0 = int(sys.argv[5]) if len(sys.argv) > 5 else 1
def recs(p):
    f = open(p, 'rb')
    while True:
        b = f.read(4)
        if not b: return
        n = struct.unpack('>i', b)[0]; d = f.read(n); f.read(4); yield d
it = recs(wf); next(it); W = {}
for t in it:
    d, s = struct.unpack('>ii', t[:8]); u = np.frombuffer(next(it), '>f4'); v = np.frombuffer(next(it), '>f4'); W[(d, s)] = np.hypot(u, v)
sea = np.fromfile(f'{D}/raw/sea_ij.u32', '<u4').astype(int)
tag = sorted(os.path.basename(f)[4:-4] for f in glob.glob(f'{O}/on/tl/dhs_*.f64'))[-1]
res = {}
for w in ['on', 'off']:
    rd = lambda d, n: np.fromfile(f'{O}/{w}/{d}/{n}_{tag}.f64')
    res[w] = rd('tl', 'dhs'), rd('p', 'hs'), rd('m', 'hs'), rd('tl', 'hs')
hs0 = res['on'][3]
U = np.zeros(hs0.size); U[sea] = np.maximum(W[(20190101, t0 * 10000)], W[(20190101, (t0 + 1) * 10000)])
ok = (hs0 > -999)
for w in ['on', 'off']:
    tl, hp, hm, hs = res[w]
    fc, fp, fm = (hp - hm) / (2 * h), (hp - hs) / h, (hs - hm) / h
    sc = np.abs(tl[ok]).max(); fl = 1e-6 * sc
    rc = np.abs(tl - fc) / np.maximum(np.abs(fc), fl)
    rs = np.minimum(np.abs(tl - fp), np.abs(tl - fm)) / np.maximum(np.abs(tl), fl)
    for lab, m in [('U < 21', ok & (U < 21)), ('U >= 21', ok & (U >= 21))]:
        k = m & (rc > 1e-4)
        print(f'WCOR {w} at {tag}, {lab}: {m.sum()} points; |TL - FD| / |FD| median {np.median(rc[m]):.2e}, p99 {np.percentile(rc[m], 99):.2e}, '
              f'above 1e-4 {k.sum()}; of these, one side within 1e-3: {(k & (rs < 1e-3)).sum()}, both sides off: {(k & (rs >= 1e-3)).sum()}')
tn, to = res['on'][0], res['off'][0]
hi = ok & (U >= 21); lo = ok & (U < 21)
d = np.abs(tn - to) / np.maximum(np.abs(to), 1e-6 * np.abs(to[ok]).max())
print(f'TL with WCOR on vs off: relative change median {np.median(d[hi]):.2e} at U >= 21, {np.median(d[lo]):.2e} at U < 21; '
      f'TL on / TL off median at U >= 21: {np.median((tn / np.where(to == 0, np.nan, to))[hi & (to != 0)]):.3f}')
for w in ['on', 'off']:
    tl, hp, hm, hs = res[w]; fc = (hp - hm) / (2 * h)
    r = np.abs(tl - fc) / np.maximum(np.abs(fc), 1e-6 * np.abs(fc[ok]).max())
    print(f'WCOR {w}, |TL - FD| / |FD| median by U10: ' + ', '.join(f'[{a},{b}) {np.median(r[ok & (U >= a) & (U < b)]):.1e}' for a, b in [(0, 5), (5, 10), (10, 15), (15, 21), (21, 99)] if (ok & (U >= a) & (U < b)).any()))
