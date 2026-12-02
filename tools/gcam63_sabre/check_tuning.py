"""Robustness controls on the PC mirror (sabre63_pc --dump): default vs --no-robustness vs --set dilate_div=6.
usage: python -I check_tuning.py <default dump> <no-robustness dump> <dilate6 dump> <n_frames>"""
import sys
import numpy as np
d0, doff, d6, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
ld = lambda d, kind, k: np.fromfile('%s/ours_%s%d.u8' % (d, kind, k), np.uint8).astype(np.int32)
allw = all((ld(doff, 'dil', k) == 255).all() and (ld(doff, 'rej', k) == 0).all() for k in range(1, n))
print('robustness OFF: rejection 0 / dilated weight 255 everywhere, all frames:', allw)
print('robustness OFF: accumulated mask unique values:', np.unique(ld(doff, 'copy', n - 1)))
for k in range(1, n):
    a, b = ld(d0, 'dil', k), ld(d6, 'dil', k)
    pred = (255 + a) / 2.0
    m = a > 0                                   # where the divisor-3 weight is not clamped at 0
    dev = np.abs(b - pred)[m]
    r0, r6 = ld(d0, 'rej', k), ld(d6, 'rej', k)
    print('frame %d: rejection unchanged %s; dilate divisor 6 vs (255 + w3)/2 where w3 > 0 (%.1f %% of px): max |d| %.1f, mean dil %.1f -> %.1f'
          % (k, np.array_equal(r0, r6), 100.0 * m.mean(), dev.max(), a.mean(), b.mean()))
ra, rb = np.fromfile(d0 + '/ours_rgb_u16.raw', np.uint16), np.fromfile(doff + '/ours_rgb_u16.raw', np.uint16)
print('image values changed by robustness OFF: %.3f %%' % (100.0 * (ra != rb).mean()))
