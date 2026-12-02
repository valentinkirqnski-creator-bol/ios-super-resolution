"""Google's uploaded flow textures (dumps.py: flowtex_upload<n>_f<k>.npy, RGBA16F bits) vs ours (flow_f<k>.u16).
usage: python -I cmp_flows.py <google dir> <ours dir>"""
import glob, os, sys, re
import numpy as np
gd, od = sys.argv[1:3]
g = sorted(glob.glob(os.path.join(gd, 'flowtex_upload*_f*.npy')), key=lambda p: int(re.search(r'upload(\d+)_', p).group(1)))
print('Google flow uploads:', len(g), [os.path.basename(p) for p in g])
ours = sorted(glob.glob(os.path.join(od, 'flow_f*.u16')), key=lambda p: int(re.search(r'flow_f(\d+)', p).group(1)))
tot = bad = 0
for i, (a, b) in enumerate(zip(g, ours)):
    x = np.load(a)
    y = np.fromfile(b, np.uint16).reshape(x.shape)
    ne = x != y
    tot += x.size; bad += int(ne.sum())
    msg = ''
    if ne.any():
        yy, xx, c = np.argwhere(ne)[0]
        msg = 'first (%d,%d,%d) google %04x ours %04x' % (xx, yy, c, x[yy, xx, c], y[yy, xx, c])
    print('  upload %d (%s) vs %s: %d of %d values differ %s' % (i + 1, os.path.basename(a), os.path.basename(b), int(ne.sum()), x.size, msg))
print('flow textures: %d of %d values differ -> %s' % (bad, tot, 'BIT-IDENTICAL' if bad == 0 and tot > 0 and len(g) == len(ours) else 'DIFFERENT'))
