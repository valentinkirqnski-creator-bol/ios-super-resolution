"""One-off crop proof with GCam itself: derive finish63_rectb.py from the reference oracle harness/finish63.py (read
only) so that GCam's FinishRaw receives the WHOLE rect-B merge buffer plus the crop (x0, x1, y0, y1) = rect A in
FinishRawParams +0x684 (instead of the rect-A image with an empty crop), and prepare a run dir whose merge has random
noise outside the crop.
usage: python -I rectb_oracle.py <ref root> <ref run dir> <out run dir> <out harness .py> [--no-noise]"""
import json
import os
import shutil
import sys

import numpy as np

ref, run, out, py = sys.argv[1:5]
noise = '--no-noise' not in sys.argv[5:]
src = open(os.path.join(ref, 'harness', 'finish63.py'), encoding='utf-8').read()
reps = [
    ("HERE = os.path.dirname(os.path.abspath(__file__))", "HERE = %r" % os.path.join(ref, 'harness')),
    ("    img = np.ascontiguousarray(np.asarray(m[rA[2] - by0:rA[3] - by0, rA[0] - bx0:rA[1] - bx0]).transpose(2, 0, 1))",
     "    img = np.ascontiguousarray(np.asarray(m).transpose(2, 0, 1))   # WHOLE rect-B buffer\n"
     "    CROP = (rA[0] - bx0, rA[1] - bx0, rA[2] - by0, rA[3] - by0)       # rect A in it: x0, x1, y0, y1"),
    ("    out_w, out_h = a.out or (W, H)", "    out_w, out_h = a.out or (CROP[1] - CROP[0], CROP[3] - CROP[2])"),
    ("        se.wr(p + 0x684, struct.pack('<4i', 0, 0, 0, 0))          # crop: empty -> whole input",
     "        se.wr(p + 0x684, struct.pack('<4i', *CROP))               # crop = rect A of the rect-B buffer"),
]
for a, b in reps:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
open(py, 'w', encoding='utf-8').write(src)
os.makedirs(out, exist_ok=True)
shutil.copyfile(os.path.join(run, 'meta.json'), os.path.join(out, 'meta.json'))
meta = json.load(open(os.path.join(run, 'meta.json')))
m = np.load(os.path.join(run, 'merged_rgb_u16.npy'))
bx0, bx1, by0, by1 = meta['rectB']
rA = meta.get('rectA_out', meta['rectA'])
x0, x1, y0, y1 = rA[0] - bx0, rA[1] - bx0, rA[2] - by0, rA[3] - by0
keep = m[y0:y1, x0:x1].copy()
if noise:
    m[:] = np.random.default_rng(7).integers(1024, 16384, size=m.shape, dtype=np.uint16)
    m[y0:y1, x0:x1] = keep
np.save(os.path.join(out, 'merged_rgb_u16.npy'), m)
print('buffer %dx%d, crop x %d..%d y %d..%d, %s outside' % (m.shape[1], m.shape[0], x0, x1, y0, y1, 'noise' if noise else 'real data'))
