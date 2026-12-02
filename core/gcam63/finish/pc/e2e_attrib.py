"""Attribute an end-to-end (SABRE engine -> finishing) JPEG difference: compares the engine's merge with Google's merge
(rect A of the reference run's rect-B buffer), runs the REFERENCE gfinish.exe on the engine's merge (same shot) and
compares its JPEG with ours, and decodes ours vs GCam's JPEG.
usage: python -I e2e_attrib.py <engine merge .npy> <our e2e jpg> <ref run dir> <shot dir (make_shot)> <GCam jpg> <work>"""
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image

REF = os.environ.get('GF63_REF', r'C:/Users/valen/AppData/Local/Temp/claude/b742f57fdf29e2e2/75d997e5-7f0e-41b3-bcd6-cbef711f0996/scratchpad/gcam63_finish_repro')
merge, ours, run, shot, gcam, work = sys.argv[1:7]
kv = {l.split()[0]: l.split()[1:] for l in open(os.path.join(shot, 'shot.txt')) if l.strip() and not l.startswith('#')}
x0, x1, y0, y1 = map(int, kv['crop'])
e = np.load(merge, mmap_mode='r')
gp = os.path.join(run, 'merged_rgb_u16.npy')
if os.path.exists(gp):
    g = np.load(gp, mmap_mode='r')[y0:y1, x0:x1]
    d = np.abs(np.asarray(e).astype(np.int32) - np.asarray(g).astype(np.int32))
    print('engine merge vs Google merge (rect A %dx%d): %d of %d values differ, max |d| %d' % (e.shape[1], e.shape[0], int((d > 0).sum()), d.size, int(d.max())))
    if d.max():
        ys, xs, cs = np.nonzero(d)
        print('  at (x, y, c):', list(zip(xs.tolist(), ys.tolist(), cs.tolist()))[:8])
    del d, g
else:
    print("Google's merge not available (%s)" % gp)
# reference gfinish on the engine merge (crop = the whole buffer)
sa = os.path.join(work, 'shot_engine')
os.makedirs(sa, exist_ok=True)
shutil.copyfile(os.path.join(shot, 'base_raw.npy'), os.path.join(sa, 'base_raw.npy'))
with open(os.path.join(sa, 'shot.txt'), 'w') as f:
    for k, v in kv.items():
        f.write('%s %s\n' % (k, ' '.join(v) if k != 'crop' else '0 %d 0 %d' % (x1 - x0, y1 - y0)))
out = os.path.join(work, 'ref_on_engine.jpg')
r = subprocess.run([os.path.join(REF, 'gfinish.exe'), merge, sa, out], capture_output=True, text=True)
if r.returncode:
    raise SystemExit(r.stderr)
a, b = open(out, 'rb').read(), open(ours, 'rb').read()
print('reference gfinish.exe on the engine merge vs our e2e JPEG: %s (%d / %d B)' % ('BYTE-IDENTICAL' if a == b else 'DIFFERENT', len(a), len(b)))
da = np.asarray(Image.open(ours).convert('RGB')).astype(np.int16)
db = np.asarray(Image.open(gcam).convert('RGB')).astype(np.int16)
dd = np.abs(da - db)
print('our e2e JPEG vs GCam JPEG decoded: %.5f%% of values identical, %d differ, max |d| %d' % (100 * (dd == 0).mean(), int((dd > 0).sum()), int(dd.max())))
os.remove(out)
shutil.rmtree(sa)
