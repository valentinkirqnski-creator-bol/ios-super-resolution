"""Crop check with the REFERENCE (gcam63_finish_repro gfinish.exe, byte-identical to GCam): GCam's FinishRaw input is
the rect-B merge buffer + a crop (= rect A); the app passes the rect-A image with crop = the whole buffer. Runs
gfinish.exe on (1) the rect-B merge + crop (GCam's input) and (2) only the rect-A crop of it with crop = the whole
buffer, plus (3) the rect-B merge with every pixel OUTSIDE the crop replaced by noise, and compares the JPEG bytes
with GCam's own JPEG.
usage: python -I crop_check_ref.py <shot dir from make_shot.py> <run dir> <GCam jpeg> <work dir>"""
import os
import shutil
import subprocess
import sys

import numpy as np

REF = os.environ.get('GF63_REF', r'C:/Users/valen/AppData/Local/Temp/claude/b742f57fdf29e2e2/75d997e5-7f0e-41b3-bcd6-cbef711f0996/scratchpad/gcam63_finish_repro')


def gfinish(merged, shot, out):
    r = subprocess.run([os.path.join(REF, 'gfinish.exe'), merged, shot, out], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit('gfinish failed: ' + r.stderr)
    return open(out, 'rb').read()


def main():
    shot, run, gt, work = sys.argv[1:5]
    os.makedirs(work, exist_ok=True)
    gcam = open(gt, 'rb').read()
    kv = {l.split()[0]: l.split()[1:] for l in open(os.path.join(shot, 'shot.txt')) if l.strip() and not l.startswith('#')}
    x0, x1, y0, y1 = map(int, kv['crop'])
    merged = os.path.join(run, 'merged_rgb_u16.npy')
    m = np.load(merged, mmap_mode='r')
    print('merge (rect B) %dx%d, crop x %d..%d y %d..%d (%dx%d)' % (m.shape[1], m.shape[0], x0, x1, y0, y1, x1 - x0, y1 - y0))
    res = {}
    res['rect B + crop (GCam input)'] = gfinish(merged, shot, os.path.join(work, 'cc_b.jpg'))
    # (2) rect A only, crop = whole buffer
    sa = os.path.join(work, 'shot_rectA')
    os.makedirs(sa, exist_ok=True)
    shutil.copyfile(os.path.join(shot, 'base_raw.npy'), os.path.join(sa, 'base_raw.npy'))
    with open(os.path.join(sa, 'shot.txt'), 'w') as f:
        for k, v in kv.items():
            f.write('%s %s\n' % (k, ' '.join(v) if k != 'crop' else '0 %d 0 %d' % (x1 - x0, y1 - y0)))
    pa = os.path.join(work, 'merged_rectA.npy')
    np.save(pa, np.ascontiguousarray(m[y0:y1, x0:x1]))
    res['rect A only, crop = whole'] = gfinish(pa, sa, os.path.join(work, 'cc_a.jpg'))
    os.remove(pa)
    # (3) outside the crop = noise
    rng = np.random.default_rng(1)
    z = np.array(m)
    keep = z[y0:y1, x0:x1].copy()
    z[:] = rng.integers(0, 65536, size=z.shape, dtype=np.uint16)
    z[y0:y1, x0:x1] = keep
    pz = os.path.join(work, 'merged_noise_outside.npy')
    np.save(pz, z)
    del z
    res['rect B, outside crop = noise'] = gfinish(pz, shot, os.path.join(work, 'cc_z.jpg'))
    os.remove(pz)
    for k, v in res.items():
        print('%-30s %d B  %s' % (k, len(v), 'BYTE-IDENTICAL to GCam' if v == gcam else 'DIFFERENT from GCam'))
    for f in ('cc_b.jpg', 'cc_a.jpg', 'cc_z.jpg'):
        os.remove(os.path.join(work, f))
    shutil.rmtree(sa)


if __name__ == '__main__':
    main()
