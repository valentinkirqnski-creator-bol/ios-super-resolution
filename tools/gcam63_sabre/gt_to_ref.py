"""Turns a ground-truth run of Google's code (gcam63_sabre.exe --no-finish --keep-intermediate) into the --ref layout
sabre63_pc compares against: ours_rgb_u16.raw (rect A of GCam's rect-B merge), ours_f<k>_rejection.npy,
ours_f<k>_dilate.npy, ours_copy_mask.npy (GCam's R8 pass outputs). Then deletes the GT run folder (disk).
usage: python -I gt_to_ref.py <gt output dir> <ref dir>"""
import glob, json, os, shutil, sys
import numpy as np
gt_out, ref = sys.argv[1], sys.argv[2]
work = glob.glob(os.path.join(gt_out, '_work_*'))[0]
os.makedirs(ref, exist_ok=True)
m = json.load(open(os.path.join(work, 'meta.json')))
g = np.load(os.path.join(work, 'merged_rgb_u16.npy'), mmap_mode='r')
ax0, ax1, ay0, ay1 = m.get('rectA_out', m['rectA'])
bx0, bx1, by0, by1 = m['rectB']
np.ascontiguousarray(g[ay0 - by0:ay1 - by0, ax0 - bx0:ax1 - bx0]).astype('<u2').tofile(os.path.join(ref, 'ours_rgb_u16.raw'))
del g   # release the memory map before the folder is deleted (Windows keeps mapped files locked)
P = os.path.join(work, 'passes')
for role, name in (('rejection', 'rejection'), ('dilate', 'dilate')):
    for f in glob.glob(os.path.join(P, 'f*_*_%s_att0.npy' % role)):
        k = int(os.path.basename(f).split('_')[0][1:])
        np.save(os.path.join(ref, 'ours_f%d_%s.npy' % (k, name)), np.ascontiguousarray(np.load(f)[..., 0]))
cm = sorted(glob.glob(os.path.join(P, 'f*_*_copy_mask_att0.npy')), key=lambda p: int(os.path.basename(p).split('_')[0][1:]))
np.save(os.path.join(ref, 'ours_copy_mask.npy'), np.ascontiguousarray(np.load(cm[-1])[..., 0]))
print('GT', os.path.basename(work), 'rectA', (ax0, ax1, ay0, ay1), 'rectB', (bx0, bx1, by0, by1), 'frames', len(m['frames']))
shutil.rmtree(gt_out)
