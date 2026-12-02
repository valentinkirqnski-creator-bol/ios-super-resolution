"""The engine's mask PNGs (sabre63_pc --masks, tag "app") vs post.py's encoding of the ground-truth masks (gt_to_ref.py
layout): u8(255 - rejection), u8(dilate), u8(rint(a/255 * scale / (N-1) * 255)) in float32 like numpy.
usage: python -I cmp_masks_png.py <png dir> <ref dir> <weight_scale> <n_frames>"""
import glob, os, sys
import numpy as np
from PIL import Image
d, ref, scale, n = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
def u8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)
bad = 0
cnt = 0
for k in range(1, n):
    r = np.load(os.path.join(ref, 'ours_f%d_rejection.npy' % k)).astype(np.float32)
    dl = np.load(os.path.join(ref, 'ours_f%d_dilate.npy' % k)).astype(np.float32)
    for name, want in (('frame%d_rejection_weight' % k, u8(255 - r)), ('frame%d_dilated_weight' % k, u8(dl))):
        got = np.asarray(Image.open(os.path.join(d, 'app_gcam63emu_%s.png' % name)))
        cnt += 1
        if got.shape != want.shape or not np.array_equal(got, want):
            bad += 1
            print('DIFFERENT', name)
a = np.load(os.path.join(ref, 'ours_copy_mask.npy')).astype(np.float32)
frac = a / 255.0 * scale / (n - 1)
want = u8(frac * 255)
got = np.asarray(Image.open(os.path.join(d, 'app_gcam63emu_fraction_of_frames_merged.png')))
cnt += 1
if not np.array_equal(got, want):
    bad += 1
    print('DIFFERENT fraction_of_frames_merged')
print('mask PNGs: %d/%d pixel-identical to post.py encoding of the ground truth' % (cnt - bad, cnt))
sys.exit(1 if bad else 0)
