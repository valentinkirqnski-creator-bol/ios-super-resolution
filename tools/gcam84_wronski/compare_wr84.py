"""Wronski merge vs GCam's SABRE merge on one burst (both through GCam 8.4's flow, robustness and resolve): reads the
--pipe stream of test_wr84.exe from stdin (nothing large touches the disk) and prints
  * sharpness: mean |Laplacian| and the high-frequency energy share (|f| > 0.25 cycles / px) of the green plane;
  * noise: high-pass residual std per channel in the flattest 64 x 64 patches (the same patches for both merges);
  * the shift metric of scratchpad/edge_shift_diag/shift_map.py (each merge vs its own self-merge = the reference frame
    alone, 32 x 32 structured patches, phase correlation): median / p90 / p99 / > 0.25 px / > 0.5 px;
and writes a side-by-side crop PNG (SABRE | Wronski, detail crop + flat crop).
usage: test_wr84.exe ... --pipe | python -I tools/gcam84_wronski/compare_wr84.py SHIFT_MAP_PY OUT_PNG"""
import importlib.util, struct, sys
import numpy as np
from PIL import Image

def read_stream(f):
    recs = {}
    while True:
        h = f.read(64)
        if len(h) < 64:
            break
        name = h.split(b'\0')[0].decode()
        w, hh, c, e = struct.unpack('<4i', f.read(16))
        n = w * hh * c * e
        buf = f.read(n)
        dt = np.float32 if name == 'meta' else np.uint16
        a = np.frombuffer(buf, dtype=dt)
        recs[name] = a if name == 'meta' else a.reshape(hh, w, c) if c > 1 else a.reshape(hh, w)
    return recs

def main():
    spec = importlib.util.spec_from_file_location('shift_map', sys.argv[1])
    sm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm)
    R = read_stream(sys.stdin.buffer)
    meta = R['meta']
    black, white = float(meta[0]), float(meta[1])
    wb = np.array([meta[2], meta[3], meta[5]], np.float64)
    print('meta: black %g white %g wb %s frames %d, Wronski SNR %.3g D_th %.4g D_tr %.4g' % (black, white, wb, meta[7], meta[8], meta[9], meta[10]))
    imgs = {k: (R[k].astype(np.float64) - black) / (white - black) for k in ('sabre', 'wronski', 'wronski_noblend')}
    # ---- sharpness
    for k, a in imgs.items():
        g = a[..., 1]
        lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
        F = np.abs(np.fft.rfft2(g - g.mean())) ** 2
        fy = np.abs(np.fft.fftfreq(g.shape[0]))[:, None]
        fx = np.fft.rfftfreq(g.shape[1])[None, :]
        hf = F[np.hypot(fy, fx) > 0.25].sum() / F.sum()
        print('%-16s mean |Laplacian| (green, x1e4) %.3f   HF energy share (>0.25 cyc/px) %.4f%%' % (k, 1e4 * lap.mean(), 100 * hf))
    # ---- flat-patch noise (patches chosen on the SABRE image: lowest gradient among mid-bright 64x64 blocks)
    P = 64
    s = imgs['sabre'][..., 1]
    H, W = s.shape
    cand = []
    for y in range(0, H - P, P):
        for x in range(0, W - P, P):
            b = s[y:y + P, x:x + P]
            m = b.mean()
            if m < 0.03 or m > 0.6:
                continue
            gy, gx = np.gradient(b)
            cand.append((np.mean(np.abs(gy)) + np.mean(np.abs(gx)), y, x))
    cand.sort()
    pick = cand[:8]
    def hp_std(b):   # residual after a 5x5 box blur (removes shading)
        k = 5
        pad = np.pad(b, k // 2, mode='reflect')
        cs = pad.cumsum(0).cumsum(1)
        cs = np.pad(cs, ((1, 0), (1, 0)))
        box = (cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]) / (k * k)
        return (b - box).std()
    for k in ('sabre', 'wronski', 'wronski_noblend'):
        v = np.array([[hp_std(imgs[k][y:y + P, x:x + P, c]) for c in range(3)] for _, y, x in pick])
        mean_lvl = np.array([imgs[k][y:y + P, x:x + P, 1].mean() for _, y, x in pick]).mean()
        print('%-16s flat-patch noise std (x1e4 of white-black), median of %d patches: R %.2f G %.2f B %.2f  (green level %.4f)' %
              (k, len(pick), 1e4 * np.median(v[:, 0]), 1e4 * np.median(v[:, 1]), 1e4 * np.median(v[:, 2]), mean_lvl))
    print('flat patches (y, x):', [(y, x) for _, y, x in pick])
    # ---- shift metric (shift_map.py's patch rule and subpix), each merge vs its own reference-only self-merge
    def shift(self_g, test_g, label):
        Pp, st = 32, 16
        vals = []
        gs, gt = self_g.astype(np.float64), test_g.astype(np.float64)
        for y in range(0, H - Pp + 1, st):
            for x in range(0, W - Pp + 1, st):
                a = gs[y:y + Pp, x:x + Pp]
                b = gt[y:y + Pp, x:x + Pp]
                gy, gx = np.gradient(a)
                if np.sqrt(np.mean(gy * gy + gx * gx)) < 0.04 * (a.mean() + 50):
                    continue
                dy, dx = sm.subpix(a, b)
                vals.append(min(4.0, float(np.hypot(dy, dx))))
        v = np.array(vals)
        print('%-34s %d structured patches: median %.3f p90 %.3f p99 %.3f >0.25px %.1f%% >0.5px %.1f%%' %
              (label, len(v), np.median(v), np.percentile(v, 90), np.percentile(v, 99), 100 * (v > 0.25).mean(), 100 * (v > 0.5).mean()))
    shift(R['sabre_self_g'], R['sabre'][..., 1], 'shift SABRE vs SABRE self-merge')
    shift(R['wronski_self_g'], R['wronski'][..., 1], 'shift Wronski vs Wronski self-merge')
    shift(R['sabre_self_g'], R['wronski'][..., 1], 'shift Wronski vs SABRE self-merge')
    # ---- side-by-side crops
    def render(a):
        x = np.clip(a * wb[None, None, :] / ref_scale, 0, 1) ** (1 / 2.2)
        return (x * 255 + 0.5).astype(np.uint8)
    ref_scale = np.percentile(imgs['sabre'][..., 1] * wb[1], 99.5)
    g = s
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    cs = 256
    best, by, bx = -1, 0, 0
    for y in range(0, H - cs, cs // 2):
        for x in range(0, W - cs, cs // 2):
            e = lap[y:y + cs, x:x + cs].mean()
            if e > best:
                best, by, bx = e, y, x
    _, fy, fx = pick[0]
    fy, fx = max(0, fy - 96), max(0, fx - 96)
    rows = []
    for (y, x) in ((by, bx), (fy, fx)):
        tiles = [np.kron(render(imgs[k][y:y + cs, x:x + cs]), np.ones((2, 2, 1), np.uint8)) for k in ('sabre', 'wronski')]
        sep = np.full((cs * 2, 8, 3), 255, np.uint8)
        rows.append(np.concatenate([tiles[0], sep, tiles[1]], 1))
    out = np.concatenate([rows[0], np.full((8, rows[0].shape[1], 3), 255, np.uint8), rows[1]], 0)
    Image.fromarray(out).save(sys.argv[2])
    print('crop PNG (left SABRE, right Wronski; top detail crop at (%d, %d), bottom flat crop at (%d, %d), 256 px at 2x):' % (by, bx, fy, fx), sys.argv[2])

main()
