"""Run the upstream wronskietal+unblocker package (unchanged) on a DNG burst and record what the
C++ port (core/wronski) is compared against. Run with the package's own runtime, e.g.
    Downloads/wronskietalplusunblocker_pc/runtime/Scripts/python.exe -I ref_unblocker_run.py \
        <burst_dir> <out_dir> <lut.npz> [scale=2] [frames_to_dump=7] [section.field=value ...]
(overrides, e.g. unblocker.enabled=0 merging.frame_t=0, are applied to the Config before process()).

Same configuration as Downloads/wronskietalplusunblocker_pc/tools/run.py (Config defaults, noise LUT
from the burst's NoiseProfile, post-processing off). Writes:
  config.txt          runtime config after SNR resolution
  input_ref.npy       normalized RGGB reference as main() receives it
  unb_score.npy       unblocker score grid (the uploaded texture), unb_uv_scale.npy (2 floats)
  rej_<i>.npy         rejection mask of comparison frame i (before the 5x5 min), i <= frames_to_dump
  rejmin_<i>.npy      after the 5x5 min (= what is added to the accumulated rejection)
  acc_<i>.npy         accumulated rejection after frame i (RGGB)
  acc_rggb.npy        main()'s accumulated rejection (RGGB); acc_cfa.npy = rggb_to_cfa of it
  final.npy           process() output (CFA orientation, no post-processing, NaN -> 0 by process)
  stats_ref.npy, stats_1.npy, flowtex_1.npy, lut_tex.npy   inputs of frame 1's rejection shader
"""
import sys
import time
from pathlib import Path

import numpy as np

import handheld_super_resolution.robustness as rb
import handheld_super_resolution.super_resolution as sr
from handheld_super_resolution.config import Config
from handheld_super_resolution.utils_image import rggb_to_cfa

burst, out, lut = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
pos = [a for a in sys.argv[1:] if "=" not in a]
overrides = [a for a in sys.argv[1:] if "=" in a]
scale = float(pos[3]) if len(pos) > 3 else 2.0
ndump = int(pos[4]) if len(pos) > 4 else 7
out.mkdir(parents=True, exist_ok=True)
C = {}
state = {}


def nxt(key):
    C[key] = C.get(key, 0) + 1
    return C[key]


orig_main = sr.main


def main(ref_img, comp_imgs, config, **kw):
    np.save(out / "input_ref.npy", ref_img)
    (out / "config.txt").write_text(config.dump())
    state["cfa"] = kw.get("source_cfa")
    r = orig_main(ref_img, comp_imgs, config, **kw)
    acc = np.asarray(r[1], dtype=np.float32)
    np.save(out / "acc_rggb.npy", acc)
    np.save(out / "acc_cfa.npy", np.ascontiguousarray(rggb_to_cfa(acc, state["cfa"])))
    return r


sr.main = main

orig_unb = sr.compute_unblocker_texture


def compute_unblocker_texture(ref_img, config, debug_writer=None):
    t, s, uv = orig_unb(ref_img, config, debug_writer)
    np.save(out / "unb_score.npy", np.asarray(t.to_numpy(), dtype=np.float32))
    np.save(out / "unb_uv_scale.npy", np.asarray(uv, dtype=np.float32))
    return t, s, uv


sr.compute_unblocker_texture = compute_unblocker_texture

orig_rej = rb.compute_rejection_coeff


def compute_rejection_coeff(*a, **k):
    r = orig_rej(*a, **k)
    i = nxt("rej")
    if i <= ndump:
        np.save(out / f"rej_{i}.npy", r.to_numpy())
    if i == 1:   # (ref_local_stats, local_stats, flow, flow_offset_uv, flow_scale_uv, noise_texture, ...)
        np.save(out / "stats_ref.npy", a[0].to_numpy())
        np.save(out / "stats_1.npy", a[1].to_numpy())
        np.save(out / "flowtex_1.npy", a[2].to_numpy())
        np.save(out / "lut_tex.npy", a[5].to_numpy())
    return r


rb.compute_rejection_coeff = compute_rejection_coeff

orig_min = rb.mask_dilation


def mask_dilation(r, config, *, accumulated_rejection=None):
    m = orig_min(r, config, accumulated_rejection=accumulated_rejection)
    i = nxt("min")
    if i <= ndump:
        np.save(out / f"rejmin_{i}.npy", m.to_numpy())
        if accumulated_rejection is not None:
            np.save(out / f"acc_{i}.npy", accumulated_rejection.to_numpy())
    return m


rb.mask_dilation = mask_dilation

config = Config()
config.scale = scale
config.noise_model.lut_path = Path(lut)
config.postprocessing.enabled = False
for o in overrides:
    key, value = o.split("=", 1)
    obj = config
    *path, last = key.split(".")
    for part in path:
        obj = getattr(obj, part)
    old = getattr(obj, last)
    setattr(obj, last, type(old)(float(value)) if not isinstance(old, bool) else bool(int(value)))
    print("override", key, "=", getattr(obj, last))
t0 = time.time()
hr, acc_oriented = sr.process(burst, config)
np.save(out / "final.npy", np.ascontiguousarray(hr, dtype=np.float32))
print("done %.1fs, output %s, nan %d, accumulated mean %.4f" % (time.time() - t0, hr.shape, int(np.isnan(hr).sum()),
                                                                 float(np.mean(acc_oriented))))
