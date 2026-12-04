# GCam 8.4.167 finishing — app copy of C:/Users/valen/gcam84_repro/finish (finish84)

SABRE merge + the selected base frame's metadata and raw + Google's library -> the final JPEG, byte-identical to
Google's own finishing (FinishImage -> FinishRaw -> ProcessRaw CPU path -> ResampleRAISR2020 -> WriteJpgToMemory,
Pixel 3 "blueline" tuning) run in our ARM64 emulator. Our own clean-room C++17 on the CPU; every Google table,
constant and training set is read from the user-imported `libgcastartup.so` (8.4.167, md5
f5e5c600084a1f5cbd2214ad9884e179) at run time (`f84_lib.*`). The reference README (stage list, evidence, limits) is
the documentation of the algorithm; this file lists what differs in the app copy.

## Use in the app
`core/gcam84/sabre/sabre84_finish_glue.cpp` fills `f84::ShotMeta` from the engine's result (the base frame GCam's
frame selection picked: its DNG fields and raw; merge size and SABRE levels) and calls `f84::finish84_to_jpeg`:
* every mode is finished at its merge size: 1x 4032 x 3024, 48MP 8064 x 6048, 2x zoom 2016 x 1512 (12MP setting) or
  4032 x 3024 (48MP setting, the crop on the 2x grid);
* optional (Settings "RAISR upscale", 12MP setting only): ResampleRAISR2020 x2 after the finishing (1x -> 8064 x 6048;
  2x zoom -> 4032 x 3024, which is what GCam 8.4 does for a real 2x shot).

## JPEG look controls (FuzeFrame, NOT GCam; `ShotMeta::look_saturation / look_contrast / nr_luma / nr_chroma`)
Every value 1 = GCam's own finishing, byte for byte (the code paths are skipped). JPEG only; the DNG is not affected.
* Saturation (0 .. 2): U and V of every entry of GCam's 3D colour LUT (Apply3DLut, `params_lut3d`) scaled about neutral
  before quantisation. Chosen over GCam's own look parameters (FRP+0xc4 / +0xc8) because those act on selected hue
  ranges only (p[0] weights the a3 / green-yellow lobe, p[1] the blue lobe); the LUT's U / V is a global chroma scale
  at zero run-time cost.
* Contrast (0.5 .. 1.5): an S-curve on the LUT's Y through mid-grey (0.46, sRGB 18 %), slope = the value there, ends
  fixed at 0 / 1 (no clipping, mid-grey unchanged). GCam's own "contrast" term in the LUT (0x2b821cc, FRP+0xd0 / +0xd4)
  scales each pixel's channel spread about (min + max) / 2, i.e. colourfulness, not tonal contrast, so it was not used.
* Noise reduction (0 .. 3, luma and chroma separately): LumaDenoise's shot / read noise variances (x3 / x4, all levels)
  and ChromaDenoise's shot / read variances (s0 / x4) multiplied by the value (0 = denoisers see no noise = off).
Checks (app JPEG path, burst12 1x; scratchpad g84feat/look_eval.py, crops in g84feat/look/): all four at 1 = Google's
JPEG byte for byte (49737c3f...; 1x + RAISR 974ccc3f..., 2x d45f35bb..., zoom modes as in the sabre README). Mean
chroma 11.19 / 22.34 / 33.01 at saturation 0.5 / 1 / 1.5 (luma unchanged); luma p5-p95 spread 147.0 / 180.8 / 205.3 at
contrast 0.7 / 1 / 1.3 (chroma unchanged); flat-patch noise std (200 flat 32 x 32 blocks chosen on the low-pass image)
luma / chroma: GCam 0.233 / 0.053, NR 0 0.531 / 0.107, luma NR 0 0.519 / 0.056, chroma NR 0 0.256 / 0.107, NR 3
0.235 / 0.053 (on this base-ISO daylight burst GCam's denoisers already leave no measurable noise at 8 bits, so values
above 1 change little here; their effect needs a noisy shot).

## Differences from the reference copy (all byte-identical results)
Snapshot of gcam84_repro/finish/src on 2026-12-03 (after the 48 MP box-filter clamp fix, `MergeMode::kFull2x` and
`shot_meta_from_dng`), without `finish84_cli.cpp` / `f84_npy.h` (CLI only). Added:
* `f84_par.h`: row-parallel loops (std::thread, `f84::par_threads_setting()`: 0 = min(hardware threads, 6)), used only
  where every iteration writes its own rows and reads nothing another iteration writes: RAISR (Lanczos-3 both passes,
  structure-tensor features, hash, filter apply, DOG sharpener blend, composite blend), LumaDenoise (bands, each with
  its own scratch), GuidedUpsampleTo8Bit, ApplyGainMapAndCcm, the fusion level / end passes. Integer code, or float
  code evaluated per pixel exactly as before: the bytes cannot depend on the thread count.
* No large stack objects (worker threads on iOS have 512 KB stacks; the largest local array is 16 KB).

## Verification
* The reference's end-to-end matrix (`tests/t_e2e.py`) with this copy linked into the reference CLI
  (`g++ -O2 -ffp-contract=off -pthread`): 8/8 JPEGs byte-identical to GCam's (burst12 zoom2x / 2x-grid / 1x,
  burst4 / 6 / 9 / 11 zoom2x, burst9 1x); 3.3-5.0 s each with threads vs 8.4-13.7 s single-threaded.
* App path (tools/gcam84_sabre `sabre84_jpeg_pc`: the engine with the Metal kernels as C++ -> this code):
  2x burst12 = Google's own finished 48 MP JPEG byte for byte (9,312,643 B, md5 d45f35bb...); 1x + RAISR burst12 =
  GCam's own emulated finishing + RAISR2020 (8,874,260 B, md5 974ccc3f...); the per-burst matrix against the
  reference chain (sabre84.exe -> finish84.exe --base-dng) is in core/gcam84/sabre/README.md "Results".
* Memory (PC, process peak commit, engine + finishing): 1x + RAISR 1.85 GB, 2x 1.77 GB.

## Night Sight finishing (Config::gcam84_nightsight, default ON, JPEG only)
Copy of gcam84_repro/night/src (2026-12-04): `n84_finish.*` (the Night Sight finishing driver), `n84_awb*` (GCam
8.4's own white balance, the FFCC "blueline" model: AwbHdrPlusHelper::Run chain - stats, features, DFT filter eval,
CT/CCM calibration with the golden per-unit reference; the model file and its 4 tables are read from the library's
file TOC at run time, nothing is copied into source), `n84_opts.h` (the night switches). `f84_ae_run.cpp` and
`f84_ae_blob.cpp` are now the night-aware variants (ux_mode 4 "see_in_the_dark", relighting off, max HDR ratio 17.94,
the night exposure adjustment table); with `night_options().night == false` they behave exactly as before.
`f84_params_curves.cpp` reads the colour-look mode from FRP+0x338 (the AwbInfo method GCam's own code reads) instead
of +0xd8 - identical for normal shots, required for Night Sight.

`sabre84::finish_jpeg(..., night)`: night = true runs `night84_awb` on the base frame (10-bit view raw >> shift) and
`night84_to_jpeg` with those gains; if the AWB cannot run on the shot the normal finishing is used and the stats note
says so. The DNG is never affected. PC: `sabre84_jpeg_pc ... --night`.

Verification (sabre84_jpeg_pc, burst12): 1x `--night` JPEG = Google's own Night Sight JPEG of the same merge byte for
byte (3,314,730 B, md5 e0258217...; AWB gains R 2.01507 B 1.56349, log scene brightness 2.5112, HDR ratio 12.29);
without `--night` unchanged (md5 49737c3f...). 2x grid (8064x6048) and 1x + RAISR run with the night finishing.
