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
* 1x: the 12 MP merge (4032 x 3024) is finished at merge size, then ResampleRAISR2020 x2 -> 8064 x 6048 JPEG;
* 2x: the 48 MP full-frame 2x-grid merge (8064 x 6048) is finished as is (no upscale).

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
