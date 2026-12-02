# GCam 6.3.017 finishing (SABRE merge -> JPEG), bit-exact port: Metal + CPU

Port of our exact reproduction `scratchpad/gcam63_finish_repro` (`gfinish.exe`, byte-identical to GCam's JPEGs)
into the app. GPU: Metal compute (runtime-compiled, fast math off). CPU: the SAME kernel source compiled as C++
(PC mirror, and the app's fallback). JPEG: the byte-exact encoder on the CPU (streaming, 16-row strips).

STATUS (2026-12-02): data path complete and **bit-identical on the PC mirror** (see "PC results").
Parameter generation: gains + noise exact; AE / tone & weight curves / haze / constant tables = **STUB (TODO)**
until the params agent's generators (`gcam63_finish_repro/src/pg_*`, in progress) are ported (see below).
Nothing here is compile-verified for iOS (written on Windows; see "Not compile-verified").

## Entry point (gf63_finish.h)
```cpp
#include "core/gcam63/finish/gf63_finish.h"
bool gcam63_finish_to_jpeg(const uint16_t* merged_rgb, int w, int h, const Gcam63FinishMeta& meta,
                           const char* lib_path, int final_w, int final_h,
                           std::vector<uint8_t>& jpeg_out, std::string& err, Gcam63FinishStats* stats = nullptr);
```
* `merged_rgb`: SABRE's merged image, interleaved RGB u16 (`w x h`, stride `3*w`), black 1024 / white 16383
  (= `sabre63::EngineResult::rgb`, `OW x OH`, with `keep_rgb = true`).
* `meta` (`Gcam63FinishMeta`): base DNG metadata. Fill at least:
  * `crop_x0/y0/x1/y1`: FinishRaw's crop of the merged buffer = the output rect relative to the merge buffer
    rect (reference meta.json: `rectA_out - rectB` origin; burst12 1x: 24, 32, 4056, 3056 of a 4080x3088 merge).
    All 0: the whole buffer.
  * `as_shot_neutral[3]` (WB gains = 1/neutral, G = 1) or `wb_gains[3]` directly;
  * `noise_profile[0..1]` = DNG NoiseProfile (S, O) of the base frame, `noise_profile_count = 2`;
  * `color_matrix1/2`, `calibration_illuminant1/2` (DNG), `iso`, `exposure_time_s`, `black_level`, `white_level`,
    `baseline_exposure`, `mean_signal_level` (for the coming AE / table generators);
  * `net_gain`: GCam AE net gain if known (else the stub's placeholder AE); `jpeg_quality` (95).
  * `params_dir` (development only): a `export_params.py` directory -> GCam's own parameters (bit-exact tests).
* `lib_path`: the bundled `libgcam_jni.so` (6.3.017, md5 `6e0c8ea2fa3a28e2f913458ea2b0bc16`); all Google tables are
  read from it at run time by address (`gf63_lib.cpp`); constants are cached per process.
* `final_w/final_h`: app **1x** (12 MP merge 4032x3024) -> `2*crop_w, 2*crop_h` = RAISR 2x -> 8064x6048 JPEG;
  app **2x** (48 MP 2x-grid merge 8064x6048) -> `0, 0` (finishing at the crop size, no RAISR).
* Blocking; call from a background queue. Returns false + `err` on failure. `stats`: GPU used / fallback reason,
  peak bytes of the port's buffers, time.
* Backend: Metal (`gf63_metal.mm`); if Metal setup fails (device, runtime compile) -> CPU (`gf63_cpu.cpp`).
  `gcam63_finish_to_jpeg_ex(..., backend = 1, ...)` forces the CPU.

## For the SABRE agent: wiring + Xcode (project.yml)
Add a separate source block (strict FP, like core/rawlens):
```yaml
      - path: core/gcam63/finish
        includes:
          - "gf63_finish.cpp"
          - "gf63_lib.cpp"
          - "gf63_params.cpp"
          - "gf63_tables.cpp"
          - "gf63_jpeg.cpp"
          - "gf63_pipeline.cpp"
          - "gf63_cpu.cpp"
          - "gf63_metal.mm"
        compilerFlags: ["-ffp-contract=off", "-fno-fast-math"]
```
* Do NOT add `gf63_kernels.metal` to the target: the library is compiled at run time from `gf63_kernels_src.h`
  (generated, contains the .metal + headers) with fast math OFF. Xcode's default metallib uses fast math.
  (`.h` files, `msl_shim/`, `pc/` are not sources.) Frameworks: Metal, Foundation (already linked). ARC as wronski.
* Call: after `run_sabre63(..., opt.keep_rgb = true, ...)`, fill `Gcam63FinishMeta` from the base frame's DNG
  metadata (+ the merge crop), then `gcam63_finish_to_jpeg(res.rgb.data(), res.OW, res.OH, meta, lib, fw, fh, jpg,
  err, &st)` and write `jpg` (it is a complete JFIF file). Free the frames first (RAM).

## Files
| file | role |
|---|---|
| `gf63_finish.h/.cpp` | public API, backend choice |
| `gf63_params.h/.cpp` | **parameter module**: `Gf63Params` (= export_params format), exact gain/noise derivation (st_params.cpp), `gf63_params_load_dir` (GCam's values), `gf63_params_generate` (**STUB**) |
| `gf63_lib.h/.cpp` | libgcam_jni.so reader: md5 check, constants by address (fusion / dehaze / noise / dither / JPEG / RAISR incl. AArch64 immediate decoding) |
| `gf63_tables.h/.cpp` | per-shot scalar code on the CPU (fixed-point gains, denoise thresholds, gain-map tables, fusion levels, g2l extension, Dehaze curve from the histogram, GU constants, RAISR Lanczos / resize / thresholds) |
| `gf63_util.h` | dual-language (Metal / shim / C++) helpers: AArch64 fcvtzs, NaN-propagating fmin/fmax, frecpe (32-bit), correctly-rounded div / sqrt with fma fix-ups |
| `gf63_shared.h` | **every per-pixel kernel body, written once** (Metal and CPU) |
| `gf63_kernels.metal` | thin Metal kernels (27) binding buffers to the bodies |
| `gf63_kernels_src.h` | GENERATED (`pc/gen_src.py`): the MSL source string for the runtime compile |
| `gf63_dev.h` | device interface (alloc / dispatch / sync), kernel ids |
| `gf63_pipeline.h/.cpp` | the orchestration shared by both devices (levels, windows, bands, syncs) |
| `gf63_metal.mm` | Metal device |
| `gf63_cpu.cpp` + `msl_shim/gf63_msl_shim.h` | CPU device: the .metal compiled as C++ |
| `gf63_jpeg.h/.cpp` | streaming byte-exact JPEG encoder |
| `pc/` | PC mirror build + tests (`build.sh`, `run_all.sh`, `t_e2e`, `t_stages`, `t_units`, `gen_src.py`) |

## Stage map (kernels)
| # | stage | kernels | resolution |
|---|---|---|---|
| 1 | RgbRawToYuv (Y) + U/V box /4 | `yuv_y`, `box_uv` (256-row bands of the merged input, staging buffer) | full / low |
| 2 | LumaDenoise (3-level pyramid) | `blf` x3, `down2` x2, `addup` x2 (reference windows) | full |
| 3 | BoxDownsample (denoised Y) | `box_plane` | low |
| 4 | ChromaDenoise | `cblf` x3, `down2` x6, `addup` x4 (in place on U, V) | low |
| 5+6 | ApplyColorMatrix + gain map / CCM | `cmgm` | low |
| 7/8 | exposure fusion (RunHdrAndLcaRaw) | `fus_g0`, `pyr_down`, `fus_lap`, `fus_pfuse`, `fus_fuse`, `fus_collapse`, `fus_end` | low pyramid |
| 9-11 | Dehaze (histogram on CPU) + global curve + 3D LUT + RGB->YUV | `post` | low |
| 12 | GuidedUpsample + sharpening + dither | `gu_lowreg` (variant 1 all rows, variant 0 last partial tile), `gu_chroma`, per band of 8 tiles (1024 rows): `gu_l0`, `gu_blur` x2, `gu_out` | low -> full |
| R | RAISR 2x | `r_gray`, `r_feat`, `r_grain_c`, `r_grain_m`, `r_lz_v`, `r_final` (selection + filter + grain + Lanczos + luma replace fused) | full -> 2x |
| J | JPEG | CPU (`gf63_jpeg.cpp`) | |

Bit-exactness rules (gf63_util.h): integer kernels use 32-bit arithmetic only (no 64-bit ints: `gf_mul_rshr15`,
`gf_sqadd32`); float statements are split so nothing can be contracted; `fma` only where the reference fuses;
`gf_div` / `gf_sqrt` are correctly rounded on any backend (exact fma residual fix-ups, 2 steps); `frecpe` in
integer form; float->int via guarded `gf_fcvtzs`; scalar libm (log2, sin) only on the CPU side.

## PC results (pc/run_all.sh, MinGW g++ -O2 -ffp-contract=off -mfma, CPU device = the .metal source)
* Unit checks: frecpe == reference on all 2^32 inputs; div / sqrt fix-ups correct for 20M random cases with the
  "hardware" result perturbed by up to +-2 ulps; fast log / exp / range-coefficient ports == reference (3M inputs);
  streaming JPEG == gjpeg (27 images, odd sizes, q 95/50/20); fusion level log2 == reference for every low-res
  size <= 4096 (beyond: MinGW's log2f is 1 ulp off at 3 near-ties; we use the correctly rounded value).
* End to end vs GCam's own JPEGs (`tr/p_<run>/gcam.jpg` = gfinish.exe output), CPU buffers poisoned:
  burst12 / burst9 / burst4 / burst11 x zoom2x / 1x + burst12 zoom2x modified metadata: **9/9 BYTE-IDENTICAL**.
* App configurations, every stage boundary (yuv_y, luma_dn, box, chroma_dn, ccm, fusion, post, guided, final_rgb)
  + JPEG vs the reference functions in-process (`t_stages`):
  (a) burst12 12 MP merge -> RAISR -> 8064x6048: **all bit-identical, JPEG byte-identical** (9 186 505 B);
  (b) synthetic 48 MP merge (burst9 / burst12 1x merges upsampled 2x) -> 8064x6048: **all bit-identical, JPEG
  byte-identical**. (Real (a)/(b) GCam ground truth: pending from the params agent.)
* Other sizes (`t_stages --crop`, burst12 zoom2x merge): 2048x1536 (no partial 128-row GU tile), 1995x1285 (odd,
  W/H not multiples of 4), 297x259 (small), 2047x1543, and 1995x1285 -> RAISR 3990x2570: all stages bit-identical,
  JPEGs byte-identical.
* RAM (peak of the port's device buffers; + the caller's merged input + the JPEG): reference zoom2x runs 83 MB,
  12 MP finishing 126 MB, **(a) 332 MB**, **(b) 433 MB** (merged input 48 MP: 302 MB, owned by the caller).
  The library file (28.5 MB) is read once per process for the md5 + constants, then freed.
* PC CPU timings (8 threads, incl. stage dumps): (a) ~4.3 s, (b) ~6.9 s (the reference ~10 / ~19 s).

## Parameter generation (TODO, separate module)
`gf63_params_generate` (gf63_params.cpp) is the drop-in point: it must fill `Gf63Params` (same fields as an
export_params.py directory). Exact today: crop / padding, gains + luma / chroma noise from WB, net gain and the
NoiseProfile. STUB (neutral placeholders computed with textbook formulas, NOT GCam's data): AE net gain (image-mean
placeholder when `meta.net_gain` is 0), denoise strengths, colour matrices (BT.709 consistent with the stages), CCM
(DNG colour matrix -> sRGB), gain map (ones), exposure fusion (1 exposure, identity curves), Dehaze off, global
curve (Reinhard x4 + sRGB), identity 3D LUT, identity sharpening, GU sigmas.
The params agent is writing the generators in `gcam63_finish_repro/src/pg_*` (in progress at 20:31):
`build_finish_tables` (constant tables from ColorMatrix2 + library), `hdr_curves` (tone / weight curves from the
HDR ratio), `expose_hq` (AE trial renders). Still missing there: AE (net gain, HDR ratio), haze value. To drop in:
port those files next to this one (they read the library by address through `gf::Lib`: give them the md5-checked
image, e.g. extend `gf63_lib` to keep / reload the bytes during generation), and fill `Gf63Params` from their
outputs in `gf63_params_generate`; re-run `pc/run_all.sh` plus a generator-vs-export_params comparison.

## Not compile-verified (Windows only)
* `gf63_metal.mm` (Objective-C++ / Metal API; iOS 18 `mathMode` guarded by SDK version) and the runtime MSL compile
  of `gf63_kernels_src.h` (MSL syntax: address spaces, constant-to-thread struct copies, `constant int` array,
  `as_type`, no 64-bit ints, no reserved identifiers like `half`). The PC compiles the same source as C++ only.
* The iOS clang build of the .cpp files (g++ verified), the GCD path of `gf63_cpu.cpp`, `#pragma clang fp contract`.
* GPU numeric assumptions (verified on PC by construction, not on device): with fast math off Metal performs IEEE
  add/mul, true `fma`, `rint` = half-even, `round` = half-away, `floor`/`ceil` exact, IEEE NaN compares, and does not
  contract separate statements; float denormals do not occur on the data path; division / sqrt need only be within
  2 ulps (fixed up). A device run must be compared against the PC mirror (same JPEG bytes expected).

## Re-sync with the reference
Ported from gcam63_finish_repro as of 2026-12-02 ~20:30: `src/st_*.cpp`, `gf_common.*`, `gf_grid.h`,
`gfinish.cpp`, `raisr/raisr.cpp`, `gjpeg.cpp` (stage files unchanged since 19:41). `pg_*` (parameter generators):
not yet ported (in progress there).
