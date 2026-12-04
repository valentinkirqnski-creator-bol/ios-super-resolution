# GCam 8.4.167 SABRE, exact — app port (Metal) of C:/Users/valen/gcam84_repro/sabre (sabre84)

FuzeFrame's processing engine: the whole burst through our clean-room reproduction of Google Camera 8.4.167's SABRE
merge (shot-level frame selection, a real shot's MergeOptions, shot setup, GCam 8.4 alignment, noise LUTs, unblocker,
guide + kernel covariance, base reference filter, rejection, dilate, accumulate, merge, normalise, resolve,
merge-count map). Target: bit-identical to the reference program `sabre84.exe` (frame selection ON, real
MergeOptions), which is bit-identical to Google's own `SabreProcessor::Run` (see its README). No fallback engine.
Swift / ObjC++ / Metal are not compile-verified (written on Windows), see the end.

## Modes and outputs
| app | engine | reference CLI | merge framebuffer |
|---|---|---|---|
| 1x, 12MP (`Config::scale` <= 1.5) | `Mode::X1` | `--mode 1x` | the full frame on its raw grid (4032 x 3024 on a 12 MP sensor) |
| 1x, 48MP | `Mode::Full2x` | `--mode full2x` | the full frame on the 2x output grid (8064 x 6048) |
| 2x zoom, 12MP (`Config::gcam84_zoom2x`) | `Mode::Zoom2x` | `--mode zoom2x` | GCam's 2x crop (2016 x 1512 centre of 4032 x 3024) on its raw grid = Google's real zoom2x, unpatched |
| 2x zoom, 48MP | `Mode::Zoom2x2xGrid` | `--mode zoom2x_2xgrid` | the same crop on the 2x output grid (4032 x 3024) = Google's Run with the 7 size patches |

The crop is GCam's own (`mode_crop84` = run84.py / select84.py / f84_shot.cpp: size round(S / zoom / 4) * 4, origin
(S - size) / 4 * 2, i.e. multiples of 4 on the 2x2 Bayer grid); the same rect drives frame selection (sharpness on the
crop) and the finishing's AE (the base frame's crop). There is no further margin rule: rect A = the crop, rect B = the
TileLayout margin around it (zoom2x_2xgrid: A = (2016, 6048, 1512, 4536), B = (1968, 6096, 1472, 4576) in 2x px).

Beside the output path (`sabre84_app.h`): `<stem>.dng` (Adobe layout, LinearRaw 3 x 16 bit, levels = gray_scale x
DNG black / white: 2112 / 16380 for 12-bit input, the SELECTED base frame's colour tags INCLUDING its whole camera
profile -- ProfileHueSatMap 1/2, ProfileLookTable, calibration signature, copyright, tone curve / encodings if present;
BaselineExposure = the source's own value -- (live capture: Make / Model / ColorMatrix1 (D65) / AsShotNeutral +
ColorimetricReference 1 as 88759c3), IFD0 Software = provenance, IFD0 preview rendered from those tags:
`dng_render_preview`, fixed exposure 2^BaselineExposure),
Wronski merge (`Config::gcam84_wronski`): the merge goes to the DNG through `resolve84_rows_passthrough` (output gain,
levels, rounding only; 88759c3's style) unless `Config::gcam84_wronski_resolve` ("GCam resolve after Wronski", default
off) runs GCam's resolve on it,
mask (`Config::gcam84_sabre_save_mask`): ONE file, GCam's accumulated robustness mask over all frames,
`<stem>_gcam84emu_fraction_of_frames_merged.png` (post84.py encoding, the reference's own PNG writer: byte-identical to
sabre84.exe's; `EngineOptions::masks_accum_only`); the PC mirror still writes the full set (`--masks`: per-frame
`_frame<k>_rejection_weight.png` / `_dilated_weight.png` and `_merge_count_map.png` too) for verification;
JPEG (`Config::gcam84_sabre_jpeg`): `<stem>.gcam84.jpg` through core/gcam84/finish, finished at the merge size (1x 12 MP,
48MP 8064 x 6048, zoom2x 2016 x 1512, zoom2x_2xgrid 4032 x 3024); `Config::gcam84_raisr` (12MP setting only: 1x and
zoom2x) adds GCam 8.4's ResampleRAISR2020 x2 (1x -> 48 MP; zoom2x -> 12 MP = GCam's own 2x shot); EXIF Software + COM
provenance. Provenance string: "FuzeFrame GCam 8.4 SABRE replica (<sha>), mode <1x | 2x (48 MP grid) | 2x zoom (3 MP,
GCam's crop) | 2x zoom (12 MP, GCam's crop on the 2x grid)>" + ", + global prealign (not Google)" + ", tuning overridden:
k_detail .. alignment tile .." + ", OIS on (lens stabilisation active on n/N frames) | off | requested but not supported"
(+ ", stress test p P sigma S, robustness ON|OFF"); the JPEG adds ", RAISR2020 x2" and ", JPEG look modified: ...".
`gcam84_last_outputs()` lists every written file with its kind and label.
Stress test (`Config::gcam84_stress`): two engine runs on the same corrupted flow -> `<stem>_stress_robustON.dng` (main
output; mask `<stem>_stress_robustON_gcam84emu_fraction_of_frames_merged.png`) and `<stem>_stress_robustOFF.dng`; JPEG
mode: BOTH are finished (`<that stem>.gcam84.jpg`); the OFF run's preview is `gcam84_last_preview_off()`; the outputs are
labelled "robustness ON" / "robustness OFF" for Photos and the in-app comparison. Failure report
`<yyyyMMdd-HHmmss>_gcam84_error.txt` / diagnostics `..._gcam84_diag.txt` in Documents (SRBridge.mm). No fallback engine:
if SABRE cannot run nothing is saved.

## Google's library: imported by the user, never bundled
The repo is public and CI's IPA artifacts are public, so `libgcastartup.so` is NOT in git (`.gitignore`: `*.so`,
`*.apk`, `*.apkm`, `*.apks`, `*.xapk`) nor in the bundle. Settings > GCam 8.4 SABRE > "Import Google Camera 8.4
library..." takes the .so, the GCam 8.4.167 APK or the APKMirror bundle (.apkm: a ZIP whose `base.apk` is deflated;
`sabre84_libimport.cpp` inflates it in memory with `sabre84_inflate.h::raw_inflate` and takes the stored
`lib/arm64-v8a/libgcastartup.so` from it; other `*.apk` entries are searched too), checks md5
f5e5c600084a1f5cbd2214ad9884e179 and installs it to `Application Support/gcam84/libgcastartup.so` (excluded from
backup; off the main thread). The engine (lib84.h) and the finishing (f84_lib) read it from there and check the md5
again. PC test: `tools/gcam84_sabre/test_libimport84.cpp` (the real 8.4.167 .apkm: installed, md5 OK, 2.5 s; the .so:
installed; wrong files: WrongFile).

## Design (bit-identical on any GPU)
* CPU stages = the reference's C++ (`cpu/`, copied, see "Changes to the copied files"), compiled with
  `-ffp-contract=off -fno-fast-math` + `#pragma clang fp contract(off)`; `std::fma` where the reference fuses.
* GPU passes = Metal compute kernels over plain buffers (`gpu/Sabre84Kernels.metal`), bodies in dual-language headers
  `gpu/sb84_base.h`, `gpu/sb84_gpu_model.h`, `gpu/sb84_passes.h` (prefix `sb84_` / `Sb84`: the 6.3 port's `sb_*` can be
  linked at the same time without ODR clashes). No textures, samplers, render targets or hardware fp16 conversion:
  every rule of the reference's GPU model (`src/gpu.h`, the same model and tables as 6.3) is software, exact, in 32-bit
  float + 64-bit integers (fp16 export RTZ, unorm export, 8-bit sub-texel fixed point, fp16 / unorm8 / unorm10 / fp32
  filtering, gather, nearest, sqrt / rsqrt / rcp / exp2 = correctly rounded + measured deviations).
* 8.4 differences from 6.3 (all from passes84.h / sabre84.cpp): no extract pass — GCam's extracted Bayer texture
  (quads + 1e-4, fp16 toward zero) is a pure function of the raw sample and is evaluated where it is read
  (`sb84_ext`); guide: NEAREST fetches with uint truncation, swizzle per CFA, no 9/64 factor, green clipping point,
  noise LUT 10 x 2 (row 1 = current model); rejection: reference + current noise rows, kFilterVarianceScale
  (green / RGB, parsed from the library's shader text); dilate on the quarter grid, 1 - (sum - 0.2) / 2; accumulate =
  the reference's double expression (exact integer form + a 256-entry tie table for h = 0.5); merge: 3 x 3 taps from
  the extracted texture, floor-based sub-pixel offset, the per-tap cross-term order ox*(oy*cz) / (ox*cz)*oy /
  (ox*oy)*cz, the fused 4-corner dot chain, grouped sums per CFA type; normalise: alpha = accumulated x scale + bias,
  fp16 toward zero; frame_border_padded (2.5 / 1.5 px) from the INPUT size in both modes (GCam's full2x run needs a
  7th size patch there, 0x2812ba0; with it every input-grid stage of full2x equals the 1x run).
* ALU blob (`Resources/gcam84/sabre84_alu.bin`, 1.60 MB file, 16.7 MB in memory): see "ALU tables".
* Metal: `sabre84_metal.mm` compiles `sabre84_metal_src.h` (GENERATED by `tools/gcam84_sabre/gen_metal_src.py`;
  build.sh fails if stale) at run time, fast math off (+ safe math mode / precise functions on iOS 18 SDKs).
* GPU self-check (`EngineOptions::verify_stride`, default every 4099th texel): guide, covariance, base reference,
  rejection, dilate, accumulated mask (replayed frame by frame) and merge + normalise are recomputed on the CPU with the
  C++ build of the same headers from the GPU's own inputs; `EngineResult::verify_*`, in the diagnostics.
* Empty-output guard + diagnostics exactly as the 6.3 port (`EngineResult::empty_output / diag`, `gcam84_last_run_diag`).
* Memory / streaming: frames move one by one into device buffers (the aligner reads them there); alignment runs on up
  to 4 worker threads overlapping the GPU passes; the guides are freed before the merge; merge + normalise in 256-row
  bands, resolve per band (9-row look-ahead, `resolve84_rows`), merge-count map per band, DNG strips streamed.
  The library (99 MB) is memory-mapped (clean pages) and released once its values are read.

## ALU tables (make_alu_blob84, pack_alu84.py)
Reachable functions (sb84_passes.h): sqrt (guide), rsqrt (guide eigenvectors), rcp (every division), exp2 of x <= 0
(rejection) and of any sign (merge weights; the reference model has deviations only for x < 0), unorm8 / unorm10
filtering, u8 -> float. Stored: 2-bit deviation tables of rcp (2^23), sqrt / rsqrt (2^24), exp2 for negative x in
binades 102..126 (none below 102 / in 103; >= 127 by the fractional-part rule; no positive tables: 8.4's model has
none) in a 41 MB virtual bitmap space cut into 128-byte pages, identical pages stored once (120340 of 335872) + a page
index -> 16.7 MB; zlib level 9 -> 1.60 MB file; inflated once at load by our own `sabre84_inflate.h` straight into the
GPU buffer (CRC-32 + header checked). make_alu_blob84 proves: every table entry within +-1 ulp; exhaustive over all
2^32 floats exp2_dr / g_exp2 / g_sqrt / g_rsq / g_rcp / f2h (both roundings) / to_unorm8 / to_unorm10 == the
reference gpu.h (0 mismatches each); the accumulate rule == the reference's double expression for all 8.65 M
(accumulator, fp16) pairs; 16 M randomised texture-rule checks (fixcoord, nearest, fp16 / unorm8 / unorm10 / LUT
bilinear, gather) 0 mismatches; `--check`: the packed file through the app's loader == a fresh build.
(Open: the 6.3 port found this GPU's exp2 also deviates for POSITIVE x; sabre84's model assumes correct rounding there,
and sabre84 is 100 % vs Google, so the port follows sabre84.)

## Robustness controls (`Config::gcam84_robustness`, `gcam84_rob_*`, `RobustnessTuning84`)
Off = no rejection: the rejection texture is 0 (the reject pass is skipped), dilate gives 255, the rest is exact.
Every tuning value < 0 = GCam's own value (bit-identical default path; values used are in the diagnostics).
| field | GCam value (burst12 1x) | source | used in |
|---|---|---|---|
| mult_rgb | 0.07 | merge params p14, libgcastartup 0x36bb08 | rejection distance (RGB) |
| mult_green | 0.35 | p15, 0x36bb0c | rejection distance (green-only) |
| boost | 6 | p16, 0x365800 | rejection motion boost |
| boost_var | 25 | p17, 0x365804 | boost variance threshold |
| motion_factor | 1e-4 | p18, immediate 0x280e010/18; threshold = (2016 / GW) x it | flow-variation prior |
| unb_factor | 1e-4 | driver constant; threshold = (2016 / GW) x it | unblocker gate |
| unb_scale / unb_offset | 0.2 / 0.45 | immediates 0x28144f4.. | unblocker (CPU) |
| fvs_green / fvs_rgb | 0.211665 / 0.0898866 | kFilterVarianceScale, rejection shader text | rejection noise / variances |
| green_ratio | 3 | guide shader constant | green-only trigger |
| dilate_bias / dilate_div | 0.2 / 2 | dilate shader constants | dilated weight 1 - (sum - bias) / div |
| noise_mult | x1 | noise LUT (per shot, DNG noise model) | guide + rejection noise |
| wscale_mult | x1 | accumulated weight scale (frame-count table, 15 for 4..15 frames) | accumulate, alpha |
Not exposed (not robustness): merge kernel params p0..p13, force_reference_color_rgb (false in 8.4), tile sizes.
## Merge kernel and alignment tile controls (`Config::gcam84_k_* / gcam84_align_tile`, `KernelTuning84`, `EngineOptions::align_tile`)
* k_detail / k_denoise / k_stretch / k_shrink = the SABRE params block p0 / p1 / p4 / p5 (p0 / p1: SNR curves over
  sqrt(N / 12) x SNR from the library, p4 = 3, p5 = 1.5); < 0 = GCam's per-shot value. Only the guide pass reads them
  (covariance_parameters1 = {1 / (p0 / p5), 1 / (p0 p4), p2, 1 / p0}, covariance_parameters2 = {1 / (p0 p1), 1 / p3});
  the merge reads p8..p13, the resolve none. GCam's values of the shot are in the diagnostics and
  `gcam84_last_kernel_values()`. Direction (burst12 1x, green plane of the merge, mean |Laplacian| / mean |gradient|):
  GCam (k_detail 0.25, k_denoise 3.13) 98.8 / 75.1; k_detail 0.15: 111.6 / 77.5; 0.6: 69.5 / 64.1; 1.0: 56.1 / 58.4
  (larger = wider kernel = softer); k_denoise 1.5: 108.5 / 77.0, 6: 96.6 / 74.5.
* Alignment tile: 0 = GCam's SNR curve (`align_tile_size`, 16 in daylight, 32 / 64 in low light); 16 / 32 / 64 forced
  = AlignOptions+0x08. Everything else follows from it exactly as GCam's AlignBurst derives it (the pyramid schedule:
  levels 0-1 T, then capped at 16 / 8; the final regrid tile = min(2 S, T), shift (T - tile) / 2); the flow stride and
  the merge tile (MergeOptions, 16) do not change. The aligner port was verified bit-exact against Google's AlignBurst
  under emulation for T = 16 / 32 / 64 (gcam84_repro/align SPEC.md configs A-H, incl. T 32 with stride 8).
  burst12 1x: forcing 16 (= its auto value) is bit-identical (image and masks hash); fraction of frames merged / shift
  metric: 16 (GCam) 0.517 / median 0.036 p99 0.127 >0.25 px 0.0 %; 32: 0.539 / 0.038, 0.209, 0.5 %; 64: 0.490 / 0.040,
  0.282, 1.6 %.

## Global pre-alignment (NOT Google's; `Config::gcam84_prealign`, `EngineOptions::prealign`, `PrealignModel84`)
Per alternate frame: GCam's own alignment runs first; a robust global model is fitted to its tile flow (each tile's
vector at the centre of the window it was chosen on; 6-DOF affine by default, similarity optional; trimmed least
squares, inlier threshold 3 sigma of the median residual clamped to [0.25, 2] guide px); the alternate frame's GRAY
image (the aligner's half-res luma) is resampled through the model (bilinear) and GCam's aligner runs again, so every
tile and every pyramid level searches only the residual (= seeding each tile with the model's flow; the Bayer CFA is
never resampled). The residual flow goes to the flow texture (3x3 median, fp16 as GCam); the kernels add the model's
displacement per output pixel (`pre[6]` / `pre_on` in Sb84RejectP / Sb84MergeP, a linear function of the fragment's
texture coordinate) to the residual tile flow in the rejection and merge fetches. GCam's motion prior / unblocker gate
(flow plane 2) is computed from the total flow (residual + model), so robustness decides as GCam would on that frame.
Off: the `pre_on` branch is not taken and the aligner is not re-run: bit-identical (the matrix below). The GPU
self-check covers the pre-alignment path (the same headers on the CPU).
Shift metric (scratchpad edge_shift_diag/shift_map.py: 32 x 32 patches, local shift of the merge vs the self-merge of
the base frame copied into every slot; PC mirror, 1x):
| burst | run | median px | p99 px | > 0.25 px | > 0.5 px | fraction of frames merged |
|---|---|---|---|---|---|---|
| burst12 | GCam (off) | 0.036 | 0.127 | 0.0 % | 0.0 % | 0.517 |
| burst12 | prealign | 0.042 | 0.253 | 1.1 % | 0.0 % | 0.569 |
| burst12 | off, robustness off | 0.220 | 1.182 | 42.3 % | 11.7 % | 1 |
| burst12 | prealign, robustness off | 0.135 | 0.703 | 15.5 % | 2.3 % | 1 |
| burst9 | GCam (off) | 0.040 | 0.167 | 0.2 % | 0.0 % | 0.553 |
| burst9 | prealign | 0.046 | 0.261 | 1.2 % | 0.1 % | 0.587 |
| burst9 | off, robustness off | 0.170 | 3.138 | 29.0 % | 6.9 % | 1 |
| burst9 | prealign, robustness off | 0.146 | 2.305 | 19.7 % | 4.6 % | 1 |
Reading: the fetch geometry of the alternate frames improves clearly (robustness off isolates it: patches > 0.5 px
11.7 -> 2.3 % on burst12, 6.9 -> 4.6 % on burst9). With GCam's robustness on, GCam already rejects most of the
rotation-misaligned content (its rotation-driven motion prior), so the default merge has almost no measurable edge
shift on these 1x bursts; with pre-alignment SABRE rejects less (fraction merged +5-10 %, i.e. more denoising) and the
newly merged, harder areas (parallax / local motion) add a small p99 shift. Models found (burst12): rotation 0.3 to
2.2 deg, scale 0.994-1.0007, inlier RMS 0.8-1.15 px. Variants tried: similarity (burst12 p99 0.241, rms up to 10 px:
keystone not modelled; robustness off: > 0.25 px 20.1 %), affine without the threshold cap (robustness off: 19.4 %
vs 15.5 % with it), plane 2 from the residual flow (burst12 p99 0.317,
fraction 0.602: the motion prior stops firing).

## Robustness: Algorithm 6 (NOT Google's; `Config::gcam84_alg6`, `EngineOptions::alg6`, `cpu/alg6_84.{h,cpp}`)
Replaces SABRE's whole robustness (rejection pass, unblocker, dilate) with Algorithm 6 ComputeRobustness of the IPOL
handheld burst super-resolution paper (Wronski et al. robustness), on the CPU:
* guides: half-resolution linear R / mean G / B from each frame's raw with the engine's own per-frame normalisation
  (`gains`, `blt`: GCam's white balance and exposure equalisation X0 / Xk), not SABRE's sqrt-domain filtered guide;
* 3x3 local mean / variance; per flow texel s = s1 (2) if the 3x3-texel flow range sqrt(Mx^2 + My^2) > Mt (0.8 raw px)
  else s2 (12); per RAW pixel the moving frame's mean / variance Dodgson-x2-upsampled and warped by the flow texel the
  merge fetches (+ the pre-alignment model when on), the reference mean upsampled in place; Monte-Carlo noise curves
  (88759c3's seeded port of fast_monte_carlo.py) per channel in the guide's units (alpha = G S w, beta = G^2 O w; G = the
  base frame's WB gain, w = 1/2 for the averaged green); sigma^2 = sum max(sigma_t(mu_p)^2, sigma_p^2), d^2 = sum
  (d_p^2 / (d_p^2 + d_t(mu_p)^2))^2 d_p^2, R = clamp(s exp(-d^2 / sigma^2) - 0.12, 0, 1); r = 5x5 min at raw resolution.
* r (W x H u8) replaces the dilated weight: SABRE's merge and the Wronski merge fetch it with the same bilinear 8-bit
  read (their QW / QH become W / H for k >= 1); GCam's accumulate pass runs on it on the CPU (same per-pixel code), so
  the merge-count map / resolve / normalise alpha follow it. The guide pass still runs (kernel covariance).
* burst12 1x (PC): +2.3 s for 7 frames (curves + ~0.3 s / frame); mean fraction of frames merged 0.85 vs SABRE 0.52
  (per-frame mean weight 0.75-0.93 vs 0.42-0.64): Alg.6 keeps far more of the distant foliage SABRE rejects. Off: JPEG
  unchanged (md5 49737c3f...).

## Stress test: GCam 8.4's own alignment-corruption hook (`cpu/stress84.{h,cpp}`, `Config::gcam84_stress / _p / _sigma`)
GCam 8.4.167 still ships 6.3's debug hook, now inlined at the START of ConvertAlignment (vaddr 0x282c328; Run calls it
at 0x280e724 once per alternate frame, before the 3x3 median + uv scaling + fp16 texture). Gate: two name-stripped absl
`Flag<float>` (p = 0x5ccbf90, sigma = 0x5ccbfe8, default 0, never set by the app). RNG: minstd_rand state u64 0x5ccc040
constant-initialised to 1 in .data (no static initialiser, unlike 6.3) + normal_distribution's cached value (.bss),
never reseeded. Per tile (rows outer): u = (x - 1) 2^-31; u < p -> dx, dy += 64 N; always dx, dy += sigma N (polar
normals, separate float ops, no fma; logf = the UCRT-exact scheme of 6.3, `stress84_logf_hard.h`). The engine's
`EngineOptions::flow_hook` sits exactly there (between `align_frame` and `to_flow_texture`); `make_stress84_hook`
gives frame k the RNG state GCam has after frames 1 .. k-1 in any worker order. Facts and ground truth:
C:/Users/valen/gcam84_repro/sabre/README.md "Stress test"; PC: `sabre84_pc --stress P SIGMA`,
`tools/gcam84_sabre/stress_gt84.sh`, `results_stress_vs_google.log` (burst12 1x, p 0.2 / sigma 1 and p 0 / sigma 2.5:
flow textures, image, masks, merge-count map bit-identical to Google's hooked run).

## Results of the zoom / RAISR / controls change (2026-12-03 late; PC mirror; GPU self-check 0 differing everywhere)
* Hash matrix (`run_matrix_hash.sh`, vs sabre84.exe --hash-only, image + every mask): burst4 / 6 / 9 (base 2) / 11 / 12
  x 1x / zoom2x / zoom2x_2xgrid: 15/15 IDENTICAL; burst12 1x with `--align-tile 16` and with `--set k_detail=0.25`
  (= GCam's values): identical.
* vs GOOGLE (gcam84_sabre.exe v2), burst12: zoom2x_2xgrid (7 patches) image 36,578,304 values BIT-IDENTICAL, 16/16 mask
  PNGs pixel-identical, JPEG (4032 x 3024, no upscale) byte-identical 5e69e3fd...; zoom2x (unpatched, native_rawgrid_1x)
  image 9,144,576 values identical, 16/16 masks, JPEG + RAISR (2016 x 1512 -> 4032 x 3024) = Google's own zoom2x JPEG
  9165ee44... byte for byte; full2x image 146,313,216 values identical, 16/16 masks, JPEG d45f35bb...; 1x JPEG (no
  RAISR) 49737c3f... and 1x + RAISR 974ccc3f..., both = GCam's.

## Results (PC mirror = the Metal kernels compiled as C++; GPU self-check 0 differing in every run)
* vs sabre84.exe, 1x, burst4 / 6 / 9 (selection: base 2) / 11 / 12: image, DNG pixels, every mask PNG (byte for byte)
  BIT-IDENTICAL (`tools/gcam84_sabre/results_vs_sabre84_1x.log`); band size 100: identical; empty-output guard tested.
* vs GOOGLE, full2x burst12 (gcam84_sabre.exe with the 7 size patches, C:/Users/valen/rawlens_mfsr/gcam84_google_sabre/
  burst12_full2x): image 146.3 M values BIT-IDENTICAL, 16/16 mask PNGs pixel-identical (incl. merge-count map and
  fraction map; Google's PNG bytes come from PIL); `results_vs_sabre84_2x.log`.
* JPEG (sabre84_jpeg_pc = the app's path with core/gcam84/finish): 2x burst12 = Google's own finished JPEG byte for byte
  (9312643 B, md5 d45f35bb...); 1x + RAISR = GCam's emulated result (8874260 B, md5 974ccc3f...); `results_jpeg.log`.
* App JPEG path vs the PC reproduction chain (sabre84.exe -> finish84.exe --base-dng <selected base>), 1x (12 MP
  finishing + RAISR2020 x2 -> 8064 x 6048), burst4 / 6 / 9 (base = file 2) / 11 / 12: merged DNG pixels identical and
  JPEG byte-identical (provenance segments aside) on 5/5; `results_jpeg_matrix.log`. 2x burst12: sabre84 (7-patch
  borders) -> finish84 and the app path both = Google's finished 48 MP JPEG.
* robustness tuning at GCam's values (explicit) identical, robustness off as specified: `results_tuning.log`;
  stress test vs Google: `results_stress_vs_google.log`.

## Files
| file | role |
|---|---|
| `sabre84_engine.{h,cpp}` | orchestration (= the reference's run_frames), bands, resolve, outputs, self-check |
| `sabre84_device.h`, `sabre84_metal.{h,mm}` | device interface, Metal device; PC: `tools/gcam84_sabre/shim_device.cpp` |
| `gpu/*` | the kernels (dual-language) |
| `sabre84_metal_src.h` | GENERATED: the kernels as a string for run-time compilation |
| `sabre84_alu.h`, `sabre84_inflate.h` | ALU blob loader, zlib decoder |
| `sabre84_io.{h,cpp}` | Adobe DNG writer (streaming), source-tag reader, PNG (cpu/png84) |
| `sabre84_app.{h,cpp}` | app glue (hhsr::Config, DNG paths / captured frames, JPEG, provenance, diagnostics) |
| `sabre84_finish_glue.{h,cpp}` | f84::ShotMeta from the selected base frame + `finish84_to_jpeg` |
| `cpu/*` | the reference's CPU stages |

### Changes to the copied files (cpu/, all same results)
Snapshot 2026-12-03 20:20 of C:/Users/valen/gcam84_repro/sabre (src/, select/, resolve/, unblocker/). `namespace sabre84`
for shot84 / mopt84 / unblocker84 / png84 (gcam84 / gcam84::select kept); contraction pragmas; `lib84.h`: md5 check, no
exit() (flag `bad`, checked), mmap on Apple, `find_text`; `mopt84.cpp`: fail() flags instead of exit(3), range-checked
reads; `select84.cpp` / `resolve84.cpp`: ELF view over the engine's mapping (`load_*_mem`), resolve band entry points
(`resolve84_rows`, `resolve84_rows_needed`, `decimate_merge_count84_rows`) and the APP-only
`resolve84_rows_passthrough` (blend weight 0, no demosaic: the Wronski merge without GCam's resolve); `rawio` / `md5.h` =
the 6.3 app copies (LibRaw on the heap).

## PC mirror (tools/gcam84_sabre)
`bash tools/gcam84_sabre/build.sh [OUT]` (`ALU=1` also rebuilds and proves the blob). `sabre84_pc.exe --burst DIR --mode
1x|2x|zoom2x|zoom2x_2xgrid --alu Resources/gcam84/sabre84_alu.bin [--ref REFDIR TAG [--ref-infix gcam84emu]] [--out DIR
--masks | --masks-app] [--dng F] [--set k=v] [--set k_detail=V ...] [--align-tile 16|32|64] [--prealign] [--self K]
[--green-npy F|-] [--no-robustness] [--broken-merge Y0] [--diag]`; it always prints `HASH image .. masks ..` (FNV-1a 64
of the output image and of every mask), which `sabre84.exe --hash-only` (gcam84_repro/sabre) prints for the reference:
the bit-identity matrix needs no outputs on disk (`tools/gcam84_sabre/run_matrix_hash.sh`). `run_matrix.sh` (vs
sabre84.exe, files); `sabre84_jpeg_pc.exe` (the app's JPEG path, `--mode` as above, `--raisr`, `--look S C NL NC`,
`--set k_*=V`, `--prealign`, `--rgb8 F`); results in `results_*.log`. `test_libimport84.cpp`: the library importer.
App-output check on the PC (files copied from the phone): `C:/Users/valen/gcam84_repro/verify_app/verify_app_output.py`
(app code on the PC, sabre84 + finish84, optionally Google's own run).

## Not compile-verified (no Mac here)
Written on Windows; every C++ file compiles with MinGW g++ (the app glue also with -D__APPLE__ where no Apple header is
needed) and the kernels compile and run as C++ through the strict shim. NOT verified: `sabre84_metal.mm` (ObjC++,
MTLCompileOptions, ARC bridging), the run-time Metal compilation of `sabre84_metal_src.h` by Apple's compiler (MSL 2.4:
64-bit `long` / `ulong`, `ull` literals, constant -> thread struct copies, `metal::fma`), `cpu/lib84.h`'s mmap branch,
`sabre84_libimport.cpp` under Apple clang (pure C++ / stdio), Sources/Bridge/SRBridge.{h,mm}, Sources/CameraModel.swift,
Sources/CameraView.swift (Settings: library import off the main thread, robustness tuning rows, stress test, masks;
2026-12-03 late: the 2x zoom chip, the 3MP|12MP pill, RAISR / prealign / OIS / kernel / alignment-tile / JPEG-look
rows, the robustness ON / OFF viewer), the OIS bracketed RAW capture (AVCapturePhotoBracketSettings with
AVCaptureManualExposureBracketedStillImageSettings + isLensStabilizationEnabled; whether RAW brackets accept the app's
other photo settings is unknown on device), Sources/GalleryView.swift, project.yml (the gcam84 source blocks). On-device unknowns: fp32 subnormal flushing / contraction on Apple's GPU (the
GPU self-check reports any difference).
