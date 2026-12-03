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
| 1x (`Config::scale` <= 1.5) | `Mode::X1` | `--mode 1x` | the full frame on its raw grid (4032 x 3024 on a 12 MP sensor) |
| 2x | `Mode::Full2x` | `--mode full2x` | the full frame on the 2x output grid (8064 x 6048) |

Beside the output path (`sabre84_app.h`): `<stem>.dng` (Adobe layout, LinearRaw 3 x 16 bit, levels = gray_scale x
DNG black / white: 2112 / 16380 for 12-bit input, the SELECTED base frame's colour tags, IFD0 Software = provenance),
masks (`Config::gcam84_sabre_save_mask`, post84.py encodings, the reference's own PNG writer so the files are byte-
identical to sabre84.exe's): `<stem>_gcam84emu_frame<k>_rejection_weight.png` (255 - rejection, guide grid),
`..._frame<k>_dilated_weight.png` (quarter grid), `..._fraction_of_frames_merged.png`, `..._merge_count_map.png`;
JPEG (`Config::gcam84_sabre_jpeg`): `<stem>.gcam84.jpg` through core/gcam84/finish (1x: finishing at 12 MP + RAISR 2x
-> 48 MP; 2x: the 48 MP merge as is), with EXIF Software + COM provenance like the 6.3 port. Provenance string:
"FuzeFrame GCam 8.4 SABRE replica (<sha>), mode 1x|2x" (+ ", stress test p P sigma S, robustness ON|OFF").
Stress test (`Config::gcam84_stress`): two engine runs on the same corrupted flow -> `<stem>_stress_robustON.dng` (main
output; masks `<stem>_stress_robustON_gcam84emu_*.png`) and `<stem>_stress_robustOFF.dng`, JPEG mode
`<that stem>.gcam84.jpg` each. Failure report `<yyyyMMdd-HHmmss>_gcam84_error.txt` / diagnostics `..._gcam84_diag.txt`
in Documents (SRBridge.mm). No fallback engine: if SABRE cannot run nothing is saved.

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
(`resolve84_rows`, `resolve84_rows_needed`, `decimate_merge_count84_rows`); `rawio` / `md5.h` = the 6.3 app copies
(LibRaw on the heap).

## PC mirror (tools/gcam84_sabre)
`bash tools/gcam84_sabre/build.sh [OUT]` (`ALU=1` also rebuilds and proves the blob). `sabre84_pc.exe --burst DIR --mode
1x|2x --alu Resources/gcam84/sabre84_alu.bin [--ref REFDIR TAG] [--out DIR --masks] [--dng F] [--set k=v]
[--no-robustness] [--broken-merge Y0] [--diag]`; `run_matrix.sh` (vs sabre84.exe); `sabre84_jpeg_pc.exe` (the app's JPEG
path, built when core/gcam84/finish exists); results in `results_*.log`. `test_libimport84.cpp`: the library importer.
App-output check on the PC (files copied from the phone): `C:/Users/valen/gcam84_repro/verify_app/verify_app_output.py`
(app code on the PC, sabre84 + finish84, optionally Google's own run).

## Not compile-verified (no Mac here)
Written on Windows; every C++ file compiles with MinGW g++ (the app glue also with -D__APPLE__ where no Apple header is
needed) and the kernels compile and run as C++ through the strict shim. NOT verified: `sabre84_metal.mm` (ObjC++,
MTLCompileOptions, ARC bridging), the run-time Metal compilation of `sabre84_metal_src.h` by Apple's compiler (MSL 2.4:
64-bit `long` / `ulong`, `ull` literals, constant -> thread struct copies, `metal::fma`), `cpu/lib84.h`'s mmap branch,
`sabre84_libimport.cpp` under Apple clang (pure C++ / stdio), Sources/Bridge/SRBridge.{h,mm}, Sources/CameraModel.swift,
Sources/CameraView.swift (Settings: library import off the main thread, robustness tuning rows, stress test, masks),
project.yml (the gcam84 source blocks). On-device unknowns: fp32 subnormal flushing / contraction on Apple's GPU (the
GPU self-check reports any difference).
