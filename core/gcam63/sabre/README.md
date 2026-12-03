# GCam 6.3.017 SABRE, exact — app port (Metal) of scratchpad/sabre63_repro

FuzeFrame's ONLY processing engine (since 2026-12-03; every other engine was removed, git tag `pre-sabre-only`): the
whole burst through our reproduction of Google Camera 6.3.017's SABRE (pre-alignment statistics, GCam 6.3 alignment,
noise LUT, unblocker, guide, base reference filter, rejection, dilate, accumulate, merge, normalise, resolve). There
is no engine toggle and no fallback engine: if it cannot run, nothing is saved and the app shows `why`.
Target: bit-identical to Google's run (gcam63_sabre.exe) and — before the kernel-covariance rule below — to the reference
program `scratchpad/sabre63_repro/build/sabre63.exe`.

STATUS 2026-12-02 (late): engine complete; PC mirror (the Metal kernels compiled as C++) BIT-IDENTICAL TO GOOGLE (image +
masks) on burst4 / 9 / 11 / 12 1x and burst9 full2x; stress test (Google's own corruption hook) exact; 1x JPEG through
GCam's rect-B buffer byte-identical to GCam's FinishShot (burst12). See "Results".
Swift / ObjC++ / Metal not compile-verified (written on Windows), see the list at the end.

## Modes and outputs
| app | engine | reference CLI | output |
|---|---|---|---|
| 1x (`Config::scale` <= 1.5) | `Mode::X1` | `--mode 1x` | 12 MP merge (4032 x 3024 on iPhone 12 MP) |
| 2x | `Mode::Full2x` | `--mode full2x` | merge on the 2x output grid (8064 x 6048) |

Beside the output path `<stem>.dng` (`sabre63_app.h`):
* `<stem>.dng` — always: Adobe layout (IFD0 = 8-bit RGB preview <= 1024 px + the base DNG's camera / colour tags, SubIFD =
  3-sample 16-bit LinearRaw, uncompressed 64-row strips, no ExtraSamples) like `gcam63_sabre_tool/app/dngwrite.py`;
  values = the merge's u16 (black 1024, white 16383). Lightroom (mobile) layout. `tools/gcam63_sabre/check_dng.py`.
* masks (`Config::gcam63_sabre_save_mask`, Settings "Save robustness mask"), post.py encoding, guide grid (W/2 x H/2):
  `<stem>_gcam63emu_frame<k>_rejection_weight.png` (255 - rejection code), `..._frame<k>_dilated_weight.png`,
  `<stem>_gcam63emu_fraction_of_frames_merged.png` (float32: a/255 * weight_scale / (N-1) * 255, rint). The app saves
  them to Photos as PNG assets.
* JPEG output (`Config::gcam63_sabre_jpeg` = export format JPG): the merge (kept in RAM) goes to the GCam
  6.3 finishing port `gcam63_finish_to_jpeg` (core/gcam63/finish; 1x: final = 2 x crop -> RAISR 2x -> 8064 x 6048;
  2x: no RAISR) -> `<stem>.gcam63.jpg`, which CameraModel.gcam63SabreJPEG picks up. No fallback renderer: if the
  finishing fails, its reason comes back in `finish_error` and the app saves the SABRE DNG instead and says so.
* Provenance (app glue only, sabre63_app.cpp): every DNG's IFD0 Software (0x0131) = "FuzeFrame GCam 6.3 SABRE replica
  (<git short hash from CI's GITHUB_SHA, else the compile date>), mode 1x|2x" (+ the stress-test run); the JPEG
  gets the same string as EXIF Software (APP1 inserted after GCam's JFIF APP0, + Orientation from the DNG tags) and a
  COM segment (provenance string + the run's diagnostics, below; <= 60000 bytes); the entropy-coded data stays GCam's
  byte for byte (checked: pixels identical after decoding).
* Failure report: SRBridge.mm writes `<yyyyMMdd-HHmmss>_gcam63_error.txt` to the app's Documents (Files app) with the
  full `why` (Metal compile log included; for an engine failure also the engine's diagnostics), device, GPU, library
  status, ALU blob size, mode and the frames.

## Empty-output guards + diagnostics (2026-12-03; the black 2x JPEG on the iPhone 15 Pro)
* Engine (`run_sabre63`, `EngineResult::empty_output / diag`): after each merge band (on the device's own buffers) it
  counts output pixels whose fp16 weight sum is 0 in any channel (impossible when the merge ran: the base frame's taps
  give every channel weight > 0; 0 on burst12 1x / full2x), all-zero colour bands of the normalised texture,
  non-finite values, and the u16 output's min / max / mean / zeros / <= black. Any zero-weight pixel, any all-zero
  band or no output value above black (1024) -> the GPU returned zeros: the DNG is aborted and the run FAILS with
  "the GPU (Metal) returned an empty merge (...): nothing was saved" + the diagnostics (never a black DNG).
  `diag` (also on success): device line (`SabreDevice::info`: Metal name, maxBufferLength, currentAllocatedSize,
  recommendedMaxWorkingSetSize, dispatch / command-buffer counts and GPU times, threadgroup limits per kernel, NOTES:
  allocation failures, failed command buffers, ALU blob copied instead of mapped), device buffer total / largest /
  ALU blob size, the statistics above and the GPU self-check result.
* Finishing: its own guard + CPU re-run (core/gcam63/finish/README.md "Empty-output guard").
* App (`sabre63_app.cpp`): the JPEG's COM = provenance + SABRE diag + finishing diag; `hhsr::gcam63_last_run_diag(&guard)`
  returns the last run's text and whether a guard fired (finishing CPU re-run, or SABRE's empty merge); SRBridge then
  also writes `<yyyyMMdd-HHmmss>_gcam63_diag.txt` to Documents (header as the failure report + the diagnostics); its
  name is `gcam63LastReportName` when no failure report was written. Swift unchanged.
* To send: Files > On My iPhone > FuzeFrame > `*_gcam63_diag.txt` / `*_gcam63_error.txt`, or the JPEG's comment
  (`exiftool -Comment x.jpg`; export the unmodified original from Photos -- re-encoded exports may drop it).
* PC: `sabre63_jpeg_pc --diag` prints both texts; `--broken-merge Y0` drops the merge of the band at row Y0 -> the
  engine fails with the message above (burst12 1x, Y0 768: 1032192 pixels = one 256-row band without weight, the
  self-check also reports 756 differing texels; no DNG written).
* finishing crop: the engine's image is rect A; GCam's merge buffer is rect B (rect A + tile padding; 1x burst12:
  x -24..4056, y -32..3056), whose padding GCam's resolve leaves 0 (checked on Google's run). GCam's finishing reads it
  (1x: the 4032 -> 4096 pad takes the 24 columns right of rect A), so at 1x the app hands it `rect_b_merge()` (zero
  padding) with crop = rect A (sabre63_app.cpp, sabre63_jpeg_pc.cpp): burst12 1x JPEG byte-identical to GCam's
  FinishShot (9185985 B, scratchpad/gf63_work/orcB_b12_1x/gcam_rectb_a.jpg). full2x: no padding read, rect A as is.
  GCam's AE runs on frame 0's raw before the engine (prepare_finish_meta, then fill_finish_meta).

## Google's library: imported by the user, never bundled
The repo is public and CI builds the IPA, so `libgcam_jni.so` is NOT in git (`.gitignore`: `*.so`, `*.apk`) nor in the
bundle. Settings > GCam 6.3 SABRE (exact) > "Import Google Camera 6.3 library..." (SwiftUI fileImporter) takes the .so
or the GCam 6.3.017 APK (`sabre63_libimport.cpp`: ZIP central directory, stored / deflate (zlib) entry
`lib/arm64-v8a/libgcam_jni.so`), checks md5 6e0c8ea2fa3a28e2f913458ea2b0bc16 and installs it to
`Application Support/gcam63/libgcam_jni.so` (excluded from backup). Status line: "Library: installed (md5 OK)" /
"not installed" / "wrong file (md5 ...)". Without it nothing is processed and the app says the library is not
imported. The engine and the finishing read
it from that path (Config::gcam63_lib_path) and check the md5 again. PC test: tools/gcam63_sabre/test_libimport.cpp
(.so, stored-entry APK, wrong file: OK; the deflate path needs zlib, not on this PC).

## Wiring
Swift `TuningParams.gcam63_*` (CameraModel.swift, Settings sections "GCam 6.3 SABRE", "Robustness", "Robustness
mask", "Robustness stress test" in CameraView.swift) -> tuning dict (+ `gcam63_sabre_jpeg` = exportFormat == .jpg) ->
SRBridge.mm ApplyTuningParams (Config fields, the imported library path, the bundled `sabre63_alu.bin`) ->
`processDNGs`: `hhsr::process_burst_gcam63_sabre_paths` (DNGs read like the reference: LibRaw + TIFF tags);
`processRawFrames`: `ProcessRawFramesGcam63Sabre` -> `hhsr::process_burst_gcam63_sabre_capture` (u16 buffers + the
capture's AsShotNeutral / NoiseProfile / BlackLevel / WhiteLevel / ExposureTime / ISO). If the engine cannot run (non-
BGGR, missing resources, Metal failure) nothing is saved; SRBridge `gcam63LastFailure` / `gcam63LastReportName`.
Frames: the first 8 in the given order, frame 0 = base (the reference: sorted file names).

## Design (bit-identical on any GPU)
* CPU stages = the reference's C++ (`cpu/`, copied with `namespace sabre63`, see "Changes to the copied files"):
  DNG read, mean signal level, EstimateSnr, tuning, TileLayout, uniforms (`shot.cpp`), noise LUT, unblocker, alignment
  (`core/gcam63_align.cpp`, the app's copy = the reference's + the contraction pragma), resolve demosaic + blend + u16.
  Compiled with `-ffp-contract=off -fno-fast-math` (project.yml) and `#pragma clang fp contract(off)`.
* GPU passes = Metal compute kernels over plain buffers (`gpu/Sabre63Kernels.metal`), bodies in dual-language headers
  `gpu/sb_base.h`, `gpu/sb_gpu_model.h`, `gpu/sb_passes.h`. No textures, samplers, render targets or hardware fp16
  conversion: every rule of the reference's GPU model (gpu.h) is software, exact, in 32-bit float + 64-bit integers:
  * fp16 export / blend round-toward-zero, unorm8/10 export: bit operations (`sb_f2h`, `sb_to_unorm8/10`);
  * texture coordinates: `((double)u*n - 0.5)*256` rounded to even, as an exact 64-bit integer (`sb_fixcoord`);
  * fragment tex coords (`gpu::frag_tc`, double RTZ) are tabulated on the CPU per column / row;
  * fp16 bilinear (align, truncate, 20-bit truncate, round up to 17 bits), unorm8/10 bilinear (integer sum + the
    measured fixed->float tables), fp32 LUT bilinear (29-bit floor, ties-toward-zero): 64-bit integer forms;
  * GPU sqrt / rsqrt / rcp = correctly rounded value (integer square roots / division) + the measured +-1 ulp
    deviations; exp2 = (float)exp2((double)x) via Q62 fixed point (+ 2 listed exceptions) + measured deviations.
    The tables are `Resources/gcam63/sabre63_alu.bin` (91 MB, version 2, memory-mapped, no-copy MTLBuffer), built
    from the reference's gpu_tables + this GPU's exp2 for POSITIVE arguments (`tools/gcam63_sabre/exp2_pos_probe.py`; tables kept in scratchpad/sabre_port_work/exppos; the reference
    assumed correct rounding there, but the GPU deviates in binades 103..126 and, by the fractional part, above 1;
    merge taps with an indefinite quantised covariance reach it) by `tools/gcam63_sabre/make_alu_blob.cpp`, which
    also PROVES the functions equal the model on all 2^32 float inputs (0 mismatches each). NB: 91 MB is above
    GitHub's 50 MB warning size (below the 100 MB limit); it is our own measured data;
  * every `a*b+c` of the reference is two separately rounded operations (`sb_mad`); min / max follow std::min/max.
  * **Merge kernel distance, Google's rule** (found by scratchpad/g63fix/mergeoracle.py: sabre63_fast's GCam-identical
    merge GLSL run on this PC's GPU on the engine's exact merge inputs, intermediates + accumulators vs this model):
    the GPU compile evaluates the cross term `((ox * oy) * cz) * 2` of the FIRST tap row (y = -1) as
    `ox * (oy * cz)` and the other rows as `(ox * oy) * cz`; the rest of the merge is the reference's order without
    fusion. With it every fp16 accumulator equals the GPU's after every frame (burst12 1x, 73 M values x 8 frames),
    and the old 1x image residual (3-5 values per burst) is gone.
  * ALU blob version 3: version 2 stored the 24 positive-exp2 slot ints at header ints 48..71, overrunning the 256-byte
    header into UNORM8 filter entries q = 0..7 (they read 13..20 x 2^-149 instead of q / 65280). Harmless at 1x
    (quarter-texel positions give q in steps of 16) but the full2x merge's dilate-weight fetch hits q = 4: that was the
    whole full2x residual (910 values, max 225). The slot table now lives after the up slots (header int 6 = its
    offset); make_alu_blob checks the filter tables survive byte for byte.
  * **Kernel covariance (guide pass), Google's rule** (found by scratchpad/sabre63_fast): GCam's
    `transpose(R)*diag(l1,l2)*R` is evaluated by the GPU compiler as `rr00 = fma(e1y*l2, e1y, (e1x*l1)*e1x)`,
    `rr11 = fma(e2y*l2, e2y, (e2x*l1)*e2x)`, `rr01 = e1x*fma(e1y, l2, -(e1y*l1))` (exact fma, `sb_fma`). The
    reference sabre63_repro used unfused sums there — its only residual vs Google (a few values per million).
* Metal: `sabre63_metal.mm` compiles `sabre63_metal_src.h` (= the .metal with its headers inlined, generated by
  `tools/gcam63_sabre/gen_metal_src.py`; `build.sh` fails if it is stale) at run time with `fastMathEnabled = NO`
  (+ `mathMode = safe`, precise functions on iOS 18 SDKs) and the source's `fp contract(off)` pragmas. Shared-storage
  buffers, one serial compute encoder per command buffer.
* GPU self-check (`EngineOptions::verify_stride`, default every 4099th texel): after each pass the CPU recomputes
  sample texels with the C++ build of the same headers from the GPU's own inputs and compares bits
  (`EngineResult::verify_*`, printed to the log). On the phone this is the runtime proof that Metal rounds as IEEE.
* Streaming / RAM: all frames u16 on the device (needed by the merge), guides / baseref (fp16), per-frame
  covariance (packed RGB10) and dilated weights; merge + normalise in output bands (256 rows), resolve per band with a
  9-row look-ahead, DNG strips written as they are resolved. Measured device peak (PC mirror): 12 MP 1x 397 MB, 2x
  417 MB, + ALU blob 44 MB (mapped) + host ~100 MB (LibRaw decode, aligner pyramid). JPEG mode keeps the u16 merge
  (72 MB / 290 MB) and the finishing port adds its own (332 MB peak measured for 1x). Well under 2 GB.

## Files
| file | role |
|---|---|
| `sabre63_engine.{h,cpp}` | orchestration (= the reference's main()), bands, resolve, outputs, self-check |
| `sabre63_device.h` | device interface; `sabre63_metal.{h,mm}` Metal device; PC: `tools/gcam63_sabre/shim_device.cpp` |
| `gpu/*` | the kernels (dual-language) — the single source of the GPU passes |
| `sabre63_metal_src.h` | GENERATED: the kernels as a string for run-time compilation |
| `sabre63_alu.h` | ALU blob loader (mmap) |
| `sabre63_io.{h,cpp}` | Adobe DNG writer (streaming), source-tag reader, PNG writer |
| `sabre63_app.{h,cpp}` | app glue (hhsr::Config, DNG paths / captured frames, JPEG, fallback) |
| `sabre63_finish_glue.{h,cpp}` | finishing metadata + `gcam63_finish_to_jpeg` call |
| `cpu/*` | the reference's CPU stages (+ `noise_z.h` generated, `md5.h`, `uniforms.h`) |
| `cpu/stress.{h,cpp}`, `cpu/stress_logf_hard.h` | the stress test (GCam's alignment-corruption hook); the table is generated by `tools/gcam63_sabre/gen_logf_hard.cpp` |

### Changes to the copied files (cpu/, all same results)
`namespace sabre63`; contraction pragmas; `libdata.h`: md5 check of libgcam_jni.so (6e0c8ea2fa3a28e2f913458ea2b0bc16),
no `exit()` (flag `bad`), `release()`; `uniforms.h` = gllog.h's DrawUniforms without the trace reader (missing -> 0);
`unblocker.cpp`: debug getenv removed; `noise_unb.cpp`: the 4096 normal draws from `noise_z.h` (generated by
`tools/gcam63_sabre/gen_noise_z.cpp` from the reference's own PolarNormal; removes the libm `log`), per-frame `Aligner`;
`resolve_demosaic.cpp`: row-range entry points (band processing, image row offset).

## PC mirror and tests (tools/gcam63_sabre)
`bash tools/gcam63_sabre/build.sh [OUT]` (MinGW-w64 g++; kernel TUs without -mfma: MinGW aligned-AVX spills crash on
16-byte thread stacks). `sabre63_pc.exe --burst DIR --mode 1x|full2x --alu Resources/gcam63/sabre63_alu.bin
[--ref REFDIR] [--masks --out DIR] [--dng F] [--band N]`: compares image / normalised texture / masks while streaming.
`run_matrix.sh` (vs sabre63.exe), `run_gt_matrix.sh` (vs Google: gcam63_sabre.exe + `gt_to_ref.py`),
`stress_gt.sh P SIGMA` (stress test vs Google: `make_stress_harness.py` + `cmp_flows.py`), `gen_logf_hard.exe`,
`sabre63_jpeg_pc.exe` (engine -> finishing -> JPEG + DNG), `check_dng.py`, `make_alu_blob.exe`, `gen_noise_z.exe`.

## Robustness controls (Settings, `Config::gcam63_robustness`, `gcam63_rob_*`, `RobustnessTuning`)
"Robustness" off = no rejection: the rejection texture is 0 everywhere (the reject pass is skipped), so dilate gives
weight 1 (code 255) and the accumulate / merge / normalise / resolve run unchanged and exact; the masks are all merged.
Tuning: every value < 0 in Config = GCam's own value (the Swift side sends -1 when a slider equals its default), so
defaults are bit-identical (checked: burst12 1x, defaults vs the untuned build: identical). Inventory of everything
that drives the robustness path (GCam value or per-shot formula; exposed control):
| value | GCam | used in | control |
|---|---|---|---|
| colour_difference_multiplier.x (RGB) | constant libgcam 0x16eda8 (0.15) | rejection distance | absolute, default 0.15 |
| colour_difference_multiplier.y (green-only) | constant 0x16edac (1.5) | rejection distance | absolute, default 1.5 |
| green-only trigger ratio | shader constant 3 (`gvar > 3 * gvn`) | guide | absolute, default 3 |
| extra_motion_robustness_boost | constant 0x16f1f0 (6) | rejection | absolute, default 6 |
| motion_robustness_boost_variance_threshold | constant 0x16f1f4 (25) | rejection | absolute, default 25 |
| extra_motion_robustness_motion_threshold | (2016 / guide width) x constant 0x16f1f8 (1e-4) per shot | rejection | the factor, default 1e-4 |
| unblocker_reduction_threshold | (2016 / guide width) x constant 0x1705e0 (1e-4) per shot | rejection | the factor, default 1e-4 |
| unblocker scale / offset | constants 0x170b60 (0.2) / 0x170800 (0.45) | unblocker (CPU) | absolute |
| dilate divisor | shader constant 3 | dilate | absolute, default 3 (6 -> (1 + w) / 2) |
| noise-estimates LUT | Monte-Carlo of the gain-scaled DNG noise model, per shot | guide (green-only test, tensor noise), rejection | multiplier x1 |
| accumulated_weight_scale | frame-count table (15 for 4..15 frames), per shot | accumulate, alpha (demosaic blend) | multiplier x1 |
| force_reference_color_rgb | snr <= 10, per shot | guide | not exposed |
| alignment tile size | SNR curve (16 / 32 / 64), per shot | flow | not exposed |
| unblocker_scale (uniform), noise_texture_scale_bias, borders | fixed geometry | — | not exposed (not tuning) |
Checked on the PC mirror (tools/gcam63_sabre/results_tuning.log, burst12 1x): robustness off -> rejection 0 and
dilated weight 255 everywhere, accumulated mask 119 everywhere (= all 7 comparison frames), 71 % of image values change;
dilate divisor 6 -> rejection unchanged, dilated weight = (255 + w3) / 2 within 0.5 code wherever w3 > 0; reset ->
identical to the exact path. `sabre63_pc --no-robustness`, `--set name=value` (mult_rgb, mult_green, green_ratio,
boost, boost_var, motion_factor, unb_factor, unb_scale, unb_offset, dilate_div, noise_mult, wscale_mult).

## Stress test: GCam 6.3's own alignment-corruption hook, exact (`cpu/stress.{h,cpp}`, `Config::gcam63_stress*`)
Settings "GCam 6.3 SABRE (exact)" > "Robustness stress test (Google's alignment corruption)" (default off), sliders
"Corrupted tile fraction" (default 20 %) and "Vector noise sigma (px)" (default 1.0) = Google's two flags 1:1, reset
button. When on, SABRE runs twice on the SAME corrupted flow (the hook's RNG restarts per run, so both runs corrupt
bit-identically; the PC mirror checks it): robustness ON -> `<stem>_stress_robustON.dng` (the main Photos asset; the
masks, if "Save robustness mask", are this run's), robustness OFF -> `<stem>_stress_robustOFF.dng` (an extra asset);
JPEG mode: `<that stem>.gcam63.jpg` each through the finishing. ON uses the robustness tuning sliders (defaults =
exact GCam); OFF = no rejection. PC: `sabre63_pc --stress P SIGMA [--flow-dump DIR] [--dng F]`.

Derivation (libgcam_jni.so 6.3.017; vaddr = Ghidra address - 0x100000; Ghidra project C:/Users/valen/ghidra_re/proj63):
* where: CreateAlignTexture (vaddr 0x144e57c), called per ALTERNATE frame (7 calls for 8 frames; the base frame has
  none), on the float alignment buffer (Halide, dims x = tile column, y = tile row, c = dx / dy / ..., gray px) BEFORE
  ConvertAlignmentHalide (0x1464318: the 3x3 median + uv scaling + fp16 flow texture). Our point: `Aligner::align`
  between `align_frame` and `to_flow_texture`.
* enable / values: two absl `Flag<float>` globals, names stripped (help = ""), default 0.0f (generator 0x144e4b4 /
  0x144e564): p = 0x1ad11f8, sigma = 0x1ad1270, read by absl GetFlag (0x169dc14) at 0x144e5e0 / 0x144e5f4 (skip the
  hook if p <= 0 and sigma <= 0) and 0x144e774 / 0x144e784. Never set by the app (command-line debug flags).
* RNG: function statics = libc++ `std::minstd_rand` (u64 state 0x1b7cd10, x = x * 48271 mod (2^31 - 1)),
  `uniform_real_distribution<float>(0, 1)` (b at 0x1b7cd00) and `normal_distribution<float>(0, 1)` (stddev 0x1b7cd08,
  cached-value flag 0x1b7ccec, value 0x1b7ccf8), all set by the static initialiser _INIT_454 (0x14503bc: state 1,
  1.0f, 1.0f, flag 0). Seeded ONCE at library load, never reseeded: the state runs on across frames and shots of the
  process. The app starts each run fresh (= Google's process on its first shot, = the ground truth).
* order: tile rows outer, tile columns inner; per tile: u = (float)(x - 1) * 2^-31 (ucvtf, constant 0x30000000), then
  `u * 1.0f + 0.0f`; if u < p: dx = ((N * 1) + 0) * 64 + dx, then dy the same with the next N; then ALWAYS
  dx = sigma * ((N * 1) + 0) + dx, dy likewise (four normals consumed even when sigma = 0). N = polar method:
  a = 2u1 - 1, b = 2u2 - 1 (u = (float)(x - 1) * 2^-31, computed u + u then + -1), s = a*a + b*b (separate fmul /
  fadd) until 0 < s <= 1, f = sqrtf((logf(s) * -2) / s), returns a*f and caches b*f. No fused multiply-adds anywhere
  (checked instruction by instruction, 0x144e800..0x144edd8).
* logf: the ground truth (emulator) evaluates the library's logf as (float)log((double)s) with CPython's math.log =
  the UCRT log. `stress_logf`: (float)std::log((double)s), except within 2^-45 |log s| of a float rounding midpoint,
  where the UCRT result comes from `cpu/stress_logf_hard.h` (1395 entries, `tools/gcam63_sabre/gen_logf_hard.cpp`).
  Proven equal to the UCRT on ALL 2^30 floats in (0, 1], also with two other double logs (x87 long double; UCRT +-2
  ulp perturbed), so any accurate libm (Apple's) gives the ground truth's values.
* ground truth: `tools/gcam63_sabre/make_stress_harness.py` copies the gcam63_sabre tool's harness and adds
  `--stress P SIGMA`: it overwrites S0 after each of the four GetFlag calls and runs _INIT_454 first (the emulator
  does not run the library's static initialisers: state 0 -> the polar loop never ends). `stress_gt.sh P SIGMA`
  runs it and compares flow textures (Google's 7 uploads vs ours), image and masks.

## Results
PC mirror = the app's engine with Sabre63Kernels.metal compiled as C++ (msl_shim); the GPU self-check (Metal-branch
kernels vs the C++ build of the same headers) reported 0 differing texels in every run.
* vs the reference program sabre63.exe (before the kernel-covariance rule; `results_vs_sabre63_repro.log`):
  burst4 / 9 / 11 / 12, 1x and full2x: image, normalised texture (1x), rejection, dilate and accumulated masks
  BIT-IDENTICAL (8/8 runs). Band size independent (burst9 1x with 77-row bands: identical).
* vs GOOGLE (gcam63_sabre.exe ground truth, `results_vs_google.log`, final build: covariance rule + merge cross-term
  rule + ALU blob v3): image (rect A), rejection, dilate and accumulated masks and mask PNGs BIT-IDENTICAL on burst4 /
  9 / 11 / 12 1x and burst9 full2x (5/5; 146.3 M image values at full2x).
  History: before the merge cross-term rule 1x differed in 3-5 values per burst (22 of 73 M fp16 accumulators off by
  1 ulp in burst12); before blob v3 full2x differed in 910 values (max 225, wrong UNORM8 q = 0..7 dilate weights).
  Diagnosis tools (scratchpad/g63fix, not in the repo): dump_inputs.cpp (every merge input of the engine), model_dll.cpp
  (this model with intermediates, ctypes), mergeoracle.py / hyp_prod.py / f2x/dbg2.py (the GCam-identical merge GLSL of
  sabre63_fast on this GPU with intermediates; per-tap hypothesis search).
* vs sabre63.exe now (`results_vs_sabre63_repro_final.log`): masks still identical everywhere; the image differs
  exactly where sabre63.exe deviates from Google (its unfused covariance and merge order): 1x 0 / 104 / 112 / 124
  values (burst11 / 12 / 4 / 9), full2x burst9 1358 values (= sabre63.exe vs Google).
* Stress test vs GOOGLE (`results_stress_vs_google.log`, `stress_gt.sh`, burst12 1x): p 0.2 / sigma 1, p 0 / sigma 2.5,
  p 0.5 / sigma 0: the 7 uploaded flow textures (1.37 M fp16 values), image and masks BIT-IDENTICAL to Google's own
  hooked run in all three; the robustness-OFF run sees bit-identical flows. (p 0.2 / sigma 1 changes ~99 % of the flow
  values; after GCam's 3x3 median only 0.4-1.4 % of tiles stay > 10 px off.)
* JPEG (sabre63_jpeg_pc = the app's 1x path: AE before the engine, rect-B buffer + crop, RAISR 2x): burst12 1x
  9185985 B, byte-identical to GCam's FinishShot on its rect-B buffer (scratchpad/gf63_work/orcB_b12_1x/gcam_rectb_a.jpg).
* Mask PNGs: 15/15 pixel-identical to post.py's encoding of Google's masks (burst12 1x and burst9 full2x;
  `cmp_masks_png.py`, run by `run_gt_matrix.sh`).
* JPEG end to end (burst12 1x): engine -> gcam63_finish_to_jpeg (CPU backend) -> 8064 x 6048 JPEG, deterministic;
  the Adobe DNG check (`check_dng.py`): layout OK and pixels identical to the engine's u16.
* Library importer: .so, stored-entry APK and wrong file behave as specified (`test_libimport.cpp`).

## Not compile-verified (no Mac here)
2026-12-03 (SABRE-only app): the rewritten SRBridge.{h,mm} (failure report, provenance plumbing), CameraModel.swift /
CameraView.swift (Settings reduced to the SABRE sections, no fallback), project.yml (FUZEFRAME_GIT_SHA define),
sabre63_metal.mm's fuller NSError text. sabre63_app.cpp is g++-syntax-checked with and without -D__APPLE__; the JPEG
provenance insertion is PC-tested (tools: scratchpad t_provenance).
2026-12-02 additions: the stress-test UI (CameraView.swift toggle / slider / reset, CameraModel.swift fields, coding
keys, tuning dict, save flow: main asset <stem>_stress_robustON.dng, extra asset _robustOFF), SRBridge.mm keys,
sabre63_app.cpp (double run, rect-B JPEG path; syntax-checked with g++ -D__APPLE__), cpu/stress.cpp under Apple clang
(no contraction pragmas verified on PC only), the regenerated Metal source (merge cross-term rule, blob v3 slot
offset) under Apple's Metal compiler, project.yml (+ cpu/stress.cpp).
Also the robustness controls in CameraModel.swift / CameraView.swift / SRBridge.mm (core files syntax-checked with g++).
`sabre63_metal.mm` (MTLCompileOptions, bridging casts, ARC assumed like wr_metal.mm), the run-time compilation of
`sabre63_metal_src.h` by Apple's Metal compiler (MSL 2.4: 64-bit `long`/`ulong`, `metal::fma`, constant->thread struct
copies, `ull` literals), `sabre63_alu.h` mmap path, `sabre63_io.cpp` zlib path, `sabre63_app.cpp` (only syntax-checked
with g++), SRBridge.mm changes, CameraModel.swift / CameraView.swift changes, project.yml blocks. On-device unknowns:
whether Apple's GPU flushes fp32 subnormals (the kernels avoid relying on them) and contraction behaviour — the GPU
self-check reports both. `sabre63_libimport.cpp` deflate path (zlib), the Settings importer UI.
