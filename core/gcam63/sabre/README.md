# GCam 6.3.017 SABRE, exact — app port (Metal) of scratchpad/sabre63_repro

Settings toggle **"GCam 6.3 SABRE (exact)"** (`Config::gcam63_sabre_enabled`): the whole burst through our reproduction
of Google Camera 6.3.017's SABRE (pre-alignment statistics, GCam 6.3 alignment, noise LUT, unblocker, guide, base
reference filter, rejection, dilate, accumulate, merge, normalise, resolve). It overrides every other merge engine.
Target: bit-identical to Google's run (gcam63_sabre.exe) and — before the kernel-covariance rule below — to the reference
program `scratchpad/sabre63_repro/build/sabre63.exe`.

STATUS 2026-12-02: engine complete; PC mirror (the Metal kernels compiled as C++) bit-identical, see "Results".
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
* JPEG output (`Config::gcam63_sabre_jpeg` = toggle on and export format JPG): the merge (kept in RAM) goes to the GCam
  6.3 finishing port `gcam63_finish_to_jpeg` (core/gcam63/finish; 1x: final = 2 x crop -> RAISR 2x -> 8064 x 6048;
  2x: no RAISR) -> `<stem>.gcam63.jpg`, which CameraModel.gcam63SabreJPEG picks up. FALLBACK (marked in
  sabre63_app.cpp / CameraModel.swift): if the finishing fails, `<stem>.gcam63_legacy.dng` (app layout) is written and
  the app's current JPEG export renders it.
* finishing crop: the engine's image is the reference's rect A (the whole view), GCam's merge buffer is rect B
  (rect A + tile padding). `fill_finish_meta` passes crop = whole buffer. If the finishing ever reads merge pixels
  outside rect A (borders), GCam would see padding we do not produce (the reference never produced rect B either).

## Google's library: imported by the user, never bundled
The repo is public and CI builds the IPA, so `libgcam_jni.so` is NOT in git (`.gitignore`: `*.so`, `*.apk`) nor in the
bundle. Settings > GCam 6.3 SABRE (exact) > "Import Google Camera 6.3 library..." (SwiftUI fileImporter) takes the .so
or the GCam 6.3.017 APK (`sabre63_libimport.cpp`: ZIP central directory, stored / deflate (zlib) entry
`lib/arm64-v8a/libgcam_jni.so`), checks md5 6e0c8ea2fa3a28e2f913458ea2b0bc16 and installs it to
`Application Support/gcam63/libgcam_jni.so` (excluded from backup). Status line: "Library: installed (md5 OK)" /
"not installed" / "wrong file (md5 ...)". Without it the toggle falls back to the other engines and the save
message says "Import the Google Camera 6.3 library in Settings to use GCam 6.3 SABRE". The engine and the finishing read
it from that path (Config::gcam63_lib_path) and check the md5 again. PC test: tools/gcam63_sabre/test_libimport.cpp
(.so, stored-entry APK, wrong file: OK; the deflate path needs zlib, not on this PC).

## Wiring
Swift `TuningParams.gcam63_sabre_enabled / gcam63_sabre_save_mask` (CameraModel.swift, Settings section "GCam 6.3 SABRE
(exact)" in CameraView.swift) -> tuning dict (+ `gcam63_sabre_jpeg` = enabled && exportFormat == .jpg) ->
SRBridge.mm ApplyTuningParams (Config fields, the imported library path, the bundled `sabre63_alu.bin`) ->
`processDNGs`: `hhsr::process_burst_gcam63_sabre_paths` (DNGs read like the reference: LibRaw + TIFF tags);
`processRawFrames`: `ProcessRawFramesGcam63Sabre` -> `hhsr::process_burst_gcam63_sabre_capture` (u16 buffers + the
capture's AsShotNeutral / NoiseProfile / BlackLevel / WhiteLevel / ExposureTime / ISO). If the engine cannot run (non-
BGGR, missing resources, Metal failure) the other engines run as before. Also `core/tuning_json.cpp` keys.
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
    The tables are `Resources/gcam63/sabre63_alu.bin` (43.8 MB, memory-mapped, no-copy MTLBuffer), built from the
    reference's gpu_tables by `tools/gcam63_sabre/make_alu_blob.cpp`, which also PROVES the four functions equal the
    reference's on all 2^32 float inputs (0 mismatches each);
  * every `a*b+c` of the reference is two separately rounded operations (`sb_mad`); min / max follow std::min/max.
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
`sabre63_jpeg_pc.exe` (engine -> finishing -> JPEG + DNG), `check_dng.py`, `make_alu_blob.exe`, `gen_noise_z.exe`.

## Results
See the bottom of this file (filled by the last test run).

## Not compile-verified (no Mac here)
`sabre63_metal.mm` (MTLCompileOptions, bridging casts, ARC assumed like wr_metal.mm), the run-time compilation of
`sabre63_metal_src.h` by Apple's Metal compiler (MSL 2.4: 64-bit `long`/`ulong`, `metal::fma`, constant->thread struct
copies, `ull` literals), `sabre63_alu.h` mmap path, `sabre63_io.cpp` zlib path, `sabre63_app.cpp` (only syntax-checked
with g++), SRBridge.mm changes, CameraModel.swift / CameraView.swift changes, project.yml blocks. On-device unknowns:
whether Apple's GPU flushes fp32 subnormals (the kernels avoid relying on them) and contraction behaviour — the GPU
self-check reports both. `sabre63_libimport.cpp` deflate path (zlib), the Settings importer UI.
