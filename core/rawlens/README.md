# core/rawlens — RawLens MFSR engine

Vendored from the RawLens Android camera project (RawLens 2.0 refactor snapshot, Nov 2026),
which publishes these components under the **Apache License 2.0** (`LICENSE-APACHE-2.0`,
`NOTICE`). Only the Apache-2.0 tool module `tools/sr-pipeline` is used here; none of RawLens's
GPL-3.0 app code is included. TinyDNG keeps its MIT licence (`tinydng/LICENSE`,
`tinydng/miniz.LICENSE`).

The app enables it with `Config::rawlens_mfsr_enabled` (Settings → Merge Engine → RawLens MFSR
Merge, tuning key `rawlens_mfsr`); `core/rawlens_pipeline.cpp` is the app-side adapter.

| Directory | From RawLens | Notes |
| --- | --- | --- |
| `srp/` | `tools/sr-pipeline/src/main/cpp` (srp_context, srp_pipeline, srp_fft, srp_dng, srp_dispatch.h, shaders/*.comp) | Vulkan device/queue layer, MFSR compute shaders. Unchanged. |
| `srp/spv/` | compiled from `srp/shaders` | MFSR SPIR-V modules (`tools/rawlens_pc/gen_mfsr_spv.sh`), bundled in the app as the folder `spv`. |
| `mfsr/` | port of `tools/sr-pipeline/src/main/kotlin` (Main.kt merge, VulkanPipeline, MobileMerge, AlignGpu, ...) + the needed parts of `srp_jni.cpp` / `srp_host.cpp` | RawLens's MFSR control code rewritten from Kotlin to C++ (the CLI's default `--tune app` path); GPU code unchanged. |
| `tinydng/` | `app/src/main/cpp/deps/tinydng` (MIT) | DNG reader used by `srp_dng` (PC harness; the app feeds frames from memory). |

On the iPhone Vulkan is **MoltenVK** (static, `scripts/fetch_moltenvk.sh`, Apache-2.0). On a PC
the same code runs on the desktop Vulkan driver: `tools/rawlens_pc/CMakeLists.txt` (`mfsr_run`).

Verified 2026-12-09 on burst9 at 2x: `mfsr_run` output is byte-identical to the RawLens CLI
(`--scale 2 --backend vulkan --kernel wronski --tune app`); the app adapter on the original
iPhone DNGs gives the same image (the app's DNG has black 0 instead of the CLI's 4096 pedestal;
residual after that mapping 8-15 / 65535 RMS, from the loader's noise estimate).

Differences from RawLens's Android app: the burst arrives through the app's own raw loader
(normalised, white-balance gains undone, 16-bit) instead of RawLens's capture path; reference =
frame 0.
