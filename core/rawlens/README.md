# core/rawlens — RawLens MFSR and LK-R Lite engines

Vendored from the RawLens Android camera project (RawLens 2.0 refactor snapshot, Nov 2026),
which publishes these components under the **Apache License 2.0** (`LICENSE-APACHE-2.0`,
`NOTICE`). Only the Apache-2.0 tool modules are used here (`tools/sr-pipeline`,
`tools/lkr-lite`); none of RawLens's GPL-3.0 app code is included. TinyDNG keeps its MIT
licence (`tinydng/LICENSE`, `tinydng/miniz.LICENSE`).

The app enables them with `Config::rawlens_mfsr_enabled` / `rawlens_lkr_enabled`
(Settings → RawLens Engines); `core/rawlens_pipeline.cpp` is the app-side adapter.

| Directory | From RawLens | Notes |
| --- | --- | --- |
| `srp/` | `tools/sr-pipeline/src/main/cpp` (srp_context, srp_pipeline, srp_fft, srp_dng, srp_dispatch.h, shaders/*.comp) | Vulkan device/queue layer shared by both engines, MFSR compute shaders. Unchanged. |
| `srp/spv/` | compiled from `srp/shaders` | MFSR SPIR-V modules (`tools/rawlens_pc/gen_mfsr_spv.sh`), bundled in the app as the folder `spv`. |
| `mfsr/` | port of `tools/sr-pipeline/src/main/kotlin` (Main.kt merge, VulkanPipeline, MobileMerge, AlignGpu, ...) + the needed parts of `srp_jni.cpp` / `srp_host.cpp` | RawLens's MFSR control code rewritten from Kotlin to C++; GPU code unchanged. |
| `lkrl/` | `tools/lkr-lite/src/main/cpp` (all but `lkrl_jni.cpp`), shaders, `resources/prior` | LK-R Lite, unchanged. |
| `lkrl/gen/` | compiled from `lkrl/shaders` + `srp/shaders/align.comp` | SPIR-V as C arrays included by `lkrl_gpu.cpp` (`tools/rawlens_pc/gen_shaders.sh`). |
| `tinydng/` | `app/src/main/cpp/deps/tinydng` (MIT) | DNG reader used by `srp_dng` (PC harness; the app feeds frames from memory). |
| `host/lkrl_full_run.cpp` | `tools/lkr-lite/host` | RawLens's desktop LK-R runner, for the PC build. |

On the iPhone Vulkan is **MoltenVK** (static, `scripts/fetch_moltenvk.sh`, Apache-2.0). On a PC
the same code runs on the desktop Vulkan driver: `tools/rawlens_pc/CMakeLists.txt`.

Differences from RawLens's Android app: no learned LK-R prior (NNAPI-only there; the app runs
LK-R with `prior none`, as RawLens's desktop tools do), and the burst arrives through the app's
own raw loader (normalised, white-balance gains undone, 16-bit) instead of RawLens's capture path.
