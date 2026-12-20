# RCam 8.4.167 finishing (JPEG output)

The merged image + the base frame's metadata and raw + the 8.4 library -> the final JPEG, byte-identical to the 8.4
library's own finishing (FinishImage -> FinishRaw -> ProcessRaw CPU path -> WriteJpgToMemory). Our own clean-room C++17
on the CPU; every table, constant and training set is read from the user-imported `the 8.4 library` (8.4.167, md5
f5e5c600084a1f5cbd2214ad9884e179) at run time (`f84_lib.*`). Nothing of the library is in this code or in the app.

## Use in this app
`core/rcam84_jpeg.h` (`rcam_finish_linear_dng`): the app's merged LinearRaw DNG (RCam 6.1 MFM or the Wronski merge)
is turned back into the merge input the finishing reads (interleaved camera RGB u16 at MFM levels: black = g * black,
white = g * white, g = max(16384 / (white + 1), 1)), the base frame (frame 0 of the burst, its metadata + raw) drives
the auto exposure, and `f84::finish84_to_jpeg` writes the JPEG at the merge size (no RAISR upscale):
1x = the sensor size, 2x grid = twice it, 2x lens crop on the 2x grid = twice the centre crop.
LumaDenoise and ChromaDenoise are off (`ShotMeta::nr_luma = nr_chroma = 0`): the merge has already removed the noise.
Settings > RCam 8.4 Finishing imports the library (core/rcam84/rcam84_libimport.h) and switches it on / off.

## Differences from the reference copy (all byte-identical results at the default values)
* `f84_par.h`: row-parallel loops (std::thread, at most 6 threads), only where every iteration writes its own rows
  and reads nothing another iteration writes: the bytes cannot depend on the thread count. No large stack objects
  (worker threads on iOS have 512 KB stacks).
* `ShotMeta::look_saturation / look_contrast / nr_luma / nr_chroma` (every value 1 = the library's finishing byte
  for byte): nr scales LumaDenoise's and ChromaDenoise's noise variances (0 = the denoisers see no noise = off).
* `finish84_to_jpeg(..., release_merge)`: the caller's interleaved merge is freed right after the planar copy (48 MP:
  290 MB less at the peak).
* `n84_opts.h` / `n84_opts.cpp`: the Low Light switches the AE code reads; `night` is always false here (the Low Light
  finishing sources are not part of this app), so the normal finishing runs unchanged.

Build with strict floating point (`-ffp-contract=off -fno-fast-math`, project.yml): the results are byte-exact only
without FMA contraction.
