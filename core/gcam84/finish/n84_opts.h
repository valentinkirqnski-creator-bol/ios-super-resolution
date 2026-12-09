// GCam 8.4.167 Night Sight finishing reproduction: the per-shot switches that turn the shared finishing code
// (gcam84_repro/finish/src) into the Night Sight variant.  Read by n84_ae_run.cpp / n84_ae_blob.cpp (our modified
// copies of f84_ae_run.cpp / f84_ae_blob.cpp); set by n84_finish.cpp.
#pragma once

namespace f84 {

struct NightOptions {
    bool night = false;          // false: exactly the normal finishing of gcam84_repro/finish
    // AeShotParams as the HDR+ shot passes them for Night Sight (SPEC.md): ux_mode 4 (see_in_the_dark),
    // relighting_expected false.  The FinishImage oracle uses 3 / true.
    int ux_mode = 4;
    bool relighting = false;
    // ChooseWbGains result (GCam AWB, AwbInfo) written into the base FrameMetadata: gains R, Gr, Gb, B, rgb2rgb
    // (row-major) and the AwbInfo method (1 = GCam AWB).
    float wb[4] = {1, 1, 1, 1};
    float ccm[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    int wb_method = 1;
    // sky processing (FinishRawParams+0xb11 = ux_mode 4 && ShotParams.optimize_sky, phenotype camera.cuttle.sky):
    // SegmentSky + DarkenSky in ProcessLowFrequency, Sky SNR + DenoiseSky + CompositeWithSkyMask in ProcessRaw.
    // Off on the Pixel 3 / blueline path (and in the oracle unless night84.py --sky).
    bool sky = false;
    const char* sky_dump_dir = nullptr;   // TEST: write the sky stage intermediates as .npy here
};

// process-wide switches (single-threaded use, as the rest of the finishing code)
NightOptions& night_options();

}  // namespace f84
