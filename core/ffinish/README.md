# FuzeFrame finishing (core/ffinish)

Merged linear RAW -> JPEG with no Google library and no Google data: our own code, our own numbers.
Settings > JPEG Finishing > FuzeFrame (default). It is tuned to look like Google Camera 8.4's JPEG, but it is
not bit-exact. For a byte-exact GCam JPEG, use "GCam 8.4" with the imported library (core/gcam84/finish).

## Stages (ff_finish.cpp)
1. **Linearise.** Camera RGB comes from the merge levels. White balance = 1 / AsShotNeutral. The colour matrix is the
   inverse of (DNG ColorMatrix x sRGB->XYZ), rows normalised.
   **Clipping:** each channel's real clip level is taken from the image (the highest spike of its histogram);
   iPhone 15 merges clip at about 0.85 of the declared white. Pixels near that level are pulled towards neutral.
   Without this, clipped whites turn magenta.
2. **Auto-exposure** on the 1/4-resolution image. The brightness key is 0.75 max + 0.25 min of linear RGB.
   - Short gain: maps the 99.5th percentile of the key to `ae_hi_target`.
   - HDR ratio: brings the centre-weighted log-mean key to `ae_mid_target`, clamped to 1..6.
3. **Local tone mapping.** Exposure fusion of 5 synthetic exposures, from the short gain up to short x HDR ratio:
   - Laplacian pyramid in the fusion tone domain, with Gaussian well-exposedness weights (`fuse_mu` / `fuse_sigma`).
   - Detail-level gains: `lc_fine` for levels 0-1, `lc_mid` for levels 2-3, `local_contrast` above.
   - Result: a log2 gain per 1/4-res pixel.
4. **Fast guided filter** (log gain vs log key, radius 4). Its coefficients are bilinearly upsampled and applied
   to every full-resolution pixel, so edges are kept.
5. **Display curve** per channel: a monotone cubic through 8 knots in log2(x).
6. **Colour:**
   - chroma gain by luma (`saturation`, `sat_shadow`, `sat_highlight`);
   - per-hue chroma gain `hs` and lightness `hl` over 6 sectors (R, Y, G, C, B, M).
7. **Sharpening** of display luma in three bands (Y-b1, b1-b2, b2-b4; b = [1 4 6 4 1] blurs), with coring and a
   limit.
8. **Baseline JPEG** with the standard tables of ITU-T T.81 Annex K. The Huffman tables and zig-zag order were
   checked equal to the ones GCam's encoder uses; the quantisation is IJG's standard tables at quality 95.

## How the numbers were chosen
The parameters were fitted on 5 bursts against GCam 8.4's own finishing of the same merges (denoise off, no RAISR):
- bursts 4, 6, 11 and 12 as 2x zoom crops at 2016 x 1512;
- burst 9 at 1x, 4032 x 3024.

What was compared:
- **Tone and colour:** CIE Lab colour difference at 1/16 scale, plus the 1/4-scale local detail of L*.
- **Sharpening:** the luma detail energy of each band at full resolution, matched to GCam's (within 4 %).

The harness is the PC tool ffh, in the session scratchpad.

Result: mean colour difference about 3.3 at 1/16 scale.
- Most of what remains is exposure per scene: about ±2.5 L*. GCam's AE is learned from its training data; ours is
  two rules.
- The rest is tone in large sunlit surfaces.

Time and memory on the PC:
- 12 MP: 0.87 s, 207 MB peak.
- 48 MP: 3.4 s.
- For comparison, the GCam finishing took 4 s at 12 MP (about 10 s at 48 MP) and 1.8 GB.
