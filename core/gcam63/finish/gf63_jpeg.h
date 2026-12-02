// GCam 6.3.017 write_jpg_to_memory reproduction (byte-exact), streaming over 16-row MCU strips: the encoder of
// gcam63_finish_repro/gjpeg.cpp (JFIF 1.02, baseline, 4:2:0, quality-scaled standard tables read from the
// library, 16-bit fixed-point RGB->YCbCr, h2v2 box with alternating bias, LL&M integer DCT, round-half-up
// quantisation, DC-copy dummy blocks) without materialising full-size planes (48 MP: ~0.4 MB working set).
#pragma once
#include <cstdint>
#include <vector>

#include "gf63_lib.h"

// rgb: interleaved 8-bit RGB, row stride 3 * w
void gf63_jpeg_encode(const Gf63LibConsts& K, const uint8_t* rgb, int w, int h, int quality, std::vector<uint8_t>& out);
