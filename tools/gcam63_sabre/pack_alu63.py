"""Packs the GCam 6.3 SABRE ALU blob (sabre63_alu.bin version 3, 91 MB, the GPU-model tables of
core/gcam63/sabre/gpu/sb_gpu_model.h; git f2b29a7 Resources/gcam63/sabre63_alu.bin) into the app resource
Resources/gcam63/sabre63_alu.bin read by core/gcam63/sabre/sabre63_alu.h:

  robustness subset: the robustness passes (guide, base reference filter, rejection, dilate) use the UNORM8 / U8TOF
  tables, rcp / sqrt / rsqrt and exp2 of NON-POSITIVE arguments only (the rejection's exp2(min(-dist, 0))). The
  positive-exp2 tables (only the SABRE merge's taps reach them, 47 MB) are dropped: the blob ends at their old offset,
  followed by 24 ints of -1 (no positive up slot). Header ints 4 / 5 (positive diff / up bitmaps) point at the
  in-bounds negative-exp2 bitmaps and int 6 at the -1 slots, so even a stray positive call reads inside the blob.
  Header int 3 = the new size, int 7 = 0x31424f52 ("ROB1") marks the subset. Every other byte is the original's.

  container: "S63Z", u32 1, u32 inflated size, u32 CRC-32 of the inflated blob, u32 zlib size, zlib stream (level 9).
usage: python -I tools/gcam63_sabre/pack_alu63.py <sabre63_alu.bin v3 (91 MB)> <out.bin>"""
import struct, sys, zlib
full = open(sys.argv[1], 'rb').read()
h = list(struct.unpack_from('<64i', full, 0))
assert h[0] == 0x33364253 and h[1] == 0x31554c41 and h[2] == 3 and h[3] == len(full), 'not a version-3 sabre63 ALU blob'
SB_ALU_EXP_DIFF = 256 + 261136 + 523792 + 1024 + 1048576 * 2 + 2097152 * 4
expp_diff = h[4]
assert expp_diff > SB_ALU_EXP_DIFF + 25 * 1048576   # after the negative exp2 diff bitmaps + their up slots
raw = bytearray(full[:expp_diff]) + struct.pack('<24i', *([-1] * 24))
h[3] = len(raw)
h[4] = SB_ALU_EXP_DIFF
h[5] = SB_ALU_EXP_DIFF
h[6] = expp_diff
h[7] = 0x31424f52
struct.pack_into('<64i', raw, 0, *h)
raw = bytes(raw)
assert raw[256:expp_diff] == full[256:expp_diff]
z = zlib.compress(raw, 9)
hdr = b'S63Z' + struct.pack('<IIII', 1, len(raw), zlib.crc32(raw) & 0xffffffff, len(z))
open(sys.argv[2], 'wb').write(hdr + z)
print('wrote %s: %d bytes (inflated %d, from %d)' % (sys.argv[2], len(hdr) + len(z), len(raw), len(full)))
