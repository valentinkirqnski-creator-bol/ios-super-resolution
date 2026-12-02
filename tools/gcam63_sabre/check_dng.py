"""Checks an Adobe-layout DNG written by the SABRE engine: IFD0 = RGB preview + colour tags, SubIFD = 3-sample 16-bit
LinearRaw (no ExtraSamples), and (optionally) that the raw pixels equal a u16 RGB dump (sabre63_jpeg_pc --rgb).
usage: python -I check_dng.py <file.dng> [<rgb.u16>] [<preview.png>]"""
import struct, sys
import numpy as np
p = sys.argv[1]
b = open(p, 'rb').read()
assert b[:4] == b'II*\x00', 'not little-endian TIFF'
SZ = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8, 11: 4, 12: 8}
def ifd(off):
    n = struct.unpack_from('<H', b, off)[0]
    e = {}
    for i in range(n):
        code, typ, cnt = struct.unpack_from('<HHI', b, off + 2 + 12 * i)
        size = SZ[typ] * cnt
        vo = off + 2 + 12 * i + 8 if size <= 4 else struct.unpack_from('<I', b, off + 2 + 12 * i + 8)[0]
        raw = b[vo:vo + size]
        fmt = {1: 'B', 2: 's', 3: 'H', 4: 'I', 5: 'I', 7: 'B', 9: 'i', 10: 'i', 11: 'f', 12: 'd'}[typ]
        n2 = cnt * (2 if typ in (5, 10) else 1)
        e[code] = raw if typ == 2 else struct.unpack('<%d%s' % (n2, fmt), raw)
    return e
i0 = ifd(struct.unpack_from('<I', b, 4)[0])
sub = ifd(i0[330][0])
print('IFD0: NewSubfileType', i0[254], 'preview', i0[256], i0[257], 'samples', i0[277], 'DNGVersion', i0[50706])
print('IFD0 colour tags:', sorted(c for c in i0 if c >= 50700 or c in (271, 272, 274)))
print('SubIFD:', 'type', sub[254], 'size', sub[256], sub[257], 'bps', sub[258], 'photometric', sub[262], 'spp', sub[277],
      'black', sub[50714], 'white', sub[50717], 'crop', sub[50720], 'ExtraSamples' if 338 in sub else 'no ExtraSamples')
assert sub[262] == (34892,) and sub[277] == (3,) and 338 not in sub and sub[258] == (16, 16, 16)
W, H = sub[256][0], sub[257][0]
data = b''.join(b[o:o + c] for o, c in zip(sub[273], sub[279]))
img = np.frombuffer(data, '<u2')
assert img.size == W * H * 3
if len(sys.argv) > 2:
    ref = np.fromfile(sys.argv[2], '<u2')
    print('raw pixels vs rgb dump:', 'IDENTICAL' if np.array_equal(ref, img) else 'DIFFERENT (%d)' % int((ref != img).sum()))
if len(sys.argv) > 3:
    from PIL import Image
    pw, ph = i0[256][0], i0[257][0]
    pv = np.frombuffer(b[i0[273][0]:i0[273][0] + pw * ph * 3], np.uint8).reshape(ph, pw, 3)
    Image.fromarray(pv).save(sys.argv[3])
print('OK')
