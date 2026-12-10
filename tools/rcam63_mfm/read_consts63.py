"""Reads the RCam 6.3.017 robustness scalars from librcam_jni.so (file offset == vaddr, libdata.h) once.
usage: python -I read_consts63.py <librcam_jni.so>"""
import hashlib, struct, sys
b = open(sys.argv[1], 'rb').read()
print('md5', hashlib.md5(b).hexdigest())
def f32(a): return struct.unpack_from('<f', b, a)[0], struct.unpack_from('<I', b, a)[0]
def movz(a):
    ins = struct.unpack_from('<I', b, a)[0]
    bits = ((ins >> 5) & 0xffff) << (16 * ((ins >> 21) & 3))
    assert (ins & 0x7f800000) == 0x52800000, hex(ins)   # MOVZ (32-bit)
    return struct.unpack('<f', struct.pack('<I', bits))[0], bits, ins
for name, a in [('kColorDiffRgb', 0x16eda8), ('kColorDiffGreen', 0x16edac), ('kMotionBoost', 0x16f1f0),
                ('kMotionBoostVar', 0x16f1f4), ('kMotionThresh', 0x16f1f8), ('kUnblockerReduction', 0x1705e0),
                ('kFlowScaleRef', 0x170718), ('kUnblockerScale', 0x170b60), ('kUnblockerOffset', 0x170800),
                ('kMissingMslSignal', 0x170700)]:
    v, bits = f32(a)
    print('%-22s 0x%06x  %.9g  bits 0x%08x' % (name, a, v, bits))
v, bits, ins = movz(0x144c650)
print('%-22s 0x%06x  %.9g  bits 0x%08x  (movz ins 0x%08x)' % ('kForceRgbSnr', 0x144c650, v, bits, ins))
