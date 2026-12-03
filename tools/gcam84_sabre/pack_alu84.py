"""Packs the inflated ALU blob written by make_alu_blob84 (.raw) into Resources/gcam84/sabre84_alu.bin: the container of
core/gcam84/sabre/sabre84_alu.h ("S84Z", version 1, inflated size, CRC-32, zlib size) + a zlib stream (level 9).
usage: python -I tools/gcam84_sabre/pack_alu84.py <in.raw> <out.bin>"""
import struct, sys, zlib
raw = open(sys.argv[1], 'rb').read()
z = zlib.compress(raw, 9)
hdr = b'S84Z' + struct.pack('<IIII', 1, len(raw), zlib.crc32(raw) & 0xffffffff, len(z))
open(sys.argv[2], 'wb').write(hdr + z)
print('wrote %s: %d bytes (inflated %d)' % (sys.argv[2], len(hdr) + len(z), len(raw)))
