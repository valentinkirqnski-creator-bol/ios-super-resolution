"""Ground truth for the stress test: copies the gcam63_sabre tool's emulation harness (app/run_sabre.py + app/emu, read
only) into OUT_DIR and adds `--stress P SIGMA` to the copy's run_sabre.py, which runs Google's own SABRE with Google's
own alignment-corruption hook (CreateAlignTexture, vaddr 0x144e57c) enabled:
  * runs the library's static initialiser _INIT_454 (0x14503bc) first: it seeds the hook's function statics
    (std::minstd_rand state = 1, uniform b = 1, normal stddev = 1, no cached normal); the emulator never runs it;
  * overwrites S0 right after each of the four absl GetFlag calls (0x144e5e0 / 0x144e5f4 / 0x144e774 / 0x144e784)
    with P (flag 0x1ad11f8, corrupted fraction) or SIGMA (flag 0x1ad1270). Nothing else of Google's code is changed.
usage: python -I make_stress_harness.py OUT_DIR [TOOL_APP_DIR]
then:  GCAM63_LIB=<libgcam_jni.so> python -I OUT_DIR/run_sabre.py <burst> <work> --frames 8 --dump all --stress P SIGMA
(tools/gcam63_sabre/stress_gt.sh does this and compares flow textures, image and masks with sabre63_pc --stress)."""
import os, shutil, sys

out = sys.argv[1]
src = sys.argv[2] if len(sys.argv) > 2 else r'C:\Users\valen\gcam63_sabre_tool\app'
os.makedirs(os.path.join(out, 'emu'), exist_ok=True)
for f in ('run_sabre.py', 'post.py', 'dngwrite.py'):
    shutil.copy(os.path.join(src, f), os.path.join(out, f))
for f in os.listdir(os.path.join(src, 'emu')):
    if f.endswith('.py'):
        shutil.copy(os.path.join(src, 'emu', f), os.path.join(out, 'emu', f))
p = os.path.join(out, 'run_sabre.py')
s = open(p, encoding='utf-8').read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)


rep("""    ap.add_argument('--msl', default='gcam', help="mean_signal_level: 'gcam' (shipped measurement) or 'missing'")""",
    """    ap.add_argument('--msl', default='gcam', help="mean_signal_level: 'gcam' (shipped measurement) or 'missing'")
    ap.add_argument('--stress', type=float, nargs=2, metavar=('P', 'SIGMA'),
                    help="GCam's own alignment-corruption debug hook (CreateAlignTexture 0x144e57c) with flags P / SIGMA")""")
rep("""    t1 = time.time()
    log('calling SabreProcessor::Run ...')""", """    if a.stress:
        from unicorn.arm64_const import UC_ARM64_REG_S0
        sp_, ss_ = a.stress
        cnt = {'p': 0, 's': 0}

        def put(v, key):
            def f():
                se.e.uc.reg_write(UC_ARM64_REG_S0, struct.unpack('<I', struct.pack('<f', v))[0])
                cnt[key] += 1
            return f
        se.observe(0x144E5E4, put(sp_, 'p'))
        se.observe(0x144E5F8, put(ss_, 's'))
        se.observe(0x144E778, put(sp_, 'p'))
        se.observe(0x144E788, put(ss_, 's'))
        se.call(0x14503BC)   # _INIT_454: the hook's statics (the emulator runs no static initialisers)
        st_ = struct.unpack('<Q', se.rd(0x1B7CD10, 8))[0]
        ub_, sd_ = struct.unpack('<f', se.rd(0x1B7CD00, 4))[0], struct.unpack('<f', se.rd(0x1B7CD08, 4))[0]
        log('STRESS statics after _INIT_454: minstd state %d, uniform b %r, normal stddev %r, cached flag %d'
            % (st_, ub_, sd_, se.rd(0x1B7CCEC, 1)[0]))
        log('STRESS hook: corrupted fraction p = %r, sigma = %r' % (sp_, ss_))
    t1 = time.time()
    log('calling SabreProcessor::Run ...')""")
rep("""    dumper.finish(sret, timg, alignbuf)""", """    if a.stress:
        log('STRESS flag reads overwritten: p %d, sigma %d' % (cnt['p'], cnt['s']))
    dumper.finish(sret, timg, alignbuf)""")
open(p, 'w', encoding='utf-8').write(s)
print('stress harness in', out)
