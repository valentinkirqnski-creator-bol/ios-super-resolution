#!/usr/bin/env bash
# Stress test vs GOOGLE (GCam 8.4.167): Google's own SabreProcessor::Run (emulated) with its own alignment-corruption
# debug hook enabled (ConvertAlignment 0x282c328; C:/Users/valen/gcam84_repro/sabre/tools/make_stress_harness84.py)
# vs (1) the reference program sabre84.exe --stress and (2) this PC mirror sabre84_pc --stress (the app's wiring):
# flow textures, merged image (rect A), rejection / dilate / accumulated masks, merge-count map; then (3) a robustness-OFF
# mirror run must see bit-identical corrupted flows. burst at 1x (sabre84 --mode 1x geometry, run84.py --zoom 1).
# usage: bash tools/gcam84_sabre/stress_gt84.sh P SIGMA [burst] [BUILD_DIR] [WORK_DIR]
# Disk: the ground truth (~110 MB, kept in WORK/gt_<tag> for re-runs; delete by hand) + ~210 MB of temporary outputs,
# deleted after the comparison. Skipped when C: has less than 37120 MB free.
set -u
P="$1"; S="$2"; B="${3:-burst12}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BUILD="${4:-$HERE/build}"; WORK="${5:-$HERE/work}"
REPRO="${SABRE84_REPRO:-/c/Users/valen/gcam84_repro/sabre}"
PY="${PYTHON:-C:/Users/valen/AppData/Local/Python/pythoncore-3.14-64/python.exe}"
SP_RUN=/c/Users/valen/AppData/Local/Temp/claude/b742f57fdf29e2e2/75d997e5-7f0e-41b3-bcd6-cbef711f0996/scratchpad
SRC_HARNESS="${SABRE84_HARNESS:-$SP_RUN/mopt84/h84m}"
export GCAM84_LIB="${GCAM84_LIB:-C:/Users/valen/AppData/Local/Temp/claude/b742f57fdf29e2e2/75d997e5-7f0e-41b3-bcd6-cbef711f0996/scratchpad/gcam84_sabre_run/apk/lib/libgcastartup.so}"
ALU="$ROOT/Resources/gcam84/sabre84_alu.bin"
tag="${B}_1x_p${P}_s${S}"
gt="$WORK/gt_$tag"; W="$WORK/tmp_$tag"
free_mb=$(df -BM /c | tail -1 | awk '{print $4}' | tr -d M)
if [ "$free_mb" -lt 37120 ]; then echo "$tag: SKIPPED (C: ${free_mb} MB free)"; exit 1; fi
mkdir -p "$WORK"
echo "== $tag"
if [ ! -f "$gt/merged_rgb_u16.npy" ]; then
  [ -f "$WORK/stressemu/run84.py" ] || "$PY" -I "$REPRO/tools/make_stress_harness84.py" "$SRC_HARNESS" "$WORK/stressemu"
  ( cd "$WORK/stressemu" && "$PY" -I run84.py "C:/Users/valen/Downloads/$B" "$gt" --zoom 1 --mopt real --dump masks \
      --stress "$P" "$S" > "$gt.out" 2>&1 )
fi
grep -a "STRESS\|Run returned" "$gt.out" | sed 's/ slice dims.*host 0x[0-9a-f]*;/;/'
rm -rf "$W"; mkdir -p "$W/ref/dump" "$W/ref/out" "$W/on" "$W/off"
echo "-- (1) reference sabre84.exe --stress $P $S"
SABRE84_DUMP_LIGHT=1 "$REPRO/build/sabre84.exe" --burst "C:/Users/valen/Downloads/$B" --mode 1x --lib "$GCAM84_LIB" \
    --out "$W/ref/out" --dump "$W/ref/dump" --stress "$P" "$S" --quiet > "$W/ref.log" 2>&1 || { echo "sabre84 failed"; cat "$W/ref.log"; }
"$PY" -I "$REPRO/tools/cmp_stress84.py" "$gt" --flows "$W/ref/dump" --masks "$W/ref/dump" --dng "$W/ref/out/${B}_1x_sabre84_merged_linear.dng"
rm -rf "$W/ref"
echo "-- (2) PC mirror sabre84_pc --stress $P $S (robustness ON)"
"$BUILD/sabre84_pc.exe" --burst "C:/Users/valen/Downloads/$B" --mode 1x --lib "$GCAM84_LIB" --alu "$ALU" --stress "$P" "$S" \
    --flow-dump "$W/on" --mask-dump "$W/on" --dng "$W/on/app.dng" | grep -v "\[ *[0-9]*%\]"
"$PY" -I "$REPRO/tools/cmp_stress84.py" "$gt" --flows "$W/on" --masks "$W/on" --dng "$W/on/app.dng"
rm -f "$W/on/app.dng"
echo "-- (3) PC mirror, robustness OFF: same corrupted flows?"
"$BUILD/sabre84_pc.exe" --burst "C:/Users/valen/Downloads/$B" --mode 1x --lib "$GCAM84_LIB" --alu "$ALU" --stress "$P" "$S" \
    --no-robustness --flow-dump "$W/off" | grep "stress\|ok:\|self-check"
n=0; same=0
for f in "$W/on"/flow_f*.npy; do
  n=$((n + 1)); cmp -s "$f" "$W/off/$(basename "$f")" && same=$((same + 1))
done
echo "robustness OFF run: $same/$n flow textures byte-identical to the ON run's"
rm -rf "$W"
