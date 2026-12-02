#!/usr/bin/env bash
# Stress test vs GOOGLE: Google's own SABRE (emulated) with its own alignment-corruption hook enabled
# (make_stress_harness.py), vs sabre63_pc --stress (the robustness-ON run): flow textures, image, masks; then the
# robustness-OFF run must see bit-identical flows. GT intermediates (~1 GB) are deleted after the comparison.
# usage: bash tools/gcam63_sabre/stress_gt.sh P SIGMA [burst] [BUILD_DIR] [WORK_DIR]
set -u
P="$1"; S="$2"; B="${3:-burst12}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BUILD="${4:-$HERE/build}"; WORK="${5:-$HERE/work}"
PY="${PYTHON:-python}"
tag="${B}_1x_p${P}_s${S}"
W="$WORK/stress_$tag"; gd="$W/gt"; rd="$W/ref"; fd="$W/flows"
free_mb=$(df -BM /c | tail -1 | awk '{print $4}' | tr -d M)
if [ "$free_mb" -lt 37376 ]; then echo "$tag: SKIPPED (C: ${free_mb} MB free)"; exit 1; fi
rm -rf "$W"; mkdir -p "$gd/_work_$tag" "$fd" "$W/gflows"
[ -f "$WORK/stressemu/run_sabre.py" ] || "$PY" -I "$HERE/make_stress_harness.py" "$WORK/stressemu"
export GCAM63_LIB="${GCAM63_LIB:-C:/Users/valen/ghidra_re/lib63/libgcam_jni.so}"
"$PY" -I "$WORK/stressemu/run_sabre.py" "C:/Users/valen/Downloads/$B" "$gd/_work_$tag" --frames 8 --dump all --stress "$P" "$S" > "$W/gt.log" 2>&1
grep -a "STRESS\|Run returned" "$W/gt.log"
cp "$gd/_work_$tag"/passes/flowtex_upload*_f*.npy "$W/gflows/" 2>/dev/null
"$PY" -I "$HERE/gt_to_ref.py" "$gd" "$rd" || { echo "GT failed"; exit 1; }
mkdir -p "$rd/app"
"$BUILD/sabre63_pc.exe" --burst "C:/Users/valen/Downloads/$B" --mode 1x --alu "$ROOT/Resources/gcam63/sabre63_alu.bin" --ref "$rd" \
    --masks --out "$rd/app" --stress "$P" "$S" --flow-dump "$fd" | grep -v "\[ *[0-9]*%\]"
echo "rc=${PIPESTATUS[0]}"
"$PY" -I "$HERE/cmp_flows.py" "$W/gflows" "$fd"
read OW OH WW HH NF WS < "$rd/app/ours_meta.txt"
"$PY" -I "$HERE/cmp_masks_png.py" "$rd/app" "$rd" "$WS" "$NF"
rm -rf "$W"
