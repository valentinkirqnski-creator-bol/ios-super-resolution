#!/usr/bin/env bash
# Vendors MoltenVK (Vulkan on Metal, Apache-2.0) into vendor/MoltenVK for the RawLens engines
# (core/rawlens: MFSR and LK-R Lite run RawLens's own Vulkan compute code). Static xcframework
# + Vulkan headers from the official Khronos release. Run once before `xcodegen`.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENDOR="$HERE/../vendor"
DEST="$VENDOR/MoltenVK"
TAG="v1.4.2"

if [ -d "$DEST/MoltenVK/static/MoltenVK.xcframework" ]; then
  echo "MoltenVK already present at $DEST"
  exit 0
fi

mkdir -p "$VENDOR"
TMP="$(mktemp -d)"
echo "Downloading MoltenVK $TAG (iOS) ..."
curl -fsSL -o "$TMP/MoltenVK-ios.tar" \
  "https://github.com/KhronosGroup/MoltenVK/releases/download/$TAG/MoltenVK-ios.tar"
tar -xf "$TMP/MoltenVK-ios.tar" -C "$TMP"
rm -rf "$DEST"
mv "$TMP/MoltenVK" "$DEST"
rm -rf "$TMP" "$DEST/Docs" "$DEST/MoltenVK/dynamic"
echo "MoltenVK vendored at $DEST"
