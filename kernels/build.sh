#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
output=${1:?usage: build.sh output-directory}
mkdir -p "$output"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for name in attention tail; do
    xcrun metal -O3 -c "$here/$name.metal" -o "$work/$name.air"
done
xcrun metallib "$work/attention.air" "$work/tail.air" -o "$output/whisper.metallib"
xcrun clang++ -std=c++17 -O2 -fobjc-arc -dynamiclib "$here/bridge.mm" -o "$output/libwhisper.dylib" \
    -framework Foundation -framework IOSurface -framework Metal
