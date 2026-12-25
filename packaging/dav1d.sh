#!/usr/bin/env bash
# Build the static dav1d that the bundled ffmpeg decodes AV1 with.
# Usage: packaging/dav1d.sh <dav1d-source-dir> <prefix> [jobs]
set -euo pipefail

source_dir=${1:?usage: packaging/dav1d.sh <dav1d-source-dir> <prefix> [jobs]}
prefix=${2:?usage: packaging/dav1d.sh <dav1d-source-dir> <prefix> [jobs]}
jobs=${3:-$(nproc)}

# MSYS2 exposes the mingw compiler as gcc, not as plain cc.
if [ -z "${CC:-}" ] && command -v gcc >/dev/null 2>&1; then
  export CC=gcc
fi

cd "$source_dir"
meson setup build \
  --prefix="$prefix" \
  --libdir=lib \
  --buildtype=release \
  --default-library=static \
  -Denable_tools=false \
  -Denable_tests=false
ninja -C build -j"$jobs"
ninja -C build install
