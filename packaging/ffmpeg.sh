#!/usr/bin/env bash
# Build the decode-only LGPL ffmpeg that the desktop archives bundle. It resolves the
# static dav1d in PKG_CONFIG_PATH for software AV1 decoding; configure stops when dav1d is
# not there, so the archive cannot silently ship an ffmpeg that cannot read AV1.
# Usage: packaging/ffmpeg.sh <ffmpeg-source-dir> <prefix> [jobs]
set -euo pipefail

source_dir=${1:?usage: packaging/ffmpeg.sh <ffmpeg-source-dir> <prefix> [jobs]}
prefix=${2:?usage: packaging/ffmpeg.sh <ffmpeg-source-dir> <prefix> [jobs]}
jobs=${3:-$(nproc)}

cd "$source_dir"
./configure \
  --prefix="$prefix" \
  --disable-gpl \
  --disable-version3 \
  --disable-nonfree \
  --disable-libx264 \
  --disable-libx265 \
  --disable-libxvid \
  --disable-libxavs \
  --disable-libxavs2 \
  --disable-libdavs2 \
  --disable-libfdk-aac \
  --disable-libsmbclient \
  --enable-libdav1d \
  --disable-doc \
  --disable-htmlpages \
  --disable-manpages \
  --disable-podpages \
  --disable-txtpages
make -j"$jobs"
make install
