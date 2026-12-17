#!/usr/bin/env bash
# Build both container images and check the runtime contract each one promises.
# Uses docker by default; set CONTAINER_RUNTIME=podman on a rootless build host.
set -euo pipefail

cd "$(dirname "$0")/.."
runtime=${CONTAINER_RUNTIME:-docker}
cpu=subsmith-image-smoke:cpu
cuda=subsmith-image-smoke:cuda

"$runtime" build -f Dockerfile.cpu -t "$cpu" .
"$runtime" build -f Dockerfile.cuda -t "$cuda" .

for image in "$cpu" "$cuda"; do
  "$runtime" run --rm "$image" --version | grep -q '^subsmith-cli '
  # The default command is the watch loop; --once runs one reconciling pass so the
  # smoke does not hang, and the image must declare that exact default.
  cmd=$("$runtime" image inspect --format '{{json .Config.Cmd}}' "$image")
  if [ "$cmd" != '["watch"]' ]; then
    echo "image_smoke: $image default command is $cmd, expected [\"watch\"]" >&2
    exit 1
  fi
  "$runtime" run --rm --entrypoint sh "$image" -c \
    'subsmith-cli --home /app settings init && mkdir -p /media && subsmith-cli --home /app watch --once /media'
  "$runtime" run --rm --entrypoint sh "$image" -c \
    'subsmith-cli --home /app settings init && subsmith-cli --home /app settings check'
  healthcheck=$("$runtime" image inspect --format '{{json .Config.Healthcheck}}' "$image")
  case "$healthcheck" in
    *subsmith-cli*status*) ;;
    *)
      echo "image_smoke: $image has no status healthcheck: $healthcheck" >&2
      exit 1
      ;;
  esac
done

# The CPU image must carry neither the CUDA wheels nor any cuBLAS/cuDNN library.
cpu_packages=$("$runtime" run --rm --entrypoint sh "$cpu" -c \
  'pip list --format=freeze 2>/dev/null | grep -i -E "^nvidia-(cublas|cudnn)" || true')
if [ -n "$cpu_packages" ]; then
  echo "image_smoke: CPU image carries CUDA packages: $cpu_packages" >&2
  exit 1
fi
cpu_libraries=$("$runtime" run --rm --entrypoint sh "$cpu" -c \
  "find /opt/app /usr/lib /lib -xdev \( -name 'libcublas*' -o -name 'libcudnn*' \) -print 2>/dev/null || true")
if [ -n "$cpu_libraries" ]; then
  echo "image_smoke: CPU image carries CUDA libraries: $cpu_libraries" >&2
  exit 1
fi

# The CUDA image must carry both wheels and both libraries.
cuda_packages=$("$runtime" run --rm --entrypoint sh "$cuda" -c \
  'pip list --format=freeze 2>/dev/null | grep -i -E "^nvidia-(cublas|cudnn)" || true')
for expected in nvidia-cublas-cu12 nvidia-cudnn-cu12; do
  if ! grep -q -i "^${expected}=" <<<"$cuda_packages"; then
    echo "image_smoke: CUDA image is missing package $expected" >&2
    exit 1
  fi
done
cuda_cublas=$("$runtime" run --rm --entrypoint sh "$cuda" -c \
  "find /opt/app /usr/lib /lib -xdev -name 'libcublas*' -print 2>/dev/null || true")
cuda_cudnn=$("$runtime" run --rm --entrypoint sh "$cuda" -c \
  "find /opt/app /usr/lib /lib -xdev -name 'libcudnn*' -print 2>/dev/null || true")
if [ -z "$cuda_cublas" ] || [ -z "$cuda_cudnn" ]; then
  echo "image_smoke: CUDA image is missing cuBLAS or cuDNN libraries" >&2
  exit 1
fi

echo "image_smoke: pass"
