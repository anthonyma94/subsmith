#!/usr/bin/env bash
# Build both container images and check the runtime contract each one promises.
# Neither image embeds the CUDA runtime; the CUDA image provisions the pinned wheels on
# demand from the lock it ships. Uses docker by default; set CONTAINER_RUNTIME=podman on a
# rootless build host.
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

# Neither image may bake in the CUDA runtime: no CUDA wheels and no cuBLAS/cuDNN library.
# Each image's wheel carries the lock beside the module, matching the checkout's file.
host_lock_sha=$(sha256sum cuda.lock | cut -d' ' -f1)
for image in "$cpu" "$cuda"; do
  packages=$("$runtime" run --rm --entrypoint sh "$image" -c \
    'pip list --format=freeze 2>/dev/null | grep -i -E "^nvidia-(cublas|cudnn)" || true')
  if [ -n "$packages" ]; then
    echo "image_smoke: $image carries CUDA packages: $packages" >&2
    exit 1
  fi
  libraries=$("$runtime" run --rm --entrypoint sh "$image" -c \
    "find /opt/app /usr/lib /lib -xdev \( -name 'libcublas*' -o -name 'libcudnn*' \) -print 2>/dev/null || true")
  if [ -n "$libraries" ]; then
    echo "image_smoke: $image carries CUDA libraries: $libraries" >&2
    exit 1
  fi
  image_lock_sha=$("$runtime" run --rm --entrypoint python "$image" -c \
    'import hashlib; from subsmith.cuda_runtime import cuda_lock_path; print(hashlib.sha256(cuda_lock_path().read_bytes()).hexdigest())')
  if [ "$image_lock_sha" != "$host_lock_sha" ]; then
    echo "image_smoke: $image packaged cuda.lock hashes to $image_lock_sha, expected $host_lock_sha" >&2
    exit 1
  fi
done

# The CUDA image installs the pinned runtime on demand, without a GPU on the build host,
# and the libraries land under the data root.
"$runtime" run --rm --entrypoint sh "$cuda" -c '
  set -e
  subsmith-cli --home /app models install --cuda
  test -n "$(find /app/data/runtime -name libcublas.so.12 -print -quit)"
  test -n "$(find /app/data/runtime -name libcudnn.so.9 -print -quit)"
'

echo "image_smoke: pass"
