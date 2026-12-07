#!/usr/bin/env bash
# Install the model weights from a checkout (OS10.7).
#
# A wrapper, not an implementation: the source, the lock, the checksums, the platform
# directory, the download and the atomic install all live in `subsmith.model_lock` and
# `subsmith.models`, the same code the app runs when it needs weights. A second copy here is
# how the two drift apart, and PR-001 was exactly that bug.
#
# Kept for a repository checkout and CI. An installed app has no scripts directory; it
# installs through `subsmith-cli models install`, which is this same code. In a checkout the
# command also regenerates `models.lock` from `models.toml` before installing.
#
#   scripts/fetch_models.sh                       install every pinned language, auto variant
#   scripts/fetch_models.sh --lang ko             one language
#   scripts/fetch_models.sh --mobile              the smaller detection model
#   scripts/fetch_models.sh --lock FILE           a test lock (subprocess tests)
#   scripts/fetch_models.sh --models-dir DIR      install somewhere other than the app dir
#   scripts/fetch_models.sh --force               replace a file whose bytes do not match
#   scripts/fetch_models.sh --print-models-dir    print the install directory and exit
#
# No model file is ever part of the repository.
set -euo pipefail

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "${script_dir}/.." && pwd)
python=${PYTHON:-python3}

if ! command -v "$python" >/dev/null 2>&1; then
  echo "fetch_models: $python is not on PATH; run this from the project environment" >&2
  exit 3
fi

# A checkout is not installed, so the package is importable only through its source tree.
export PYTHONPATH="${root}/src${PYTHONPATH:+:${PYTHONPATH}}"
cd -- "$root"

for argument in "$@"; do
  if [ "$argument" = "--print-models-dir" ]; then
    exec "$python" -m subsmith.models_cli dir
  fi
done

exec "$python" -m subsmith.models_cli install "$@"
