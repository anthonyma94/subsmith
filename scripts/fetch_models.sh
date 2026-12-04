#!/usr/bin/env bash
# Fetch and verify the on-screen recognition models (OS10.7).
#
# Installs the files pinned in scripts/models.manifest into the app data directory:
#   $SUBSMITH_MODELS_DIR/subsmith/models  when the variable is set
#   %LOCALAPPDATA%\subsmith\models        on Windows
#   ~/Library/Application Support/...     on macOS
#   $XDG_DATA_HOME/subsmith/models        on Linux (~/.local/share by default)
#
# Each file is downloaded beside its destination, checked against the pinned sha256 and
# size, and only then moved into place. A mismatch is refused: nothing unverified is
# installed and an existing file that does not match is left untouched. A second run with
# verified files already installed downloads nothing.
#
# No model file is ever part of the repository.
set -uo pipefail

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
manifest="${script_dir}/models.manifest"
models_dir=""
force=0
print_only=0

usage() {
  cat <<'USAGE'
usage: scripts/fetch_models.sh [--manifest FILE] [--models-dir DIR] [--force]
                               [--print-models-dir]

  --manifest FILE      pinned manifest (default: scripts/models.manifest)
  --models-dir DIR     install directory (default: the app data directory)
  --force              replace an installed file whose checksum does not match
  --print-models-dir   print the directory that would be used and exit
USAGE
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --manifest) manifest="${2:-}"; shift 2 ;;
    --models-dir) models_dir="${2:-}"; shift 2 ;;
    --force) force=1; shift ;;
    --print-models-dir) print_only=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "fetch_models: unknown argument $1" >&2; usage >&2; exit 2 ;;
  esac
done

default_models_dir() {
  if [ -n "${SUBSMITH_MODELS_DIR:-}" ]; then
    printf '%s\n' "${SUBSMITH_MODELS_DIR}"
    return
  fi
  case "$(uname -s)" in
    Darwin) printf '%s\n' "${HOME}/Library/Application Support/subsmith/models" ;;
    MINGW*|MSYS*|CYGWIN*) printf '%s\n' "${LOCALAPPDATA:-${HOME}/AppData/Local}/subsmith/models" ;;
    *) printf '%s\n' "${XDG_DATA_HOME:-${HOME}/.local/share}/subsmith/models" ;;
  esac
}

[ -n "$models_dir" ] || models_dir=$(default_models_dir)

if [ "$print_only" -eq 1 ]; then
  printf '%s\n' "$models_dir"
  exit 0
fi

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d' ' -f1
  else
    echo "fetch_models: neither sha256sum nor shasum is installed" >&2
    return 1
  fi
}

download() {
  source_url=$1
  target=$2
  case "$source_url" in
    file://*)
      file_path=${source_url#file://}
      # A Windows path arrives as file:///C:/... and cp wants C:/...
      case "$file_path" in
        /[A-Za-z]:/*) file_path=${file_path#/} ;;
      esac
      cp -- "$file_path" "$target"
      ;;
    https://*|http://*)
      curl -fsSL --retry 3 --retry-delay 2 -o "$target" "$source_url"
      ;;
    *)
      echo "fetch_models: refusing a url that is not https or file: $source_url" >&2
      return 1
      ;;
  esac
}

if [ ! -f "$manifest" ]; then
  echo "fetch_models: no manifest at $manifest" >&2
  exit 1
fi
mkdir -p "$models_dir" || exit 1

tmp=""
trap 'rm -f -- "${tmp:-}"' EXIT

while read -r sha size name url; do
  case "$sha" in
    ''|'#'*) continue ;;
  esac
  if [ -z "${url:-}" ] || [ -z "${name:-}" ] || [ -z "${size:-}" ]; then
    echo "fetch_models: malformed manifest line: $sha $size ${name:-} ${url:-}" >&2
    exit 1
  fi
  destination="${models_dir}/${name}"

  if [ -f "$destination" ]; then
    installed=$(sha256_of "$destination") || exit 1
    if [ "$installed" = "$sha" ]; then
      echo "cached ${name}"
      continue
    fi
    if [ "$force" -ne 1 ]; then
      echo "fetch_models: checksum mismatch for ${name}" >&2
      echo "  expected ${sha}" >&2
      echo "  found    ${installed}" >&2
      echo "  refusing to keep a file that is not the pinned model; delete it or pass --force" >&2
      exit 1
    fi
    echo "replacing ${name}: checksum mismatch"
  fi

  tmp=$(mktemp "${models_dir}/.${name}.XXXXXX") || exit 1
  if ! download "$url" "$tmp"; then
    echo "fetch_models: could not download ${url}" >&2
    exit 1
  fi
  actual=$(sha256_of "$tmp") || exit 1
  actual_size=$(wc -c < "$tmp" | tr -d ' ')
  if [ "$actual" != "$sha" ] || [ "$actual_size" != "$size" ]; then
    echo "fetch_models: checksum mismatch for ${name}" >&2
    echo "  expected ${sha} (${size} bytes)" >&2
    echo "  found    ${actual} (${actual_size} bytes)" >&2
    echo "  refusing to install a file that is not the pinned model" >&2
    exit 1
  fi
  mv -- "$tmp" "$destination" || exit 1
  tmp=""
  echo "installed ${name}"
done < "$manifest"

echo "models are verified in ${models_dir}"
