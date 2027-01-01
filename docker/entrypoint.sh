#!/usr/bin/env bash
set -euo pipefail

# Ensure writable temp caches for any arbitrary non-root UID:GID (e.g., CI host UID 1001).
mkdir -p "${HOME:-/tmp/bench-home}" "${MPLCONFIGDIR:-/tmp/matplotlib}" "${XDG_CACHE_HOME:-/tmp/cache}" "${TORCH_HOME:-/tmp/torch}" 2>/dev/null || true

if [[ $# -eq 0 ]]; then
  exec vision-bench --help
fi

if [[ "$1" == "vision-bench" ]]; then
  exec "$@"
fi

exec vision-bench "$@"
