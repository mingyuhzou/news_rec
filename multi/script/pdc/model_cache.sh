#!/usr/bin/env bash
set -euo pipefail
# Never enable xtrace: the caller may provide private environment credentials.
set +x
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/build_env.sh"
exec "$PYTHON" "$ROOT/script/pdc/model_cache.py"
