#!/usr/bin/env bash
set +x
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  printf '用法: bash script/pdc/run.sh [--check | --prepare-only]\n默认: 准备环境和输入 → 预处理 → 八卡 embedding → SID → 八卡 T5。\n'
  exit 0
fi
source "$ROOT/script/pdc/env.sh"
cd "$ROOT"
exec "$PYTHON" "$ROOT/script/pdc/run_pipeline.py" "$@"
