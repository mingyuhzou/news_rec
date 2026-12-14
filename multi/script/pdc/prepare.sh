#!/usr/bin/env bash
# 启动自动安装；也可在终端独立复用。
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/script/pdc/env.sh"
case "${1:---install}" in
  --check) mode=check ;;
  --install) mode=install ;;
  *) printf '用法: prepare.sh [--check|--install]\n' >&2; exit 2 ;;
esac
exec "$PYTHON" "$ROOT/script/pdc/run_pipeline.py" --environment "$mode"
