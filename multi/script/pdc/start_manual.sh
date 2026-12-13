#!/usr/bin/env bash
# 普通任务仅等待；由用户主动启动准备或训练。
set -euo pipefail
printf '任务仅等待。请在项目根目录主动运行 bash script/pdc/run.sh。\n'
wait_pid=""
trap 'if [[ -n "$wait_pid" ]]; then kill "$wait_pid" 2>/dev/null || true; fi; exit 0' TERM INT
while true; do
  sleep 3600 &
  wait_pid=$!
  wait "$wait_pid"
  wait_pid=""
done
