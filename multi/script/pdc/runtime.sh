#!/usr/bin/env bash
# External local settings are optional for ordinary training.
set +x
_runtime_config="${NEWS_REC_LOCAL_CONFIG:-$ROOT/.local/runtime.sh}"
if [[ -f "$_runtime_config" ]]; then
  # Quietly load trusted local shell settings; don't forward credential-bearing diagnostics.
  source "$_runtime_config" >/dev/null 2>&1 || {
    printf '加载私密运行时配置失败，请在私密终端检查文件语法。\n' >&2
    return 2
  }
elif [[ -n "${NEWS_REC_LOCAL_CONFIG:-}" ]]; then
  printf '指定的本地配置不存在，请检查 NEWS_REC_LOCAL_CONFIG。\n' >&2
  return 2
fi
unset _runtime_config
