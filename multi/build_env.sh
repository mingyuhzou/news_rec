#!/usr/bin/env bash
# 必须 source；不改变调用终端的 shell options，自动补齐下载工具。
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  printf '必须 source build_env.sh；直接 bash 执行不能保留当前终端环境。\n' >&2
  exit 2
fi

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || return 2
source "$ROOT/script/pdc/env.sh" || return 2
if [[ ! -x /opt/python312/bin/modelscope ]] || ! "$PYTHON" -c 'import certifi' >/dev/null 2>&1; then
  printf '自动安装 ModelScope 和证书依赖（不升级 torch）...\n'
  if ! (
    if [[ -n "${NEWS_REC_PIP_INDEX_URL:-}" ]]; then
      export PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL="$NEWS_REC_PIP_INDEX_URL"
      unset PIP_EXTRA_INDEX_URL
      export PIP_TRUSTED_HOST="${NEWS_REC_PIP_TRUSTED_HOST:-}"
    fi
    "$PYTHON" -m pip install --timeout 120 --retries 3 --only-binary=:all: \
      -c "$ROOT/requirements.txt" modelscope certifi
  ); then
    printf '下载工具准备失败，请查看上面的安装错误。\n' >&2
    return 2
  fi
fi
if ! _news_rec_ca="$("$PYTHON" -c 'import certifi; print(certifi.where())')"; then
  printf '无法读取 Python 3.12 certifi；请安装 certifi 后重新 source。\n' >&2
  unset _news_rec_ca
  return 2
fi
if [[ ! -f "$_news_rec_ca" || ! -r "$_news_rec_ca" ]]; then
  printf 'certifi CA 文件不存在或不可读: %s\n' "$_news_rec_ca" >&2
  unset _news_rec_ca
  return 2
fi
export REQUESTS_CA_BUNDLE="$_news_rec_ca"
export CURL_CA_BUNDLE="$_news_rec_ca" SSL_CERT_FILE="$_news_rec_ca"
unset _news_rec_ca
[[ -x /opt/python312/bin/modelscope ]] || { printf '安装后仍未找到 ModelScope CLI。\n' >&2; return 2; }
printf '当前终端环境已设置；每个新终端都必须重新 source build_env.sh。未下载模型或启动训练。\n'
