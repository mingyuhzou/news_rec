#!/usr/bin/env bash
# 每个入口独立清理继承环境，不依赖旧终端的 export。
unset PYTHONHOME PYTHONPATH
source "$ROOT/script/pdc/runtime.sh"
PYTHON=/opt/python312/bin/python3.12
[[ -x "$PYTHON" ]] || { printf '缺少 /opt/python312/bin/python3.12\n' >&2; return 2; }
export PYTHON
case ":${PATH:-}:" in
  *:/opt/python312/bin:*) ;;
  *) export PATH="/opt/python312/bin:${PATH:-/usr/bin:/bin}" ;;
esac
export PYTHONPATH="$ROOT:$ROOT/rec/semantic"
export http_proxy="${http_proxy:-${HTTP_PROXY:-}}"
export https_proxy="${https_proxy:-${HTTPS_PROXY:-}}"
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
# 合并已有代理例外；部署相关域名由本地配置提供。
export NO_PROXY="${NO_PROXY:-},${no_proxy:-},localhost,127.0.0.1"
export no_proxy="$NO_PROXY"
# 旧容器可能继承无效的证书路径。prepare 可先引导安装
# certifi；build_env 再用指定 Python 的 certifi 设置有效 CA，绝不禁用校验。
unset REQUESTS_CA_BUNDLE CURL_CA_BUNDLE SSL_CERT_FILE
