#!/usr/bin/env bash
set -euo pipefail
# Disable inherited tracing before handling any authentication.
set +x
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/script/pdc/runtime.sh"
case "${1:---dry-run}" in
  --dry-run|--submit) mode="${1:---dry-run}" ;;
  *) printf '用法: bash submit.sh [--dry-run|--submit] [--mind-zip /path/MINDlarge_train.zip]\n' >&2; exit 2 ;;
esac
if (( $# > 0 )); then shift; fi
input_args=()
if (( $# > 0 )); then
  if [[ $# != 2 || $1 != --mind-zip || ! -f ${2:-} ]]; then
    printf '请用 --mind-zip 指定存在的本地 MINDlarge_train.zip。\n' >&2; exit 2
  fi
  input_args=(--mind-zip "$2")
  printf '将随代码包携带 tmp/MINDlarge_train.zip；正式打包时校验 ZIP。\n'
fi
for key in PDC_IMAGE PDC_JOB_CONF PDC_QUEUE PDC_OUTPUT_PATH; do
  [[ -n "${!key:-}" ]] || { printf '缺少部署配置 %s；请设置环境变量或本地配置。\n' "$key" >&2; exit 2; }
done
[[ -f "$PDC_JOB_CONF" ]] || { printf '配置文件不存在\n' >&2; exit 2; }
cmd=(paddlecloud job train
  --job-name "${PDC_JOB_NAME:-news-rec}"
  --group-name "$PDC_QUEUE"
  --job-conf LOCAL_PRIVATE_JOB_CONF
  --job-version custom-framework --image-addr "$PDC_IMAGE"
  --file-dir CODE_ONLY_STAGING --start-cmd "bash script/pdc/start_manual.sh"
  --is-standalone 1 --k8s-trainers 1 --k8s-gpu-cards 8
  --k8s-priority "${PDC_PRIORITY:-normal}"
  --wall-time "${PDC_WALL_TIME:-24:00:00}"
  --job-scene debug --model-domain recommend --permission private)
printf '启动后仅等待，不安装、不拉取、不自动训练；平台 wall-time 默认24小时。\n'
printf '提交参数已从本地配置加载（不显示部署配置）；CLI追加代码包路径。\n'
if [[ "$mode" == --submit ]]; then
  env -u PYTHONHOME -u PYTHONPATH python3 "$ROOT/script/pdc/local_submit.py" \
    --reference "$PDC_JOB_CONF" ${input_args[@]+"${input_args[@]}"} -- "${cmd[@]}"
fi
