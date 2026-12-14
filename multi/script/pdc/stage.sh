#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/script/pdc/env.sh"
cd "$ROOT"
stage="${1:-help}"
[[ $# == 0 ]] || shift
if [[ "$stage" != help ]]; then
  exec 9<"$ROOT"
  flock -n 9 || { printf '已有阶段在运行，请勿并行操作同一目录。\n' >&2; exit 1; }
fi
unset AFS_UGI
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
distributed_train() {
  exec "$PYTHON" -m torch.distributed.run --nnodes=1 --rdzv_backend=static \
    --master_addr=127.0.0.1 --master_port="${NEWS_REC_MASTER_PORT:-29617}" \
    --nproc_per_node="${NPROC_PER_NODE:-8}" "$@"
}
case "$stage" in
  preprocess)
    "$PYTHON" "$ROOT/preprocessData.py" --skip-embedding "$@"
    distributed_train "$ROOT/encode_news.py" "$@" ;;
  raw-preprocess) exec "$PYTHON" "$ROOT/preprocessData.py" --skip-embedding "$@" ;;
  embed) distributed_train "$ROOT/encode_news.py" "$@" ;;
  sid) exec "$PYTHON" "$ROOT/rec/semantic/generate_code.py" "$@" ;;
  train-t5) distributed_train "$ROOT/rec/transformer/GR_T5.py" "$@" ;;
  train-decoder) distributed_train "$ROOT/rec/transformer/GR_Decoder.py" "$@" ;;
  train-transformer)
    program=$("$PYTHON" -c 'from config.transformer import ENTRYPOINTS, architecture; print(ENTRYPOINTS[architecture()])')
    distributed_train "$ROOT/$program" "$@" ;;
  eval-t5) distributed_train "$ROOT/script/pdc/evaluate.py" t5 "$@" ;;
  eval-decoder) distributed_train "$ROOT/script/pdc/evaluate.py" decoder "$@" ;;
  dpo-decoder) distributed_train "$ROOT/rec/transformer/DPO_Decoder.py" "$@" ;;
  help) printf '阶段: preprocess, raw-preprocess, embed [--sample N], sid, train-transformer, train-t5, train-decoder,\neval-t5 CHECKPOINT, eval-decoder CHECKPOINT,\ndpo-decoder --checkpoint CHECKPOINT\n' ;;
  *) printf '未知阶段: %s\n' "$stage" >&2; exit 2 ;;
esac
