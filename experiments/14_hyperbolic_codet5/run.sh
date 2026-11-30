#!/bin/bash
# Usage: bash experiments/14_hyperbolic_codet5/run.sh <run> [GPU]
# Runs (all: exp 12 ft_temp005 recipe with the CodeT5 backbone swapped for HypT5; see README.md):
#   ftonly_k0     reuse ft_temp005's Euclidean pretraining; hyperbolic finetune, kappa~ starts at 0 (= CodeT5), learned
#   ftonly_k05    same, kappa~ starts at -0.5 (forced into curved space at the start), learned
#   full_k0       hyperbolic pretraining + finetuning from CodeT5, kappa~ starts at 0, learned
#   full_k05      same, kappa~ starts at -0.5
#   full_k05_dot  full_k05 with T5's dot-product attention scores (only aggregation + residuals hyperbolic)
#   test          CPU checks (math, kappa~=0 equals CodeT5, gradients, save/reload); no GPU
#   collect       print the results table
# Compare ftonly_* with ft_temp005's finetune (test 0.485, same pretraining) and full_* with ft_temp005 end to end.
# Launch detached:
#   setsid nohup bash experiments/14_hyperbolic_codet5/run.sh ftonly_k0 1 > runs/xml/hyp_codet5_logs/ftonly_k0.driver.log 2>&1 &
set -e
SANTA="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN=${1:?run name}; export GPU=${2:-0}
D=$SANTA/experiments/14_hyperbolic_codet5
mkdir -p $SANTA/runs/xml/hyp_codet5_logs
# GPUs are shared with other jobs: on failure (usually OOM) wait for free memory and rerun; every stage resumes.
retry() {
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  for try in 1 2 3 4 5; do
    env "$@" bash $D/run_hyp.sh && return 0
    echo "[$(date)] attempt $try failed; waiting for >= ${NEED_MIB:-30000} MiB free on GPU $GPU"
    until free=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits) \
      && (( free >= ${NEED_MIB:-30000} )); do sleep 120; done
  done
  return 1
}
case $RUN in
  ftonly_k0)    retry TAG=$RUN PRETRAIN_FROM=ft_temp005 KAPPA_INIT=0.0 ;;
  ftonly_k05)   retry TAG=$RUN PRETRAIN_FROM=ft_temp005 KAPPA_INIT=-0.5 ;;
  full_k0)      retry TAG=$RUN KAPPA_INIT=0.0 ;;
  full_k05)     retry TAG=$RUN KAPPA_INIT=-0.5 ;;
  full_k05_dot) retry TAG=$RUN KAPPA_INIT=-0.5 ATTN_SCORE=dot ;;
  test)         HF_HUB_OFFLINE=1 $SANTA/.venv/bin/python $D/test_hyperbolic_t5.py ;;
  collect)      $SANTA/.venv/bin/python $D/collect.py ;;
  *) echo "unknown run $RUN"; exit 1 ;;
esac
