#!/bin/bash
# Usage: bash experiments/17_hyplora/run.sh <variant> [GPU] [SEED]
# AdvTest finetuning with santa_ft.py from exp 12 ft_temp005's pretraining (CodeT5 + Poincare, seed 42), test on AdvTest
# test with the dev-best epoch. Variants: hyplora, lora (Euclidean control); compare with exp 16 full (see santa_ft.py and README.md).
# Results -> results/17_hyplora/<variant>[_s<SEED>]/{dev_history.json,eval_test.json}; logs runs/xml/santa_ft_logs/.
set -e
SANTA="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$SANTA"
V=${1:?variant}; export CUDA_VISIBLE_DEVICES=${2:-0}; SEED=${3:-42}
TAG=$V; [[ $SEED != 42 ]] && TAG=${V}_s$SEED
PY="$SANTA/.venv/bin/python -W ignore"; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=$SANTA/runs/xml/santa_ft/17_hyplora/$TAG; R=$SANTA/results/17_hyplora/$TAG; L=$SANTA/runs/xml/santa_ft_logs
mkdir -p $R $L
# hyplora's fp32 hyperbolic branch keeps several full-width tensors per adapted layer for backward and OOMs a 47 GB GPU
# at bs 128 on its own (2026-11-26); gradient checkpointing keeps bs 128 (same in-batch negatives as lora).
EXTRA=""; [[ $V == hyplora ]] && EXTRA="--grad_ckpt 1"
for try in 1 2 3 4 5; do   # shared GPUs: on failure (OOM) wait for memory, then resume from last.pt
  $PY santa_ft.py --variant $V --out $OUT --seed $SEED $EXTRA >>$L/17_hyplora.$TAG.train.log 2>&1 && break
  echo "[$(date)] attempt $try failed"; [[ $try == 5 ]] && exit 1
  until (( $(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.free --format=csv,noheader,nounits) >= 30000 )); do sleep 120; done
done
cp $OUT/dev_history.json $R/
[[ -f $R/eval_test.json ]] || $PY santa_ft.py --variant $V --eval_only $OUT/best.pt --split test \
  --results $R/eval_test.json >> $L/17_hyplora.$TAG.test.log 2>&1
echo "[$(date)] DONE $TAG"; cat $R/eval_test.json
