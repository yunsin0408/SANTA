#!/bin/bash
# Usage: bash experiments/15_helm/run.sh <run> [GPU]
# Exp 15: replace CodeT5 with HELM-D (fully hyperbolic Lorentz decoder LM, 6 layers x 390, Wikipedia-pretrained;
# helm_backbone.py) and train it with SANTA's two stages as contrastive-only stages (HELM has no T5 span-infilling
# head, so MEP is dropped): CodeSearchNet python pretraining (10 epochs) -> AdvTest finetuning (12 epochs), batch 128,
# temperature 0.05, score = -Lorentz distance, best epoch by AdvTest valid MRR@100, then AdvTest test.
# Runs:
#   lr5e5     SANTA's learning rates: pretrain 5e-5, finetune 1e-5
#   lr2e4     HELM's own pretraining lr: pretrain 2e-4, finetune 4e-5
#   prep      convert the CodeT5-tokenized data to Llama-3.1 tokens (runs/xml/helm/data)
#   collect   print the results table
# Launch detached:
#   setsid nohup bash experiments/15_helm/run.sh lr5e5 0 > runs/xml/helm_logs/lr5e5.driver.log 2>&1 &
set -e
SANTA="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$SANTA"
RUN=${1:?run name}; export CUDA_VISIBLE_DEVICES=${2:-0}
PY="$SANTA/.venv/bin/python -W ignore"
D=$SANTA/experiments/15_helm
DATA=$SANTA/runs/xml/helm/data; OUT=$SANTA/runs/xml/helm/$RUN; R=$SANTA/results/15_helm/$RUN; L=$SANTA/runs/xml/helm_logs
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $L

case $RUN in
  lr5e5) LR_PT=5e-5; LR_FT=1e-5 ;;
  lr2e4) LR_PT=2e-4; LR_FT=4e-5 ;;
  prep)  $PY $D/prepare_data.py --out $DATA; exit ;;
  collect) $PY $D/collect.py; exit ;;
  *) echo "unknown run $RUN"; exit 1 ;;
esac
[[ -f $DATA/pretrain.pt && -f $DATA/finetune.pt ]] || { echo "run 'prep' first"; exit 1; }
mkdir -p $R
echo "RUN=$RUN LR_PT=$LR_PT LR_FT=$LR_FT bs=128 temp=0.05 q/p=50/256 pretrain 10 ep, finetune 12 ep" > $R/config.txt

# GPUs are shared: on failure (usually OOM) wait for free memory and rerun; every stage resumes from last.pt.
retry() {
  for try in 1 2 3 4 5; do
    "$@" && return 0
    echo "[$(date)] attempt $try failed; waiting for >= 20000 MiB free on GPU $CUDA_VISIBLE_DEVICES"
    until free=$(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.free --format=csv,noheader,nounits) \
      && (( free >= 20000 )); do sleep 120; done
  done
  return 1
}

echo "[$(date)] pretrain"
retry $PY $D/train_helm.py --data $DATA/pretrain.pt --init helm --out $OUT/pretrain --lr $LR_PT --epochs 10 \
  >> $L/$RUN.pretrain.log 2>&1
cp $OUT/pretrain/dev_history.json $R/dev_history_pretrain.json
[[ -f $R/eval_test_pretrain.json ]] || { echo "[$(date)] test (pretrain only)"; $PY $D/train_helm.py \
  --eval_only $OUT/pretrain/best.pt --split test --results $R/eval_test_pretrain.json >> $L/$RUN.test.log 2>&1; }

echo "[$(date)] finetune"
retry $PY $D/train_helm.py --data $DATA/finetune.pt --init $OUT/pretrain/best.pt --out $OUT/finetune --lr $LR_FT \
  --epochs 12 >> $L/$RUN.finetune.log 2>&1
cp $OUT/finetune/dev_history.json $R/dev_history_finetune.json
[[ -f $R/eval_test.json ]] || { echo "[$(date)] test"; $PY $D/train_helm.py \
  --eval_only $OUT/finetune/best.pt --split test --results $R/eval_test.json >> $L/$RUN.test.log 2>&1; }
echo "[$(date)] DONE"; cat $R/eval_test_pretrain.json $R/eval_test.json
