#!/bin/bash
# Exp 13: CodeT5 removed -- token points learned directly in the Poincare ball (facebookresearch/poincare-embeddings'
# manifold + RiemannianSGD), text = Einstein midpoint of its tokens; Euclidean bag (mean, squared distance) as control.
# AdvTest train -> AdvTest valid (model selection) -> AdvTest test. Cheap: ~1-3 GB GPU memory and 10-30 min per run.
# Usage: bash experiments/13_poincare_noencoder/run.sh [stage A|B|all] ; resumable (runs with eval_test.json skipped).
#   A: lr {1,3,10} x temperature {0.05,0.1} x geometry {poincare,euclidean}, d=768, 30 epochs, + BM25
#   B: best (lr, T) per geometry by dev MRR -> dims {16,64}, CSN SDA pretraining (10 epochs), seeds 43/44
set -e
SANTA="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$SANTA"
PY=$SANTA/.venv/bin/python; X=experiments/13_poincare_noencoder
R=results/13_poincare_noencoder; L=runs/xml/poincare_noencoder/logs; mkdir -p $R $L
[[ -d third_party/poincare-embeddings/hype ]] || git clone https://github.com/facebookresearch/poincare-embeddings.git \
  third_party/poincare-embeddings && git -C third_party/poincare-embeddings checkout -q dff101b5089a635a751aa45e3a6cb21670a3588e
#   D2: S1's subtoken configs at d=2 (for plotting the disk)
#   S1: tokenizer only -- stage A/B's best Poincare / Euclidean configs (d 768 and 16) with --tokenizer subtoken, + BM25
STAGE=${1:-all}; SLOTS=${SLOTS:-3}  # concurrent runs per GPU
read -ra GPU_LIST <<< "${GPUS:-0 1}"; NG=${#GPU_LIST[@]}

# job lines: "<tag> <args...>"; run with SLOTS per GPU on the GPUs in $GPUS (default "0 1")
run_jobs() {
  local i=0
  while read -r tag args; do
    [[ -z $tag || -f $R/$tag/eval_test.json ]] && continue
    echo "${GPU_LIST[$((i % NG))]} $tag $args"; i=$((i + 1))
  done | xargs -P $((NG * SLOTS)) -L 1 bash -c 'g=$0; t=$1; shift
    echo "[$(date)] start $t"; CUDA_VISIBLE_DEVICES=$g '"$PY"' '"$X"'/bag_poincare.py --tag $t "$@" > '"$L"'/$t.log 2>&1 \
      && echo "[$(date)] done $t" || echo "[$(date)] FAILED $t (see '"$L"'/$t.log)"'
}

if [[ $STAGE == A || $STAGE == all ]]; then
  [[ -f $R/bm25/eval_test.json ]] || $PY $X/bag_poincare.py --tag bm25 --mode bm25 > $L/bm25.log 2>&1
  for g in poincare euclidean; do for lr in 1 3 10; do for T in 0.05 0.1; do
    echo "${g:0:4}_d768_lr${lr}_t${T} --geometry $g --dim 768 --lr $lr --temperature $T --epochs 30"
  done; done; done | run_jobs
fi

if [[ $STAGE == B || $STAGE == all ]]; then
  for g in poin eucl; do
    best=$($PY - "$R" "$g" <<'EOF'
import json, sys, glob, os
R, g = sys.argv[1:]
rows = [(json.load(open(f))["best_dev_mrr"], os.path.basename(os.path.dirname(f)))
        for f in glob.glob(f"{R}/{g}_d768_lr*_t*/best_dev_finetune.json")]
print(max(rows)[1])
EOF
)
    echo "[$(date)] best $g config by dev: $best" >&2
    args=$(sed -E 's/.*_lr([0-9.]+)_t([0-9.]+)$/--lr \1 --temperature \2/' <<< "$best")
    geo=$([[ $g == poin ]] && echo poincare || echo euclidean)
    sfx=${best#*_d768_}
    for d in 16 64; do echo "${g}_d${d}_$sfx --geometry $geo --dim $d $args --epochs 30"; done
    echo "${g}_d768_${sfx}_csn --geometry $geo --dim 768 $args --epochs 30 --pretrain_epochs 10"
    for s in 43 44; do echo "${g}_d768_${sfx}_s$s --geometry $geo --dim 768 $args --epochs 30 --seed $s"; done
  done | run_jobs
fi

if [[ $STAGE == S1 ]]; then
  [[ -f $R/bm25_sub/eval_test.json ]] || $PY $X/bag_poincare.py --tag bm25_sub --mode bm25 --tokenizer subtoken \
    > $L/bm25_sub.log 2>&1
  for d in 768 16; do
    echo "poin_d${d}_lr3_t0.05_sub --geometry poincare --dim $d --lr 3 --temperature 0.05 --epochs 30 --tokenizer subtoken"
    echo "eucl_d${d}_lr10_t0.1_sub --geometry euclidean --dim $d --lr 10 --temperature 0.1 --epochs 30 --tokenizer subtoken"
  done | run_jobs
fi

#   D2: S1's subtoken configs at d=2 (for plotting the disk)
if [[ $STAGE == D2 ]]; then
  echo "poin_d2_lr3_t0.05_sub --geometry poincare --dim 2 --lr 3 --temperature 0.05 --epochs 30 --tokenizer subtoken
eucl_d2_lr10_t0.1_sub --geometry euclidean --dim 2 --lr 10 --temperature 0.1 --epochs 30 --tokenizer subtoken" | run_jobs
fi
$PY $X/collect.py
