#!/bin/bash
# Usage: bash experiments/queue/cleanup_run.sh <exp12 TAG>
# After a finished exp 12 run (results/12_advtest_ablation/<TAG>/eval_test.json present), free disk: delete the
# intermediate checkpoint-N dirs of both stages and the optimizer/scheduler/rng files inside best_dev. Keeps the final
# model and best_dev weights (later runs finetune from pretrain/checkpoints/best_dev).
SANTA="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; T=${1:?TAG}
[[ -f $SANTA/results/12_advtest_ablation/$T/eval_test.json ]] || { echo "cleanup $T: not finished, skipped"; exit 0; }
for s in pretrain finetune; do
  C=$SANTA/runs/xml/advtest/$T/$s/checkpoints
  [[ -d $C ]] || continue
  rm -rf $C/checkpoint-*
  rm -f $C/best_dev/optimizer.pt $C/best_dev/scheduler.pt $C/best_dev/rng_state.pth
done
echo "cleanup $T: $(du -sh $SANTA/runs/xml/advtest/$T | cut -f1) left"
