#!/bin/bash
# Usage: TAG=<name> GPU=<n> [env below] bash experiments/14_hyperbolic_codet5/run_hyp.sh
# One HyperbolicCodeT5 run (hyperbolic_t5.py) on the AdvTest track, with exp 12's ft_temp005 recipe -- the best
# Poincare run so far (test MRR 0.485): first-token pooling, Poincare score with poincare_scale 0.006, temperature 0.05,
# batch 128, q/p/l max len 50/256/35, CodeSearchNet python pretraining (SDA+MEP, 10 epochs, lr 5e-5) -> AdvTest
# finetuning (12 epochs, lr 1e-5), best checkpoint per stage by AdvTest valid MRR, test on AdvTest test.
# The only change vs ft_temp005 is the backbone: CodeT5 -> HypT5 (same weights; curvature inside the layers).
# Env:
#   KAPPA_INIT (0.0)   initial kappa~ of every sublayer; 0 = starts as exactly CodeT5
#   KAPPA_LEARN (True) | KAPPA_LR_MULT (10) | ATTN_SCORE (dist|dot) | PARTS (both|encoder)
#   PRETRAIN_FROM      tag of an exp 12 run (e.g. ft_temp005): reuse its Euclidean pretraining, so only the finetune
#                      stage is hyperbolic (the cheap probe)
#   GRAD_CKPT (1)      the fp32 (batch, heads, L, L) distance tensors need activation checkpointing at batch 128
#   SEED (42)
# Resumable: finished stages are skipped, an interrupted training stage resumes from its latest complete checkpoint-N.
# Results -> results/14_hyperbolic_codet5/$TAG/{best_dev_*,eval_test*,curvature_*}.json
set -e
SANTA="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY=$SANTA/.venv/bin/python
cd "$SANTA"
: "${TAG:?set TAG}"
seed=${SEED:-42}
export CUDA_VISIBLE_DEVICES=${GPU:-0} GRAD_CKPT=${GRAD_CKPT:-1}
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1   # transformers 4.35 resume path loads our own rng_state.pth
CSN=$SANTA/data/processed/code/python
ADV=$SANTA/data/xml/retrieval_advtest/advtest
OUT=$SANTA/runs/xml/hyp_codet5/$TAG; R=$SANTA/results/14_hyperbolic_codet5/$TAG; L=$SANTA/runs/xml/hyp_codet5_logs
mkdir -p $R $L
HYP_ARGS="--hyperbolic True --hyp_kappa_init ${KAPPA_INIT:-0.0} --hyp_kappa_learn ${KAPPA_LEARN:-True}
  --hyp_kappa_lr_mult ${KAPPA_LR_MULT:-10} --hyp_attn_score ${ATTN_SCORE:-dist} --hyp_parts ${PARTS:-both}"
SIM_ARGS="--pooling first --similarity poincare --poincare_scale 0.006 --temperature 0.05"
TRAIN_ARGS="--do_train --save_steps 1000 --save_total_limit 3 --per_device_train_batch_size 128
  --gradient_accumulation_steps 1 --bf16 True --q_max_len 50 --p_max_len 256 --l_max_len 35 --logging_steps 50
  --report_to none --seed $seed --train_n_passages 1 $SIM_ARGS $HYP_ARGS"
LEN_ARGS="--per_device_eval_batch_size 64 --q_max_len 50 --p_max_len 256 --topk 100"
{ echo "TAG=$TAG PRETRAIN_FROM=${PRETRAIN_FROM:-} GRAD_CKPT=$GRAD_CKPT"; echo "TRAIN_ARGS=$TRAIN_ARGS"; } \
  | tr -s ' \n' ' ' > $R/config.txt; echo >> $R/config.txt

best_dev() {  # <checkpoints dir> <results json>
  $PY xml_best_dev/evaluate_xml_finetune.py --model_path $1 --corpus_path $ADV/corpus.dev.jsonl \
    --query_path $ADV/queries.dev.jsonl --qrels_path $ADV/qrels.dev.tsv $LEN_ARGS --results_path $2
}
resume_arg() {  # latest complete checkpoint-N (a save cut short leaves one without weights)
  local last=$(for c in $(ls -d $1/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
    [[ -f $c/trainer_state.json && -f $c/model.safetensors ]] && echo $c; done | tail -1)
  [[ -n $last ]] && echo "--overwrite_output_dir --resume_from_checkpoint $last"
}
test_eval() {  # <model> <trec> <results json>
  (cd evaluate_xml && $PY index_xml.py --model_name_or_path $1 --corpus_path $ADV/corpus.test.jsonl \
    --query_path $ADV/queries.test.jsonl --trec_save_path $2 $LEN_ARGS \
    && $PY evaluate_xml.py --trec_save_path $2 --qrels_path $ADV/qrels.test.tsv --results_path $3)
}
curvature() {  # <model> <json> <log>
  [[ -f $2 ]] || $PY experiments/14_hyperbolic_codet5/diagnose.py --model_path $1 --out $2 > $3 2>&1 || true
}

if [[ -n ${PRETRAIN_FROM:-} ]]; then
  P=$SANTA/runs/xml/advtest/$PRETRAIN_FROM/pretrain/checkpoints   # Euclidean CodeT5 pretraining from exp 12
  [[ -d $P/best_dev ]] || { echo "no pretrained best_dev at $P"; exit 1; }
  for f in best_dev_pretrain eval_test_pretrain; do
    [[ -f $R/$f.json ]] || cp $SANTA/results/12_advtest_ablation/$PRETRAIN_FROM/$f.json $R/$f.json; done
else
  P=$OUT/pretrain/checkpoints
  if [[ ! -f $P/openmatch_config.json ]]; then
    echo "[$(date)] pretrain $(resume_arg $P)"
    $PY train_santa.py --output_dir $P --model_name_or_path Salesforce/codet5-base \
      --train_path $CSN/pretrain/python.jsonl --learning_rate 5e-5 --num_train_epochs 10 --use_generate True \
      --logging_dir $OUT/pretrain/logs $TRAIN_ARGS $(resume_arg $P) >> $L/$TAG.pretrain.log 2>&1
  fi
  if [[ ! -f $R/best_dev_pretrain.json ]]; then
    echo "[$(date)] best-dev pretrain"; best_dev $P $R/best_dev_pretrain.json > $L/$TAG.bestdev_pretrain.log 2>&1
  fi
  if [[ ! -f $R/eval_test_pretrain.json ]]; then
    echo "[$(date)] test (pretrain only)"
    test_eval $P/best_dev $OUT/retrieve/test_inference_pretrain.trec $R/eval_test_pretrain.json \
      > $L/$TAG.test_pretrain.log 2>&1
  fi
  curvature $P/best_dev $R/curvature_pretrain.json $L/$TAG.curvature_pretrain.log
fi

F=$OUT/finetune/checkpoints
if [[ ! -f $F/openmatch_config.json ]]; then
  echo "[$(date)] finetune $(resume_arg $F)"
  $PY train_santa.py --output_dir $F --model_name_or_path $P/best_dev --overwrite_output_dir \
    --train_path $CSN/finetune/python.jsonl --learning_rate 1e-5 --num_train_epochs 12 --use_generate False \
    --logging_dir $OUT/finetune/logs $TRAIN_ARGS $(resume_arg $F) >> $L/$TAG.finetune.log 2>&1
fi
if [[ ! -f $R/best_dev_finetune.json ]]; then
  echo "[$(date)] best-dev finetune"; best_dev $F $R/best_dev_finetune.json > $L/$TAG.bestdev_finetune.log 2>&1
fi
if [[ ! -f $R/eval_test.json ]]; then
  echo "[$(date)] test"
  test_eval $F/best_dev $OUT/retrieve/test_inference.trec $R/eval_test.json > $L/$TAG.test.log 2>&1
fi
curvature $F/best_dev $R/curvature_finetune.json $L/$TAG.curvature_finetune.log
echo "[$(date)] DONE"; cat $R/eval_test_pretrain.json $R/eval_test.json
