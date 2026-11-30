# Exp 17: HypLoRA vs LoRA finetuning of CodeT5 (AdvTest)

Question: exp 14 showed that bending CodeT5's flat weights during finetuning hurts. HypLoRA (Yang et al., NeurIPS 2025)
keeps the weights frozen and adds hyperbolic low-rank adapters. Does that help, compared with plain LoRA?

- `hyplora.py` (repo root): re-implementation of the paper's `hyplora` layer (third_party/hypllm @ c888e16,
  peft/tuners/lora/layer.py): Lorentz exp map at the origin with learnable curvature K and norm scale, A/B on the
  space-like part, log map back; B = 0 at start. `lora` = plain LoRA, same rank/placement/lr.
- Adapters on q/k/v/o/wi/wo of encoder and decoder, r 32, alpha 64, dropout 0.05, lr 3e-4 (the paper's common setting);
  12.98M trainable parameters. Starts from ft_temp005's pretraining; score = -Poincare distance / 0.05, as exp 12.

Run: `bash experiments/17_hyplora/run.sh {hyplora|lora} <GPU> [SEED]`. Compare with exp 16 `full` (full finetune in the
same loop) and exp 12 ft_temp005 (0.485).
