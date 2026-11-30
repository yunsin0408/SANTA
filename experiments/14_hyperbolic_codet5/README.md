# Exp 14: HyperbolicCodeT5

CodeT5 with the curvature moved **inside** the network. Exp 11/12 are different: there CodeT5 computes everything in flat
space and only the final vector is mapped into the Poincaré ball. Here the attention and the residual connections of
every layer are computed in the ball. The pretrained CodeT5 weights are kept, with learnable curvature per sublayer.

Code: [hyperbolic_t5.py](../../hyperbolic_t5.py) (the model), `--hyperbolic` and the `--hyp_*` flags in
[santa_arguments.py](../../santa_arguments.py), backbone resolution in [model.py](../../model.py) (`_backbone_class`).

## The flow, in plain language

1. **Text → tokens → vectors.** This is unchanged from CodeT5: same tokenizer, same embedding table.
2. **Each vector is a point in a ball.** Think of a globe drawn on a flat map. We store every token's position in
   flat-map coordinates (the map at the ball's centre), so CodeT5's normalisation and linear layers can run unchanged
   on those coordinates.
3. **Three operations are done on the globe, not on the map.** Each one converts to ball positions, computes there and
   converts back.
   - **Attention: how much should token *i* look at token *j*?** CodeT5 uses a dot product. Here the score is built from
     the *ball distance* between the two tokens' query/key points. Near the edge of the ball distances grow very fast,
     so tokens that sit far out get very sharp "near / far" distinctions.
   - **Attention: mixing the tokens it looked at.** CodeT5 takes a weighted average. Here it takes the ball's version of
     the average (the gyromidpoint), which gives more pull to tokens near the edge.
   - **Residual: adding a layer's update to the running state.** CodeT5 does `h + f(h)`. Here it uses the ball's
     addition (Möbius addition), so a step's effect depends on where you are: steps near the edge are smaller in map
     units.
   One projection on its own would cancel out (map → globe → map). These three don't, because each combines two or
   more points.
4. **How curved?** Each sublayer has one number, κ̃ ≤ 0. At **κ̃ = 0 the ball is flat and the model is exactly
   CodeT5** (tested to 1e-6). At κ̃ = −1 a typical token sits about 76% of the way to the edge. κ̃ is learned along with
   the weights, so training decides how much curvature each layer uses. κ̃ is relative to each layer's own activation
   size, measured once on the first batch, because CodeT5's hidden-state size grows from ~8 in layer 0 to ~950 in the
   last layer.
5. **Output → score → loss.** This is the same as exp 12 ft_temp005: the first decoder token's vector goes into the
   Poincaré ball (scale 0.006), the score is negative ball distance / 0.05, and the loss is in-batch contrastive. Note
   that the decoder's cross-attention over the code tokens *is* the pooling step, so it is hyperbolic too.
6. **Did it actually use the curvature?** [diagnose.py](diagnose.py) reports, per layer: κ̃, how close the points sit
   to the edge (`edge`), and how different each hyperbolic op's output is from its flat counterpart (`res%`, `attn%`,
   `score%`). If those are ~0 the model has quietly become CodeT5 again, whatever κ̃ says.

## Runs

`bash experiments/14_hyperbolic_codet5/run.sh <run> [GPU]`. The recipe is exp 12 `ft_temp005` (test MRR 0.485) with
only the backbone changed.

| run | pretraining | finetune | κ̃ start | question |
|---|---|---|---|---|
| `ftonly_k0` | ft_temp005's (Euclidean, reused) | hyperbolic | 0 (= CodeT5) | does finetuning *choose* curvature? κ̃ staying ~0 = no |
| `ftonly_k05` | ft_temp005's (Euclidean, reused) | hyperbolic | −0.5 | does forced curvature help or hurt after finetuning? |
| `full_k0` | hyperbolic, from CodeT5 | hyperbolic | 0 | same as ftonly_k0 with curvature during pretraining |
| `full_k05` | hyperbolic, from CodeT5 | hyperbolic | −0.5 | |
| `full_k05_dot` | hyperbolic, from CodeT5 | hyperbolic | −0.5 | full_k05 with dot-product attention scores (only aggregation + residuals curved) |

The references are ft_temp005's finetune (0.485, same pretraining as `ftonly_*`) and ft_temp005 end to end for `full_*`.
`ftonly_*` costs one finetune stage, so run those first.

Notes:
- At κ̃ = −0.3, the distance-based attention logits of an untrained HypT5 already differ from CodeT5's q·k by 50–75%
  (diagnose.py on a calibrated, untrained checkpoint). A −0.5 start therefore disturbs the pretrained model
  noticeably; the k0 runs do not.
- All hyperbolic arithmetic is fp32 with autocast off. The (batch, heads, L, L) distance tensors are fp32, so
  `GRAD_CKPT=1` is the default. The speed relative to ft_temp005 has not been measured yet.
- κ̃ is clamped to ≤ 0. If training pushes it positive, it sticks at 0 (flat). That outcome is a result in itself, not a bug.
- A HypT5 checkpoint keeps its saved `hyp_*` settings when finetuned; the flags only apply when converting a plain T5.

## Checks

`bash experiments/14_hyperbolic_codet5/run.sh test` runs on CPU in about 30 s, all 26 checks passing as of 2026-11-15:
- ball identities, distance-based scores against the explicit law-of-cosines formula, and the midpoint lying halfway
  along the geodesic;
- at κ = 0 every op is bitwise T5's, except the aggregation (1e-6, also under dropout);
- HypT5(κ̃=0) built from CodeT5 matches CodeT5's encoder states (1.5e-6), first-token rep (1.6e-7) and MEP loss;
- at κ̃ = 0 and κ̃ = −0.5 every κ̃ gets a finite, non-zero gradient;
- `SModel` save → build keeps the class, κ̃, scales and similarity.

Results → `results/14_hyperbolic_codet5/<run>/`; logs → `runs/xml/hyp_codet5_logs/`; table: `run.sh collect`.
