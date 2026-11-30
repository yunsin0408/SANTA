# Exp 16: CodeT5 + hyperbolic syntax-tree branch (AdvTest)

Question: does encoding the code's syntax tree in hyperbolic space help, on top of CodeT5 + Poincare (exp 12)?

- `prepare_ast.py`: tree-sitter-python parse of every AdvTest function (train `code`, valid/test `function`), node
  *types* only (no identifier text, so AdvTest's renaming is invisible), preorder, <= 512 nodes -> `runs/xml/ast/`.
  168 node types; ~112 nodes per tree in train, dev and test alike.
- `ast_branch.py` (repo root): type + depth embeddings, 3 rounds of tree message passing (gyromidpoint over
  self/parent/children, Mobius residual), gyromidpoint readout, linear to 768. Curvature c = 1 (`ast_hyp`) or c = 0
  (`ast_flat`, exact Euclidean control; same code). Fused into the code point on the scoring ball:
  `x (+) exp_0(gate * s)`, gate starts at 0.1. Queries are unchanged.
- `santa_ft.py` (repo root): exp 12's finetune stage re-implemented (see its docstring); `full` = ft_temp005 in this
  loop, the control. All three start from ft_temp005's pretraining (seed 42), CodeT5 lr 1e-5, branch lr 1e-3.

Run: `bash experiments/16_ast_branch/run.sh {full|ast_hyp|ast_flat} <GPU> [SEED]` (queued via experiments/queue).
Read against the exp 12 seed spread (ft_temp005 / _s43 / _s44).
