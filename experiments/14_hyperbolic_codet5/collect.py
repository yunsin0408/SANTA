"""Results table for exp 14 (plus the exp 12 Euclidean-backbone reference ft_temp005)."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
R = REPO / "results/14_hyperbolic_codet5"


def mrr(d, f):
    p = d / f
    return f"{json.load(open(p))['eval_mrr']:.3f}" if p.exists() else "-"


def curv(d, stage):
    p = d / f"curvature_{stage}.json"
    if not p.exists():
        return "-", "-"
    s = json.load(open(p))["summary"]
    return f"{s['kappa_tilde_mean']:.3f}", f"{100 * s['code_dev_res']:.1f}/{100 * s['code_dev_attn']:.1f}"


print(f"{'run':16s} {'pre test':>8s} {'test':>6s} {'kappa~ mean':>11s} {'res%/attn% vs flat':>19s}")
ref = REPO / "results/12_advtest_ablation/ft_temp005"
print(f"{'ft_temp005 (ref)':16s} {mrr(ref, 'eval_test_pretrain.json'):>8s} {mrr(ref, 'eval_test.json'):>6s} "
      f"{'0 (CodeT5)':>11s} {'-':>19s}")
for d in sorted(p for p in R.glob("*") if p.is_dir()):
    k, dev = curv(d, "finetune")
    print(f"{d.name:16s} {mrr(d, 'eval_test_pretrain.json'):>8s} {mrr(d, 'eval_test.json'):>6s} {k:>11s} {dev:>19s}")
