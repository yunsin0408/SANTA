"""Print exp 15 results next to the exp 12 reference (ft_temp005: CodeT5 + Poincare, test MRR 0.485)."""
import json
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "15_helm")


def get(path, key="eval_mrr"):
    try:
        return json.load(open(path))[key]
    except (OSError, KeyError, ValueError):
        return None


def best_dev(path):
    try:
        h = json.load(open(path))
        return max(x["eval_mrr"] for x in h), h[0]["eval_mrr"]
    except (OSError, ValueError, IndexError):
        return None, None


fmt = lambda x: "-" if x is None else f"{x:.3f}"
print(f"{'run':10} {'dev@init':>8} {'dev_pt':>7} {'test_pt':>7} {'dev_ft':>7} {'test':>7}")
for run in sorted(os.listdir(R)) if os.path.isdir(R) else []:
    dpt, d0 = best_dev(f"{R}/{run}/dev_history_pretrain.json")
    dft, _ = best_dev(f"{R}/{run}/dev_history_finetune.json")
    print(f"{run:10} {fmt(d0):>8} {fmt(dpt):>7} {fmt(get(f'{R}/{run}/eval_test_pretrain.json')):>7} "
          f"{fmt(dft):>7} {fmt(get(f'{R}/{run}/eval_test.json')):>7}")
print("reference: exp 12 ft_temp005 (CodeT5 + Poincare) dev 0.554 test 0.485; pretrain-only test 0.471")
