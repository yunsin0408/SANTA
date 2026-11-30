"""Print exp 13 results (results/13_poincare_noencoder/*) as a markdown table, sorted by run name."""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "results/13_poincare_noencoder"
REPO_LOGS = Path(__file__).resolve().parents[2] / "runs/xml/poincare_noencoder/logs"


def get(d, f, k):
    p = d / f
    return json.load(open(p)).get(k) if p.exists() else None


print("| run | tokenizer | agg | geometry | dim | lr | T | CSN pretrain | seed | best epoch | dev MRR | test MRR |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for d in sorted(p for p in R.iterdir() if p.is_dir()):
    c = json.load(open(d / "config.json")) if (d / "config.json").exists() else {}
    test = get(d, "eval_test.json", "eval_mrr")
    dev = get(d, "best_dev_finetune.json", "best_dev_mrr")
    ep = get(d, "best_dev_finetune.json", "best_epoch")
    fmt = lambda x: "" if x is None else f"{x:.4f}"
    tk = c.get("tokenizer", "codet5")
    if c.get("mode") == "bm25":
        print(f"| {d.name} | {tk} | | BM25 | | | | | | | | {fmt(test)} |")
        continue
    agg = c.get("agg", "midpoint") + ("" if c.get("euclid_dist", "sq") == "sq" else " (linear d)")
    run_log = REPO_LOGS / f"{d.name}.log"
    state = "failed" if run_log.exists() and "Error" in run_log.read_text(errors="ignore") else "running"
    print(f"| {d.name} | {tk} | {agg} | {c.get('geometry')} | {c.get('dim')} | {c.get('lr')} | {c.get('temperature')} | "
          f"{c.get('pretrain_epochs') or ''} | {c.get('seed')} | {ep or ''} | {fmt(dev)} | {fmt(test) or state} |")
