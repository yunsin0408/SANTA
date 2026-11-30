"""Exp 13 extension, stage E0: equally tuned baselines for the encoder-free bag (subtoken vocabulary, no hierarchy).

Arms: poin (Poincare distance), eucl_sq (squared Euclidean, the original exp 13 control), eucl_lin (Euclidean distance).
1. d in {16, 64}, each arm: 3 learning rates x 2 temperatures, seed 42 (36 runs). Learning rates are centred on the
   value exp 13 used (Poincare 3, Euclidean 10). At most 30 epochs, stop after 5 without a dev gain.
2. The best dev config of every arm x dim again with seeds 43 and 44 (12 runs).
Configs are chosen by dev MRR only; test MRR is never read for selection. Resumable (runs with eval_test.json are skipped).

Usage: CUDA_VISIBLE_DEVICES=1 python experiments/13_poincare_noencoder/run_e0.py [--slots 4] [--dry_run] [--summary]
Results -> results/13_poincare_noencoder_ext/e0/{<run>/*.json,summary.json,summary.md}
"""
import argparse
import json
import os
import statistics as st
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
R = REPO / "results/13_poincare_noencoder_ext/e0"
L = REPO / "runs/xml/poincare_noencoder/logs"
CACHE = REPO / "runs/xml/poincare_noencoder/cache_subtoken_finetune.pt"
ARMS = {"poin": (["--geometry", "poincare"], (1, 3, 10)),
        "eucl_sq": (["--geometry", "euclidean", "--euclid_dist", "sq"], (3, 10, 30)),
        "eucl_lin": (["--geometry", "euclidean", "--euclid_dist", "linear"], (3, 10, 30))}
DIMS, TEMPS = (16, 64), (0.05, 0.1)
EPOCHS = 30


def tag(arm, d, lr, T, seed):
    return f"e0_{arm}_d{d}_lr{lr}_t{T}_s{seed}"


def read(t, f):
    p = R / t / f
    return json.load(open(p)) if p.exists() else None


def dev(t):
    """Dev MRR of a finished run, else None (failed or not run)."""
    r = read(t, "eval_test.json")
    return r["best_dev_mrr"] if r else None


def run(job):
    arm, d, lr, T, seed = job
    t = tag(*job)
    if (R / t / "eval_test.json").exists():
        return True
    cmd = [sys.executable, "-W", "ignore", str(REPO / "experiments/13_poincare_noencoder/bag_poincare.py"), "--tag", t,
           *ARMS[arm][0], "--dim", str(d), "--lr", str(lr), "--temperature", str(T), "--seed", str(seed),
           "--epochs", str(EPOCHS), "--patience", "5", "--tokenizer", "subtoken", "--cache", str(CACHE),
           "--results_root", str(R)]
    print(f"[{time.ctime()}] start {t}", flush=True)
    with open(L / f"{t}.log", "w") as f:
        ok = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO).returncode == 0
    print(f"[{time.ctime()}] {'done' if ok else 'FAILED'} {t}", flush=True)
    return ok


def best_config(arm, d):
    """(lr, T) with the best seed-42 dev MRR, or None if no grid run of this arm finished."""
    grid = [(dev(tag(arm, d, lr, T, 42)), lr, T) for lr in ARMS[arm][1] for T in TEMPS]
    grid = [g for g in grid if g[0] is not None]
    return max(grid)[1:] if grid else None


def summary():
    out, md = [], ["| arm | dim | lr | T | seeds | dev mean | test mean | test sd | test per seed | note |",
                   "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for d in DIMS:
        for arm, (_, lrs) in ARMS.items():
            cfg = best_config(arm, d)
            if cfg is None:
                md.append(f"| {arm} | {d} | | | | | | | | no finished run |")
                continue
            lr, T = cfg
            runs = {s: read(tag(arm, d, lr, T, s), "eval_test.json") for s in (42, 43, 44)}
            runs = {s: r for s, r in runs.items() if r}
            test = [r["eval_mrr"] for r in runs.values()]
            note = []
            if lr in (lrs[0], lrs[-1]):
                note.append("lr at grid edge")
            n_missing = sum(dev(tag(arm, d, l, t, 42)) is None for l in lrs for t in TEMPS)
            if n_missing:
                note.append(f"{n_missing}/6 grid runs missing or failed")
            if any(r.get("diverged") for r in runs.values()):
                note.append("diverged after best epoch")
            if any(r["best_epoch"] >= 29 for r in runs.values()):
                note.append("best epoch at the 30-epoch cap")
            rec = {"arm": arm, "dim": d, "lr": lr, "T": T, "seeds": list(runs), "test": test,
                   "dev_mean": st.mean(r["best_dev_mrr"] for r in runs.values()), "test_mean": st.mean(test),
                   "test_sd": st.stdev(test) if len(test) > 1 else None, "note": "; ".join(note)}
            out.append(rec)
            sd = "" if rec["test_sd"] is None else f"{rec['test_sd']:.4f}"
            md.append(f"| {arm} | {d} | {lr} | {T} | {len(runs)} | {rec['dev_mean']:.4f} | {rec['test_mean']:.4f} | {sd} | "
                      + " / ".join(f"{x:.4f}" for x in test) + f" | {rec['note']} |")
    R.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(R / "summary.json", "w"), indent=2)
    (R / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=4, help="concurrent runs on the GPU")
    ap.add_argument("--dry_run", action="store_true", help="print the phase 1 runs and exit")
    ap.add_argument("--summary", action="store_true", help="only rebuild the summary")
    a = ap.parse_args()
    if a.summary:
        return summary()
    grid = [(arm, d, lr, T, 42) for d in DIMS for arm, (_, lrs) in ARMS.items() for lr in lrs for T in TEMPS]
    if a.dry_run:
        print("\n".join(tag(*j) for j in grid), f"\n{len(grid)} grid runs + {len(ARMS) * len(DIMS) * 2} seed runs")
        return
    if not CACHE.exists():
        sys.exit(f"missing {CACHE}: run build_tree.py first (it writes the shared cache)")
    R.mkdir(parents=True, exist_ok=True)
    L.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    with ThreadPoolExecutor(a.slots) as ex:
        ok = list(ex.map(run, grid))
    best = {(arm, d): best_config(arm, d) for d in DIMS for arm in ARMS}
    with ThreadPoolExecutor(a.slots) as ex:
        ok += list(ex.map(run, [(arm, d, *c, s) for (arm, d), c in best.items() if c for s in (43, 44)]))
    summary()
    print(f"[{time.ctime()}] E0 finished: {sum(ok)}/{len(ok)} runs ok", flush=True)
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
