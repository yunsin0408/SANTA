"""Exp 13 extension, stage E0b: E0's tuning continued until no best config sits at the edge of what was tried.

E0 (run_e0.py) left two doubts: the best Euclidean lr was the lowest one tried, and many runs hit the 30-epoch cap.
Here every arm x dim gets the same search, by seed-42 dev MRR only (test MRR is never read for selection):
1. Start at E0's best (lr, T). Run its 4 neighbours on the lattice LRS x TS (one step in lr or in T), move to the best
   config run so far, and repeat until the best config's neighbours have all been run (at most --rounds rounds).
   Neighbours change one value at a time, so a better config that needs both changed at once can be missed.
2. Seeds 43 and 44 for the final config.
At most 60 epochs, patience 5. There is no lr schedule, so an E0 run that stopped before its 30-epoch cap would end the
same way here: it is copied (reused_from.txt). E0 runs that reached the cap are run again. A run that fails counts as
the worst possible score. Every E0 config that was reused also competes.

Usage: CUDA_VISIBLE_DEVICES=1 python experiments/13_poincare_noencoder/run_e0b.py [--slots 4] [--dry_run] [--summary]
Results -> results/13_poincare_noencoder_ext/e0b/{<run>/*.json,summary.json,summary.md}; resumable.
"""
import argparse
import json
import os
import shutil
import statistics as st
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import run_e0 as e0

OLD, OLD_CAP = e0.R, e0.EPOCHS
NEW = OLD.parent / "e0b"
LRS = (0.03, 0.1, 0.3, 1, 3, 10, 30)
TS = (0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2)
CELLS = [(arm, d) for d in e0.DIMS for arm in e0.ARMS]


def neighbours(lr, T):
    i, j = LRS.index(lr), TS.index(T)
    return ([(LRS[k], T) for k in (i - 1, i + 1) if 0 <= k < len(LRS)]
            + [(lr, TS[k]) for k in (j - 1, j + 1) if 0 <= k < len(TS)])


def reuse_old():
    for arm, d in CELLS:
        for lr in e0.ARMS[arm][1]:
            for T in e0.TEMPS:
                for s in (42, 43, 44):
                    t = e0.tag(arm, d, lr, T, s)
                    src = OLD / t / "eval_test.json"
                    if (NEW / t / "eval_test.json").exists() or not src.exists():
                        continue
                    if json.load(open(src))["last_epoch"] < OLD_CAP:
                        shutil.copytree(OLD / t, NEW / t, dirs_exist_ok=True)
                        (NEW / t / "reused_from.txt").write_text(f"{OLD / t}\n")


def scores(arm, d):
    """{(lr, T): dev MRR} of the finished seed-42 runs in e0b."""
    out = {(lr, T): e0.dev(e0.tag(arm, d, lr, T, 42)) for lr in LRS for T in TS}
    return {c: v for c, v in out.items() if v is not None}


def todo(arm, d, start, failed):
    """Configs still to run: the start, then the neighbours of the best config so far."""
    sc = scores(arm, d)
    if start not in sc and (arm, d, *start) not in failed:
        return [start]
    best = max(sc, key=sc.get) if sc else start
    return [c for c in neighbours(*best) if c not in sc and (arm, d, *c) not in failed]


def summary(failed=frozenset()):
    md = ["| arm | dim | lr | T | configs | dev mean | test mean | test sd | test per seed | best epochs | note |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    out = []
    for arm, d in CELLS:
        sc = scores(arm, d)
        if not sc:
            md.append(f"| {arm} | {d} | | | 0 | | | | | | no finished run |")
            continue
        lr, T = max(sc, key=sc.get)
        runs = {s: e0.read(e0.tag(arm, d, lr, T, s), "eval_test.json") for s in (42, 43, 44)}
        runs = {s: r for s, r in runs.items() if r}
        test = [r["eval_mrr"] for r in runs.values()]
        note = []
        if len(runs) < 3:
            note.append("seeds missing")
        if len(neighbours(lr, T)) < 4:
            note.append("at the lattice edge")
        missing = [c for c in neighbours(lr, T) if c not in sc]
        if missing:
            note.append("neighbours failed or not run (lr, T): " + ", ".join(map(str, missing)))
        if any(r["last_epoch"] >= e0.EPOCHS for r in runs.values()):
            note.append(f"a seed reached the {e0.EPOCHS}-epoch cap")
        if any(r.get("diverged") for r in runs.values()):
            note.append("diverged after best epoch")
        rec = {"arm": arm, "dim": d, "lr": lr, "T": T, "n_configs": len(sc), "seeds": list(runs), "test": test,
               "dev_mean": st.mean(r["best_dev_mrr"] for r in runs.values()), "test_mean": st.mean(test),
               "test_sd": st.stdev(test) if len(test) > 1 else None,
               "best_epochs": [r["best_epoch"] for r in runs.values()], "note": "; ".join(note),
               "dev_by_config": {f"lr{a}_t{b}": v for (a, b), v in sc.items()},
               "failed_this_session": sorted(f"lr{f[2]}_t{f[3]}" for f in failed if f[:2] == (arm, d))}
        out.append(rec)
        sd = "" if rec["test_sd"] is None else f"{rec['test_sd']:.4f}"
        md.append(f"| {arm} | {d} | {lr} | {T} | {len(sc)} | {rec['dev_mean']:.4f} | {rec['test_mean']:.4f} | {sd} | "
                  + " / ".join(f"{x:.4f}" for x in test) + " | " + " / ".join(map(str, rec["best_epochs"]))
                  + f" | {rec['note']} |")
    json.dump(out, open(NEW / "summary.json", "w"), indent=2)
    (NEW / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--dry_run", action="store_true", help="copy reusable E0 runs, print the first rounds' runs, exit")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    starts = {c: e0.best_config(*c) for c in CELLS}          # read from E0 before switching directories
    e0.R, e0.EPOCHS = NEW, 60
    NEW.mkdir(parents=True, exist_ok=True)
    if a.summary:
        return summary()
    assert e0.CACHE.exists(), f"missing {e0.CACHE}"
    reuse_old()
    if a.dry_run:
        for c in CELLS:
            print(c, "start", starts[c], "reused", sorted(scores(*c)), "next", todo(*c, starts[c], set()))
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    failed = set()
    for r in range(a.rounds):
        jobs = [(*c, *cfg, 42) for c in CELLS for cfg in todo(*c, starts[c], failed)]
        if not jobs:
            break
        print(f"[{time.ctime()}] round {r + 1}: {len(jobs)} runs", flush=True)
        with ThreadPoolExecutor(a.slots) as ex:
            failed |= {j[:4] for j, ok in zip(jobs, ex.map(e0.run, jobs)) if not ok}
    converged = not any(todo(*c, starts[c], failed) for c in CELLS)
    jobs = []
    for c in CELLS:
        sc = scores(*c)
        if sc:
            jobs += [(*c, *max(sc, key=sc.get), s) for s in (43, 44)]
    print(f"[{time.ctime()}] seeds: {len(jobs)} runs; search converged: {converged}", flush=True)
    with ThreadPoolExecutor(a.slots) as ex:
        ok = list(ex.map(e0.run, jobs))
    summary(failed)
    print(f"[{time.ctime()}] E0b finished: {len(failed)} grid runs failed, {sum(ok)}/{len(ok)} seed runs ok, "
          f"search converged: {converged}", flush=True)
    sys.exit(0 if all(ok) and converged else 1)


if __name__ == "__main__":
    main()
