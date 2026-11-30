"""CPU checks for the exp 13 extension (E0 / E1), on small inputs with known answers. Usage: python test_ext.py"""
import math

import numpy as np
import torch

import bag_poincare as bp
import build_tree as bt
import embed_tree as et

rng = np.random.default_rng(0)


def binary_tree(depth):
    return np.array([-1] + [(i - 1) // 2 for i in range(1, 2 ** (depth + 1) - 1)])


def all_dist(X, hyp):
    return et.dist_rows(X, torch.arange(len(X)), hyp).numpy()


def test_subsumption():
    # token 1 in 8 docs, token 2 in 4 of those, token 3 in 2 of those, token 4 in 4 unrelated docs; 40 docs in total
    docs = [[1, 2, 3]] * 2 + [[1, 2, 2]] * 2 + [[1]] * 4 + [[4]] * 4 + [[]] * 28
    vid, parent, df, p, lift = bt.subsumption(docs, 6, 2, 0.5, 0.3, 2.0)
    assert vid.tolist() == [0, 1, 2, 3, 4] and df.tolist() == [40, 8, 4, 2, 4]   # duplicates count once
    # 3's candidates 1 and 2 both have P = 1; the tie goes to the higher lift (2)
    assert parent.tolist() == [-1, 0, 1, 2, 0], parent
    assert abs(lift[3] - 10) < 1e-6 and abs(lift[2] - 5) < 1e-6 and np.isnan(p[1])
    assert bt.depths(parent).tolist() == [0, 1, 2, 3, 1]
    assert bt.subsumption(docs, 6, 2, 0.5, 0.3, 6.0)[1].tolist() == [-1, 0, 0, 2, 0]   # lift filter


def test_subsumption_v2():
    docs = [[1, 2, 3]] * 2 + [[1, 2, 2]] * 2 + [[1]] * 4 + [[4]] * 4 + [[]] * 28
    one, many = np.zeros(40, dtype=int), np.arange(40)
    f = lambda **k: bt.subsumption(docs, 6, 2, 0.5, 0.3, 2.0, **k)[1].tolist()
    assert f(df_ratio=2.0) == [-1, 0, 1, 2, 0]                    # 8:4:2, every parent is exactly twice as frequent
    assert f(df_ratio=3.0) == [-1, 0, 0, 1, 0]                    # 3 can only go to 1 (8 >= 3 x 2)
    assert f(repos=one, min_repos=2) == [-1, 0, 0, 0, 0]          # everything in one repository
    assert f(repos=many, min_repos=3) == [-1, 0, 1, 0, 0]         # 2 & 1 in 4 repositories, 3's pairs only in 2
    vid, parent = bt.subsumption(docs, 6, 2, 0.5, 0.3, 2.0, exclude={2})[:2]
    assert vid.tolist() == [0, 1, 3, 4] and parent.tolist() == [-1, 0, 1, 0]
    assert bt.is_comment("# x") and bt.is_comment('r"""doc"""') and not bt.is_comment('"#fff"')
    assert {"thi", "while", "we"} <= bt.excluded_words()


def test_tree_distances():
    D = et.tree_distances(binary_tree(3))
    assert D[0, 14] == 3 and D[7, 8] == 2 and D[7, 14] == 6 and (D == D.T).all()


def test_distance_matches_repo():
    X = rng.normal(size=(30, 5))
    X *= (rng.uniform(0.05, 0.95, 30) / np.linalg.norm(X, axis=1))[:, None]
    T = torch.tensor(X)
    ref = torch.stack([bp.Distance.apply(T[i:i + 1].expand(30, -1), T, 1e-9) for i in range(30)]).numpy()
    assert np.allclose(all_dist(X, True), ref, atol=1e-6)
    Y = et.mobius_translate_root(X)
    assert np.allclose(Y[0], 0) and np.allclose(all_dist(X, True), all_dist(Y, True), atol=1e-8)


def test_metrics():
    r = np.array([0.5, 1.0, 2.0, 3.0, 0.2, 0.0])
    grid = np.linspace(0.01, 10, 100000)
    cost = np.abs(grid[:, None] * r - 1).sum(1)
    assert np.abs(et.best_scale(r) * r - 1).sum() <= cost.min() + 1e-3
    X = np.arange(6)[:, None].astype(float) * 3          # a path embedded on a line: exact up to scale
    parent = np.arange(6) - 1
    m = et.evaluate(X, et.tree_distances(parent), parent, False)
    assert m["distortion"] < 1e-9 and abs(m["map"] - 1) < 1e-9 and abs(m["scale"] - 1 / 3) < 1e-9, m
    m = et.evaluate(np.zeros((6, 2)), et.tree_distances(parent), parent, False)   # collapsed: must not look good
    assert m["distortion"] == 1 and m["map"] < 0.5, m


def test_hydra_and_mds_recover_exact_points():
    v = rng.normal(size=(40, 3))                          # points on the hyperboloid, kappa = 1
    x0 = np.sqrt(1 + (v * v).sum(1))
    D = np.arccosh(np.maximum(np.outer(x0, x0) - v @ v.T, 1))
    np.fill_diagonal(D, 0)
    X = et.hydra_points(*et.hydra_spectrum(D, 1.0, 3), 3)
    assert np.allclose(all_dist(X, True), D, atol=1e-5)
    Z = rng.normal(size=(40, 3))
    DZ = all_dist(Z, False)
    assert np.allclose(all_dist(et.mds_spectrum(DZ, 3), False), DZ, atol=1e-6)


def test_sarkar():
    parent = binary_tree(5)
    X = et.sarkar(parent, 2.0)
    M, D = all_dist(X, True), et.tree_distances(parent)
    c = np.arange(1, len(parent))
    assert np.allclose(M[c, parent[c]], 2.0, atol=1e-5)  # every edge has length tau
    e = et.evaluate(X, D, parent, True)
    assert e["map"] > 0.99 and e["distortion"] < 0.25, e


def test_finalize():
    X = np.zeros((200, 2))
    X[:, 0] = np.tanh(np.linspace(0, 12, 200) / 2)
    Y, f = et.finalize(X)
    n = np.linalg.norm(Y, axis=1)
    assert Y.dtype == np.float32 and f < 1 and abs(np.quantile(n, 0.95) - 0.96) < 5e-3 and n.max() < 1
    Z, f = et.finalize(X * 0.5)
    assert f == 1 and np.allclose(Z, X * 0.5, atol=1e-6)  # already inside: untouched


def test_nickel_kiela():
    parent = binary_tree(4)
    assert len(et.closure(parent)) == sum(d * 2 ** d for d in range(1, 5))
    D = et.tree_distances(parent)
    start = et.evaluate(rng.uniform(-1e-4, 1e-4, (31, 5)), D, parent, True)
    X = et.nickel_kiela(parent, 5, epochs=200, lr=0.3, batch=10, negs=10)
    e = et.evaluate(X, D, parent, True)
    assert np.linalg.norm(X, axis=1).max() < 1 and e["map"] > start["map"] + 0.2, (start, e)
    print(f"    nk on a 31-node tree: MAP {start['map']:.3f} -> {e['map']:.3f}, distortion {e['distortion']:.3f}")


def test_nk_euclidean_and_constant():
    parent = binary_tree(4)
    D = et.tree_distances(parent)
    base, s = et.constant_baseline(D)
    off = D[~np.eye(len(D), dtype=bool)]
    assert abs(base - min(np.abs(x / off - 1).mean() for x in np.linspace(0.5, 9, 2000))) < 1e-3
    start = et.evaluate(rng.uniform(-1e-4, 1e-4, (31, 5)), D, parent, False)["map"]
    for geo in ("esq", "elin"):
        e = et.evaluate(et.nickel_kiela(parent, 5, 200, lr=0.3, batch=10, negs=10, geometry=geo), D, parent, False)
        assert e["map"] > start + 0.2, (geo, start, e)
        print(f"    {geo}: MAP {start:.3f} -> {e['map']:.3f}, distortion {e['distortion']:.3f} (constant {base:.3f})")


def test_early_stop_and_divergence():
    import tempfile
    from argparse import Namespace
    from pathlib import Path
    a = Namespace(lr=0.0, batch=4, epochs=10, qlen=4, plen=4, burnin=0, burnin_mult=1.0, patience=2)
    qs = ps = [[1 + i % 5] for i in range(8)]
    devd = ([[1], [2]], [[1], [2]], torch.tensor([0, 1]))
    with tempfile.TemporaryDirectory() as t:
        logs = []
        r = bp.run_stage(bp.Bag("poincare", 4, 1.0, 6), (qs, ps), devd, a, "x", Path(t), logs.append)
        assert r["best_epoch"] == 1 and r["last_epoch"] == 3 and "no dev gain" in logs[-1]["stopped"], (r, logs[-1])
        a.patience = 0                                   # default: runs every epoch, as before
        assert bp.run_stage(bp.Bag("poincare", 4, 1.0, 6), (qs, ps), devd, a, "x", Path(t), logs.append)["last_epoch"] == 10
        a.patience, m = 5, bp.Bag("euclidean", 4, 1.0, 6)
        real, calls = m.train_scores, [0]

        def broken(q, p):                                # NaN from the 2nd epoch on (2 steps per epoch)
            calls[0] += 1
            return real(q, p) * (float("nan") if calls[0] > 2 else 1.0)
        m.train_scores = broken
        r = bp.run_stage(m, (qs, ps), devd, a, "x", Path(t), logs.append)
        assert r.get("diverged") and r["best_epoch"] == 1 and torch.isfinite(m.emb.weight).all(), r


if __name__ == "__main__":
    torch.set_num_threads(4)
    tests = [(k, f) for k, f in list(globals().items()) if k.startswith("test_")]
    for name, f in tests:
        f()
        print("ok", name, flush=True)
    print(f"{len(tests)}/{len(tests)} passed")
