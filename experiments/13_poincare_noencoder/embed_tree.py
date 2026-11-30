"""Exp 13 extension, stage E1 (CPU): how well can the token tree be embedded? No retrieval here.

Methods
  nk      Nickel & Kiela 2017: softmax over -distance on the tree's transitive closure, 50 negatives, burn-in, Riemannian
          SGD; manifold, distance and optimizer from facebookresearch/poincare-embeddings, negatives that are related
          to the source are masked out.
  hydra   Keller-Ressel & Nargang 2020, Algorithm 1: A = cosh(sqrt(kappa) D); x0 = sqrt(l_1) q_1, space-like part =
          sqrt(max(-l, 0)) q of the d smallest eigenvalues; radius sqrt((x0 - m) / (x0 + m)) with m = min(1, min x0).
          The paper gives no rule for kappa (its experiments use 1), so a small grid is tried.
  sarkar  Sala et al. 2018, Algorithm 1 (2-D only): children at hyperbolic distance tau, evenly spaced around the node,
          leaving the parent's direction free. Built with disk translations instead of geodesic reflections: the same
          distances, but the child order around a node may be mirrored. A grid of tau is tried.
  mds     classical MDS (Euclidean control).
  nk_esq, nk_elin   nk with the squared / plain Euclidean distance instead (Euclidean controls trained like nk).
  constant          all distances equal: the distortion any useful embedding has to beat.

Every embedding is moved so that the virtual root is at the origin. Hyperbolic ones are then shrunk along geodesics
through the origin if needed, so the 95th percentile of the norms is <= 0.96 (the range of exp 13's trained points),
clipped to norm 1 - 1e-5 and stored as float32. Shrinking is not an isometry, so all metrics are measured again after it
("final"; "raw" = float64 before shrinking). kappa and tau are chosen by the final distortion.

Metrics (definitions from Sala et al.)
  distortion  mean over pairs of |s d_emb - d_tree| / d_tree. One global scale s per embedding, chosen to minimise it,
              because the methods have different units (retrieval has a temperature). s = 0 gives 1, so >= 1 is useless.
  MAP         how highly each node ranks its tree neighbours (parent and children); ties count against the embedding.

Tree v2: --tree .../tree_v2.pt --suffix _v2 --methods constant mds hydra sarkar nk nk_esq nk_elin --nk_lrs 0.3 1 3
--kappas 0.01 0.03 0.1 0.25 0.5 1. The config of every method x dim is chosen by final distortion; all_runs.jsonl keeps
every config.

Usage: python embed_tree.py [--dims 2 16 64] [--methods nk hydra sarkar mds] ; results/13_poincare_noencoder_ext/e1/
"""
import argparse
import json
import math
import time

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

import bag_poincare as bp

OUT = bp.REPO / "runs/xml/poincare_noencoder"
RES = bp.REPO / "results/13_poincare_noencoder_ext/e1"
MAX_NORM = 1 - bp.EPS
KAPPAS, TAUS = (0.1, 0.25, 0.5, 1.0), (0.5, 1.0, 2.0, 4.0)


# ---------------------------------------------------------------- tree and geometry
def tree_distances(parent):
    n = len(parent)
    c = np.arange(1, n)
    A = csr_matrix((np.ones(n - 1), (c, parent[1:])), shape=(n, n))
    return shortest_path(A, directed=False, unweighted=True)


def mobius_translate_root(X):
    """(-x_root) (+) x for every row: an isometry of the Poincare ball that moves node 0 to the origin."""
    a = -X[0]
    aa, xx, ax = a @ a, (X * X).sum(1, keepdims=True), (X @ a)[:, None]
    return ((1 + 2 * ax + xx) * a + (1 - aa) * X) / (1 + 2 * ax + aa * xx)


def finalize(X):
    """Shrink (if needed) so the 95th-percentile norm is <= 0.96, clip, float32. Returns (points, shrink factor)."""
    r = np.minimum(np.linalg.norm(X, axis=1), 1 - 1e-15)
    rad, q = 2 * np.arctanh(r), np.quantile(r, 0.95)
    f = min(1.0, math.atanh(0.96) / math.atanh(q)) if q > 0 else 1.0
    new = np.minimum(np.tanh(f * rad / 2), MAX_NORM)
    return (X * (new / np.maximum(r, 1e-300))[:, None]).astype(np.float32), f


def dist_rows(X, rows, hyperbolic):
    """Distances from X[rows] to every point, in float64."""
    X = torch.as_tensor(np.array(X, dtype=np.float64, order="C"))
    sq = torch.cdist(X[rows], X, compute_mode="donot_use_mm_for_euclid_dist").pow(2)
    if not hyperbolic:
        return sq.sqrt()
    g = (1 - (X * X).sum(1)).clamp(min=1e-15)
    t = 2 * sq / (g[rows][:, None] * g[None])          # arccosh(1 + t), accurate for small t
    return torch.log1p(t + torch.sqrt(t * (t + 2)))


# ---------------------------------------------------------------- metrics
def best_scale(ratio):
    """argmin_s of sum |s r - 1|: the r-weighted median of 1 / r (pairs with r = 0 contribute a constant)."""
    r = np.sort(ratio[ratio > 0])[::-1]
    if not len(r):
        return 0.0
    c = np.cumsum(r)
    return float(1 / r[np.searchsorted(c, c[-1] / 2)])


def constant_baseline(D):
    """Lowest distortion when every embedded distance is the same s; the optimum is one of the tree distances."""
    v, c = np.unique(D[~np.eye(len(D), dtype=bool)], return_counts=True)
    cost = [(c * np.abs(s / v - 1)).sum() / c.sum() for s in v]
    return float(min(cost)), float(v[int(np.argmin(cost))])


def evaluate(X, D, parent, hyperbolic, bs=256, n_pairs=2_000_000):
    n = len(D)
    rng = np.random.default_rng(0)
    nbrs = [[] for _ in range(n)]
    for c in range(1, n):
        nbrs[c].append(parent[c])
        nbrs[parent[c]].append(c)
    per_row = max(1, min(n - 1, n_pairs // n))          # every node contributes the same number of random partners
    ap, ratios = [], []
    for s in range(0, n, bs):
        rows = np.arange(s, min(s + bs, n))
        M = dist_rows(X, torch.as_tensor(rows), hyperbolic).numpy()
        for k, i in enumerate(rows):
            j = rng.integers(0, n - 1, per_row)
            j += j >= i
            ratios.append(M[k, j] / D[i, j])
            row = M[k].copy()
            row[i] = np.inf                              # a node is not its own neighbour
            srt, nd = np.sort(row), np.sort(row[nbrs[i]])
            size = np.searchsorted(srt, nd, side="right")        # |R|: points at most this far (ties included)
            hits = np.searchsorted(nd, nd, side="right")         # neighbours inside R
            ap.append((hits / size).mean())
    ratio = np.concatenate(ratios)
    s = best_scale(ratio)
    return {"distortion": float(np.abs(s * ratio - 1).mean()), "map": float(np.mean(ap)), "scale": s}


# ---------------------------------------------------------------- methods
def hydra_spectrum(D, kappa, dmax):
    A = np.cosh(math.sqrt(kappa) * D)
    n = len(A)
    l1, q1 = eigh(A, subset_by_index=[n - 1, n - 1])
    lo, Q = eigh(A, subset_by_index=[0, dmax - 1], overwrite_a=True)      # ascending: most negative first
    q1 = q1[:, 0] * np.sign(q1[:, 0].sum())
    return math.sqrt(l1[0]) * q1, Q * np.sqrt(np.maximum(-lo, 0))


def hydra_points(x0, S, d):
    s = S[:, :d]
    norm = np.linalg.norm(s, axis=1, keepdims=True)
    u = np.divide(s, norm, out=np.zeros_like(s), where=norm > 0)
    m = min(1.0, float(x0.min()))
    return u * np.sqrt(np.maximum(x0 - m, 0) / (x0 + m))[:, None]


def mds_spectrum(D, dmax):
    B = D ** 2
    B = -0.5 * (B - B.mean(0, keepdims=True) - B.mean(1, keepdims=True) + B.mean())
    n = len(B)
    lam, Q = eigh(B, subset_by_index=[n - dmax, n - 1], overwrite_a=True)
    return (Q * np.sqrt(np.maximum(lam, 0)))[:, ::-1].copy()


def sarkar(parent, tau):
    n = len(parent)
    kids = [[] for _ in range(n)]
    for c in range(1, n):
        kids[parent[c]].append(c)
    z = np.zeros(n, dtype=np.complex128)
    rad, todo = math.tanh(tau / 2), [0]                  # (e^tau - 1) / (e^tau + 1)
    while todo:
        a = todo.pop()
        ch = kids[a]
        todo += ch
        if not ch:
            continue
        if a == 0:
            ang = 2 * np.pi * np.arange(len(ch)) / len(ch)
        else:
            b = (z[parent[a]] - z[a]) / (1 - np.conj(z[a]) * z[parent[a]])
            ang = np.angle(b) + 2 * np.pi * np.arange(1, len(ch) + 1) / (len(ch) + 1)
        y = rad * np.exp(1j * ang)
        w = (y + z[a]) / (1 + np.conj(z[a]) * y)
        z[ch] = w / np.maximum(1, np.abs(w) / (1 - 1e-15))      # float64 limit: stay strictly inside the disk
    return np.stack([z.real, z.imag], 1)


def closure(parent):
    """(node, ancestor) pairs including the virtual root."""
    e = []
    for c in range(1, len(parent)):
        a = parent[c]
        while a >= 0:
            e.append((c, a))
            a = parent[a]
    return np.array(e)


def nickel_kiela(parent, dim, epochs=300, lr=1.0, batch=50, negs=50, burnin=20, burnin_mult=0.01, seed=42, log=None,
                 geometry="poincare"):
    """lr, batch, negs and burn-in follow train-nouns.sh (Poincare); negatives are uniform, without its count dampening
    and its smaller negative weight during burn-in. epochs follows train-mammals.sh."""
    n, E = len(parent), closure(parent)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    man = bp.PoincareManifold(eps=bp.EPS) if geometry == "poincare" else bp.EuclideanManifold()
    emb = torch.nn.Embedding(n, dim).double()
    man.init_weights(emb)
    opt = bp.RiemannianSGD([{"params": emb.parameters(), "rgrad": man.rgrad,
                             "expm": lambda p, g: man.expm(p, g, normalize=True)}], lr=lr, rgrad=man.rgrad,
                           expm=man.expm)
    rel = csr_matrix((np.ones(len(E), bool), (E[:, 0], E[:, 1])), shape=(n, n))
    rel = torch.as_tensor((rel + rel.T).toarray())       # related pairs (either direction) are never negatives
    rel.fill_diagonal_(True)
    E = torch.as_tensor(E)
    for ep in range(epochs):
        perm, tot = torch.randperm(len(E), generator=gen), 0.0
        for b in range(0, len(E), batch):
            e = E[perm[b:b + batch]]
            neg = torch.randint(0, n, (len(e), negs), generator=gen)
            bad = torch.cat([torch.zeros(len(e), 1, dtype=torch.bool), rel[e[:, :1], neg]], 1)
            o = emb(torch.cat([e[:, 1:], neg], 1))
            u = emb(e[:, :1]).expand_as(o)
            dist = man.distance(u, o)                    # Euclidean: squared
            if geometry == "elin":
                dist = (dist + 1e-12).sqrt()
            score = (-dist).masked_fill(bad, -1e9)
            loss = torch.nn.functional.cross_entropy(score, torch.zeros(len(e), dtype=torch.long))
            opt.zero_grad()
            loss.backward()
            opt.step(lr=lr * (burnin_mult if ep < burnin else 1.0))
            tot += loss.item() * len(e)
        if not math.isfinite(tot):
            raise RuntimeError(f"nk: non-finite loss in epoch {ep + 1}")
        if log and (ep + 1) % 25 == 0:
            log(f"nk {geometry} d={dim} lr={lr} epoch {ep + 1}/{epochs} loss {tot / len(E):.4f}")
    return emb.weight.detach().numpy()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=str(OUT / "tree.pt"))
    ap.add_argument("--dims", type=int, nargs="+", default=[2, 16, 64])
    ap.add_argument("--methods", nargs="+", default=["mds", "hydra", "sarkar", "nk"])
    ap.add_argument("--nk_epochs", type=int, default=300)
    ap.add_argument("--nk_lrs", type=float, nargs="+", default=[1.0])
    ap.add_argument("--kappas", type=float, nargs="+", default=list(KAPPAS))
    ap.add_argument("--suffix", default="", help="output names: e1<suffix>/ and tree_emb<suffix>/")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out_res, out_emb = RES.parent / f"e1{a.suffix}", OUT / f"tree_emb{a.suffix}"
    out_res.mkdir(parents=True, exist_ok=True)
    out_emb.mkdir(parents=True, exist_ok=True)
    parent = torch.load(a.tree, weights_only=False)["parent"].numpy()
    D = tree_distances(parent)
    assert np.isfinite(D).all(), "tree is not connected"
    t0 = time.time()

    def log(*x):
        print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)

    log(f"{len(parent)} nodes, diameter {D.max():.0f}, mean distance {D.mean():.2f}")
    path = out_res / "embedding_quality.json"
    res = json.load(open(path)) if path.exists() else {}
    best = {}

    def record(method, d, X, hyp, **hp):
        raw = evaluate(X, D, parent, hyp)
        if hyp:
            Xf, shrink = finalize(mobius_translate_root(X))
        else:
            Xf, shrink = (X - X[0]).astype(np.float32), 1.0
        r = {"method": method, "dim": d, **hp, "raw": raw, "final": evaluate(Xf, D, parent, hyp), "shrink": shrink,
             "norm_q50_q95_max": np.quantile(np.linalg.norm(Xf, axis=1), [.5, .95, 1]).round(5).tolist()}
        log(json.dumps(r))
        with open(out_res / "all_runs.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        key = f"{method}_d{d}"
        if key not in best or r["final"]["distortion"] < best[key]["final"]["distortion"]:
            best[key] = res[key] = r
            torch.save({"points": torch.tensor(Xf), **r}, out_emb / f"{key}.pt")
            json.dump(res, open(path, "w"), indent=2)

    const = None
    if "constant" in a.methods:
        const, s = constant_baseline(D)
        log(f"all distances equal (best value {s:.0f}): distortion {const:.4f}")
        json.dump({"distortion": const, "best_distance": s}, open(out_res / "constant_baseline.json", "w"))
    if "mds" in a.methods:
        M = mds_spectrum(D, max(a.dims))
        for d in a.dims:
            record("mds", d, M[:, :d], False)
    if "sarkar" in a.methods and 2 in a.dims:
        for tau in TAUS:
            record("sarkar", 2, sarkar(parent, tau), True, tau=tau)
    if "hydra" in a.methods:
        for k in a.kappas:
            x0, S = hydra_spectrum(D, k, max(a.dims))
            for d in a.dims:
                record("hydra", d, hydra_points(x0, S, d), True, kappa=k)
    for method, geo in (("nk", "poincare"), ("nk_esq", "esq"), ("nk_elin", "elin")):
        for d in a.dims if method in a.methods else []:
            for lr in a.nk_lrs:
                try:
                    X = nickel_kiela(parent, d, a.nk_epochs, lr=lr, log=log, geometry=geo)
                except RuntimeError as e:
                    log(f"FAILED {method} d={d} lr={lr}: {e}")
                    continue
                record(method, d, X, geo == "poincare", epochs=a.nk_epochs, lr=lr)

    md = ["| method | dim | hyperparameter | distortion raw | distortion final | MAP raw | MAP final | shrink |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in sorted(res.values(), key=lambda r: (r["dim"], r["method"])):
        hp = ", ".join(f"{k}={r[k]}" for k in ("kappa", "tau", "lr", "epochs") if k in r)
        md.append(f"| {r['method']} | {r['dim']} | {hp} | {r['raw']['distortion']:.4f} | {r['final']['distortion']:.4f} | "
                  f"{r['raw']['map']:.4f} | {r['final']['map']:.4f} | {r['shrink']:.3f} |")
    if const is not None:
        md.append(f"| constant | any | all distances equal | {const:.4f} | {const:.4f} | | | |")
    (out_res / "embedding_quality.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    for d in (16, 64):
        if f"mds_d{d}" in res:
            ok = [m for m in ("nk", "hydra") if f"{m}_d{d}" in res
                  and res[f"{m}_d{d}"]["final"]["distortion"] < res[f"mds_d{d}"]["final"]["distortion"]]
            print(f"gate d={d}: hyperbolic methods with lower final distortion than MDS: {ok or 'none'}")


if __name__ == "__main__":
    main()
