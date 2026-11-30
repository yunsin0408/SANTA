"""Exp 13 extension, stage E1 (CPU): token hierarchy from AdvTest *training* code, by co-occurrence subsumption.

Candidate tokens: document frequency (df = number of training functions containing the token) between --min_df and
--max_df_frac of the functions. A is a candidate parent of B if df(A) > df(B), P(A|B) >= --theta and
lift = P(A|B) / P(A) >= --lift. B keeps the parent with the highest P(A|B) (ties: higher lift); a token without one is
attached to the virtual root. df strictly increases towards the root, so the result is always a tree.

Writes runs/xml/poincare_noencoder/tree.pt: vocab_id [n] (0 = virtual root), parent [n] (root: -1), df [n], p [n],
lift [n], and audit_edges.tsv: 100 random non-root edges to rate by hand (E1 -> E2 needs >= 60% sensible). Also writes
the tokenized training cache that run_e0.py uses.

--version 2 (rules fixed before looking at any of its edges; everything else as above) changes the input and adds three
filters, and writes tree_v2.pt and results/.../e1_v2/ instead:
  - code comes from the original AdvTest code_tokens (same rows), without # comments and triple-quoted strings;
  - A and B must occur together in a function in at least --min_repos different repositories;
  - df(A) >= --df_ratio x df(B);
  - Python keywords and English function words are not nodes.
"""
import argparse
import json
import keyword

import numpy as np
import torch
from scipy.sparse import csr_matrix

import bag_poincare as bp

OUT = bp.REPO / "runs/xml/poincare_noencoder"
RES = bp.REPO / "results/13_poincare_noencoder_ext/e1"
CACHE = OUT / "cache_subtoken_finetune.pt"
RAW = bp.REPO / "data/AdvTest/train.jsonl"
FUNCTION_WORDS = """a about above after again all also am an and any are as at be because been before being below between both
but by can cannot could did do does doing don down during each few for from further had has have having he her here hers
him his how i if in into is it its itself just me more most my no nor not now of off on once only or other our ours out
over own same she should shouldn so some such t than that the their theirs them then there these they this those
through to too under until up very was we were what when where which while who whom why will with would you your""".split()


def excluded_words():
    """As subtokens, so that e.g. "this" is dropped in its stored form "thi"."""
    return {t for w in [*keyword.kwlist, *FUNCTION_WORDS] for t in bp.subtokens(w)}


def is_comment(tok):
    return tok.startswith("#") or tok.lstrip("rRuUbBfF").startswith(('"""', "'''"))


def raw_docs(tok, plen):
    """(token id lists without comments, repository index per function) from the original AdvTest training file."""
    docs, repos, index = [], [], {}
    with open(RAW) as f:
        for line in f:
            d = json.loads(line)
            docs.append(tok.encode_text([" ".join(t for t in d["code_tokens"] if not is_comment(t))])[0][:plen])
            repos.append(index.setdefault(d["repo"], len(index)))
    return docs, np.array(repos)


def repo_counts(X, par, ch, repos):
    """For each candidate pair: in how many repositories do both tokens occur in the same function?"""
    Xr, Xc = X.tocsr(), X.tocsc()
    out = np.zeros(len(par), dtype=np.int64)
    for c in np.unique(ch):
        k = np.where(ch == c)[0]
        rows = Xc.indices[Xc.indptr[c]:Xc.indptr[c + 1]]
        hit = Xr[rows][:, par[k]].tocoo()
        pairs = np.unique(np.stack([hit.col, repos[rows[hit.row]]]), axis=1)
        out[k] = np.bincount(pairs[0], minlength=len(k))
    return out


def subsumption(docs, vocab_size, min_df, max_df_frac, theta, lift_min, df_ratio=1.0, repos=None, min_repos=1,
                exclude=()):
    """docs: lists of token ids -> (vocab_id, parent, df, p, lift); node 0 is the virtual root. repos: repository
    index per doc (needed for min_repos > 1); exclude: token ids that are not nodes."""
    docs = [sorted(set(d)) for d in docs]
    n_docs = len(docs)
    df = np.zeros(vocab_size, dtype=np.int64)
    for d in docs:
        df[d] += 1
    keep = np.where((df >= min_df) & (df <= max_df_frac * n_docs))[0]
    keep = keep[(keep != bp.PAD) & ~np.isin(keep, list(exclude))]
    idx = -np.ones(vocab_size, dtype=np.int64)
    idx[keep] = np.arange(len(keep))
    rows = np.repeat(np.arange(n_docs), [len(d) for d in docs])
    cols = idx[np.concatenate([np.asarray(d, dtype=np.int64) for d in docs])]
    ok = cols >= 0
    X = csr_matrix((np.ones(ok.sum(), np.float32), (rows[ok], cols[ok])), shape=(n_docs, len(keep)))
    C = (X.T @ X).tocoo()
    f = df[keep].astype(np.float64)
    par, ch = C.row, C.col
    p = C.data / f[ch]
    lift = p / (f[par] / n_docs)
    ok = (f[par] > f[ch]) & (f[par] >= df_ratio * f[ch]) & (p >= theta) & (lift >= lift_min)
    par, ch, p, lift = par[ok], ch[ok], p[ok], lift[ok]
    if min_repos > 1:
        ok = repo_counts(X, par, ch, repos) >= min_repos
        par, ch, p, lift = par[ok], ch[ok], p[ok], lift[ok]
    order = np.lexsort((par, -lift, -p, ch))      # by child; then highest p, highest lift, lowest index
    first = order[np.unique(ch[order], return_index=True)[1]]
    n = len(keep) + 1
    parent, P, Lf = np.zeros(n, dtype=np.int64), np.full(n, np.nan), np.full(n, np.nan)
    parent[0] = -1
    parent[ch[first] + 1], P[ch[first] + 1], Lf[ch[first] + 1] = par[first] + 1, p[first], lift[first]
    return np.r_[0, keep], parent, np.r_[n_docs, df[keep]], P, Lf


def depths(parent):
    dep = -np.ones(len(parent), dtype=np.int64)
    dep[0] = 0
    for i in range(len(parent)):
        path = []
        while dep[i] < 0:
            path.append(i)
            i = parent[i]
            assert len(path) <= len(parent), "cycle"
        for j in reversed(path):
            dep[j] = dep[parent[j]] + 1
    return dep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_df", type=int, default=20)
    ap.add_argument("--max_df_frac", type=float, default=0.1)
    ap.add_argument("--theta", type=float, default=0.3)
    ap.add_argument("--lift", type=float, default=5.0)
    ap.add_argument("--plen", type=int, default=256, help="code tokens used per function, as in training")
    ap.add_argument("--n_audit", type=int, default=100)
    ap.add_argument("--version", type=int, choices=[1, 2], default=1)
    ap.add_argument("--df_ratio", type=float, default=2.0, help="version 2 only")
    ap.add_argument("--min_repos", type=int, default=5, help="version 2 only")
    a = ap.parse_args()
    v2 = a.version == 2
    res, tree_path = (RES.parent / "e1_v2", OUT / "tree_v2.pt") if v2 else (RES, OUT / "tree.pt")

    from transformers import AutoTokenizer
    tok = bp.Tokenizer("subtoken", AutoTokenizer.from_pretrained("Salesforce/codet5-base"))
    _, ps = bp.load_cached(tok, CACHE)
    if v2:
        docs, repos = raw_docs(tok, a.plen)
        assert len(docs) == len(ps), (len(docs), len(ps))
        exclude = {tok.vocab[w] for w in excluded_words() if w in tok.vocab}
        kw = {"df_ratio": a.df_ratio, "repos": repos, "min_repos": a.min_repos, "exclude": exclude}
    else:
        docs, kw = [s[:a.plen] for s in ps], {}
    vid, parent, df, p, lift = subsumption(docs, tok.size, a.min_df, a.max_df_frac, a.theta, a.lift, **kw)
    dep = depths(parent)
    inv = {i: t for t, i in tok.vocab.items()}
    has = np.where(parent > 0)[0]
    nc = np.bincount(parent[1:], minlength=len(parent))
    stats = {**vars(a), "nodes": len(vid), "tokens_with_parent": len(has), "coverage": len(has) / (len(vid) - 1),
             "root_children": int(nc[0]), "isolated_tokens": int(((parent == 0) & (nc == 0)).sum()),
             "max_children_non_root": int(nc[1:].max()), "max_depth": int(dep.max()),
             "depth_counts": np.bincount(dep).tolist(), "vocab": tok.size}
    res.mkdir(parents=True, exist_ok=True)
    torch.save({"vocab_id": torch.tensor(vid), "parent": torch.tensor(parent), "df": torch.tensor(df),
                "p": torch.tensor(p), "lift": torch.tensor(lift), "stats": stats}, tree_path)
    json.dump(stats, open(res / "tree_stats.json", "w"), indent=2)
    pick = np.random.default_rng(a.version - 1).choice(has, min(a.n_audit, len(has)), replace=False)
    with open(res / "audit_edges.tsv", "w") as f:
        f.write("child\tparent\tp(parent|child)\tlift\tdf_child\tdf_parent\tsensible(1/0)\n")
        for c in pick:
            q = parent[c]
            f.write(f"{inv[vid[c]]}\t{inv[vid[q]]}\t{p[c]:.2f}\t{lift[c]:.1f}\t{df[c]}\t{df[q]}\t\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
