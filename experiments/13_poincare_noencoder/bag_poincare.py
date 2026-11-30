"""Encoder-free retrieval on AdvTest: CodeT5 removed, every token is a point learned directly in the Poincare ball.

Text -> point: CodeT5 BPE ids (tokenizer only, no model) -> per-token points -> Einstein midpoint (Poincare) or
arithmetic mean (Euclidean control). Score = -distance / temperature, in-batch InfoNCE (the softmax-over-distances loss
of Nickel & Kiela 2017, which is InfoNCE with temperature 1). Manifold, distance, Riemannian gradient, retraction and
optimizer come from facebookresearch/poincare-embeddings (third_party/poincare-embeddings, hype/), unmodified.

Stages: optional CSN python pretraining on the SDA pairs (docstring -> code; MEP needs a decoder, so it is dropped) ->
AdvTest finetuning. Best epoch per stage by AdvTest valid MRR; test on AdvTest test (19,210 x 19,210), MRR with the
same top-100 cutoff as evaluate_xml/evaluate_xml.py. --mode bm25 gives a lexical reference on the same tokens.
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "third_party" / "poincare-embeddings"))
from hype.manifolds import EuclideanManifold, PoincareManifold  # noqa: E402
from hype.manifolds.poincare import Distance  # noqa: E402
from hype.rsgd import RiemannianSGD  # noqa: E402

ADV = REPO / "data/xml/retrieval_advtest/advtest"
CSN = REPO / "data/processed/code/python"
VOCAB, SENTINEL_LO, PAD = 32100, 32000, 0  # CodeT5: <extra_id_*> = 32000..32099, pad = 0
EPS = 1e-5


# ---------------------------------------------------------------- tokenizers
# --tokenizer codet5: CodeT5 BPE ids as-is (exp 13 stage A/B).
# --tokenizer subtoken: identifier subtokens -- split on non-alphanumerics, snake_case and camelCase, lowercase, strip a
# plural "s", drop digits, a few stopwords and AdvTest's obfuscation names (func / arg). Training pairs are the same
# pre-tokenized CodeT5 rows, decoded back to text, so only the tokenization differs from the codet5 runs.
# BM25 on AdvTest test: codet5 0.121 -> subtoken 0.264 (2026-11-15 CPU check).
STOP = {"arg", "func", "the", "a", "of", "to", "and", "is", "in", "for"}


def subtokens(s):
    out = []
    for w in re.findall(r"[A-Za-z0-9]+", s):
        for p in re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", w):
            p = p.lower()
            if p.isdigit() or p in STOP:
                continue
            out.append(p[:-1] if len(p) > 3 and p.endswith("s") else p)
    return out


class Tokenizer:
    """Maps text (eval) and CodeT5 id lists (training rows) to this run's ids; 0 is PAD in both vocabularies."""

    def __init__(self, kind, codet5):
        self.kind, self.codet5, self.vocab = kind, codet5, None
        self.size = VOCAB if kind == "codet5" else None

    def build(self, train_seqs):
        """subtoken: vocabulary = every subtoken seen in the training text (ids from 1); repeated calls extend it."""
        if self.kind == "subtoken":
            self.vocab = self.vocab or {}
            for s in train_seqs:
                for t in s:
                    self.vocab.setdefault(t, len(self.vocab) + 1)
            self.size = len(self.vocab) + 1

    def from_ids(self, seqs):
        """Training rows (CodeT5 ids, sentinels removed) -> subtoken strings; ids unchanged for codet5."""
        if self.kind == "codet5":
            return seqs
        return [subtokens(t) for t in self.codet5.batch_decode(seqs)]

    def ids(self, toks):
        """Subtoken strings -> ids; tokens unseen in training are dropped."""
        if self.kind == "codet5":
            return toks
        return [[self.vocab[t] for t in s if t in self.vocab] for s in toks]

    def encode_text(self, texts):
        if self.kind == "codet5":
            return self.codet5(texts, add_special_tokens=False)["input_ids"]
        return self.ids([subtokens(t) for t in texts])


# ---------------------------------------------------------------- data
def read_pairs(path, n=None):
    """Pre-tokenized SANTA jsonl -> (query ids, code ids). Pretrain rows have MEP sentinels in the code and the masked
    spans in labels; for an order-free bag, code minus sentinels + labels minus sentinels is the full code bag."""
    qs, ps = [], []
    with open(path) as f:
        for i, line in enumerate(f):
            if n and i >= n:
                break
            d = json.loads(line)
            p = d["positives"][0] + d.get("labels", [])
            qs.append([t for t in d["query"] if t < SENTINEL_LO])
            ps.append([t for t in p if t < SENTINEL_LO])
    return qs, ps


def read_eval(split, tok, qlen, plen):
    def enc(texts, n):
        return [ids[:n] for ids in tok.encode_text(texts)]
    corpus = [json.loads(l) for l in open(ADV / f"corpus.{split}.jsonl")]
    queries = [json.loads(l) for l in open(ADV / f"queries.{split}.jsonl")]
    qrels = {}
    for l in list(open(ADV / f"qrels.{split}.tsv"))[1:]:
        q, d, _ = l.split("\t")
        qrels[q] = d
    doc_idx = {c["docid"]: i for i, c in enumerate(corpus)}
    gold = torch.tensor([doc_idx[qrels[q["qid"]]] for q in queries])
    return enc([q["text"] for q in queries], qlen), enc([c["structured"] for c in corpus], plen), gold


def pad(seqs, maxlen):
    out = torch.zeros(len(seqs), maxlen, dtype=torch.long)
    for i, s in enumerate(seqs):
        s = s[:maxlen] or [PAD]  # an empty bag pools to the origin
        out[i, :len(s)] = torch.tensor(s)
    return out


def load_cached(tok, path):
    """AdvTest finetuning pairs as this run's ids, plus the vocabulary (subtoken tokenizer only). Same content and id
    order as the uncached path in main(); written atomically so parallel runs can share it."""
    path = Path(path)
    if path.exists():
        c = torch.load(path, weights_only=False)
        tok.vocab, tok.size = c["vocab"], len(c["vocab"]) + 1
        return c["q"], c["p"]
    qs, ps = read_pairs(CSN / "finetune/python.jsonl")
    qs, ps = tok.from_ids(qs), tok.from_ids(ps)
    tok.build(qs + ps)
    q, p = tok.ids(qs), tok.ids(ps)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{random.getrandbits(32)}")
    torch.save({"vocab": tok.vocab, "q": q, "p": p}, tmp)
    tmp.replace(path)
    return q, p


# ---------------------------------------------------------------- model
class Bag(torch.nn.Module):
    def __init__(self, geometry, dim, temperature, vocab=VOCAB, agg="midpoint", euclid_dist="sq"):
        super().__init__()
        self.geometry, self.agg, self.euclid_dist = geometry, agg, euclid_dist
        self.manifold = PoincareManifold(eps=EPS) if geometry == "poincare" else EuclideanManifold()
        self.emb = torch.nn.Embedding(vocab, dim, padding_idx=PAD)
        self.manifold.init_weights(self.emb)  # uniform(-1e-4, 1e-4), as in the repo
        self.temperature = temperature

    def encode(self, ids):
        mask = (ids != PAD).float().unsqueeze(-1)
        x = self.emb(ids)
        if self.agg == "tangent":
            # sum / sqrt(n) in the tangent space at the origin, so long bags don't shrink toward the centre the way a
            # mean (or the Einstein midpoint) does. Euclidean: the same sum / sqrt(n) on raw vectors.
            n = mask.sum(1).clamp(min=1).sqrt()
            if self.geometry == "euclidean":
                return (x * mask).sum(1) / n
            r = x.norm(dim=-1, keepdim=True).clamp(min=EPS, max=1 - EPS)
            v = ((torch.atanh(r) / r * x) * mask).sum(1) / n  # log_0
            vn = v.norm(dim=-1, keepdim=True).clamp(min=EPS)
            return torch.tanh(vn).clamp(max=1 - EPS) * v / vn  # exp_0
        if self.geometry == "euclidean":
            return (x * mask).sum(1) / mask.sum(1).clamp(min=1)
        # Einstein midpoint: Poincare -> Klein, Lorentz-factor weighted mean, -> Poincare
        k = 2 * x / (1 + (x * x).sum(-1, keepdim=True))
        gamma = 1 / (1 - (k * k).sum(-1, keepdim=True)).clamp(min=EPS).sqrt()
        w = gamma * mask
        m = (w * k).sum(1) / w.sum(1).clamp(min=EPS)
        return m / (1 + (1 - (m * m).sum(-1, keepdim=True)).clamp(min=EPS).sqrt())

    def train_scores(self, q, p):
        """(B, d), (B, d) -> (B, B) = -distance / T, through the repo's distance (with its hand-written backward)."""
        B = q.size(0)
        u = q.unsqueeze(1).expand(B, B, -1).reshape(B * B, -1)
        v = p.unsqueeze(0).expand(B, B, -1).reshape(B * B, -1)
        d = self.manifold.distance(u, v).view(B, B)
        if self.geometry == "euclidean" and self.euclid_dist == "linear":  # repo's Euclidean distance is squared
            d = (d + EPS).sqrt()
        return -d / self.temperature

    @torch.no_grad()
    def eval_scores(self, q, p):
        """Same distance, all pairs at once (closed form; checked against the repo's Distance in check())."""
        if self.geometry == "euclidean":
            d = torch.cdist(q, p)
            return -d if self.euclid_dist == "linear" else -d.pow(2)
        sq_q, sq_p = (q * q).sum(-1).clamp(max=1 - EPS), (p * p).sum(-1).clamp(max=1 - EPS)
        sqd = (sq_q[:, None] + sq_p[None] - 2 * q @ p.T).clamp(min=0)
        x = 1 + 2 * sqd / ((1 - sq_q)[:, None] * (1 - sq_p)[None])
        return -torch.arccosh(x.clamp(min=1))

    def optim_params(self):
        m = self.manifold
        # the repo's RSGD calls expm(p, d_p) without normalize; its training loop renorms on lookup instead.
        # Renorming right after the step keeps every stored point inside the ball (Euclidean: no-op, max_norm None).
        return [{"params": self.emb.parameters(), "rgrad": m.rgrad,
                 "expm": lambda p, d_p: m.expm(p, d_p, normalize=True)}]


@torch.no_grad()
def encode_all(model, seqs, maxlen, dev, bs=1024):
    return torch.cat([model.encode(pad(seqs[i:i + bs], maxlen).to(dev)) for i in range(0, len(seqs), bs)])


@torch.no_grad()
def mrr(score_fn, Q, P, gold, cutoff=100, bs=512):
    rr = []
    for i in range(0, len(Q), bs):
        s = score_fn(Q[i:i + bs], P)
        g = s.gather(1, gold[i:i + bs, None].to(s.device))
        rank = 1 + (s > g).sum(1)
        rr.append(torch.where(rank <= cutoff, 1.0 / rank.float(), torch.zeros_like(rank, dtype=torch.float)))
    return torch.cat(rr).mean().item()


# ---------------------------------------------------------------- training
def run_stage(model, pairs, dev_data, a, stage, out_dir, log):
    qs, ps = pairs
    dq, dp, dgold = dev_data
    devc = next(model.parameters()).device
    opt = RiemannianSGD(model.optim_params(), lr=a.lr)
    n = len(qs)
    steps_per_epoch = n // a.batch
    best, best_ep, step = -1.0, -1, 0
    for ep in range(1, a.epochs + 1):
        order = list(range(n))
        random.shuffle(order)
        t0, tot = time.time(), 0.0
        for b in range(steps_per_epoch):
            idx = order[b * a.batch:(b + 1) * a.batch]
            q = model.encode(pad([qs[i] for i in idx], a.qlen).to(devc))
            p = model.encode(pad([ps[i] for i in idx], a.plen).to(devc))
            s = model.train_scores(q, p)
            loss = torch.nn.functional.cross_entropy(s, torch.arange(len(idx), device=devc))
            opt.zero_grad()
            loss.backward()
            # burn-in as in the repo: lr x 0.01 at the start, so points spread angularly before moving outward
            opt.step(lr=a.lr * (a.burnin_mult if step < a.burnin else 1.0))
            step += 1
            tot += loss.item()
            if not math.isfinite(loss.item()):
                if a.patience and best >= 0:   # extension runs: a diverged run keeps its best epoch so far
                    log({"stage": stage, "epoch": ep, "stopped": f"non-finite loss at step {step}"})
                    model.load_state_dict(torch.load(out_dir / f"{stage}_best.pt", map_location=devc))
                    return {"best_dev_mrr": best, "best_epoch": best_ep, "last_epoch": ep, "diverged": True}
                raise RuntimeError(f"non-finite loss at step {step}")
        model.eval()
        dev = mrr(model.eval_scores, encode_all(model, dq, a.qlen, devc), encode_all(model, dp, a.plen, devc), dgold)
        model.train()
        norms = model.emb.weight.detach().norm(dim=-1)
        rec = {"stage": stage, "epoch": ep, "loss": tot / steps_per_epoch, "dev_mrr": dev,
               "emb_norm_mean": norms.mean().item(), "emb_norm_max": norms.max().item(), "sec": time.time() - t0}
        log(rec)
        if dev > best:
            best, best_ep = dev, ep
            torch.save(model.state_dict(), out_dir / f"{stage}_best.pt")
        elif a.patience and ep - best_ep >= a.patience:
            log({"stage": stage, "epoch": ep, "stopped": f"no dev gain for {a.patience} epochs"})
            break
    model.load_state_dict(torch.load(out_dir / f"{stage}_best.pt", map_location=devc))
    return {"best_dev_mrr": best, "best_epoch": best_ep, "last_epoch": ep}


def bm25(a, tok, res):
    from scipy import sparse
    if tok.kind == "subtoken":  # BM25 needs no training: vocabulary = test corpus + queries
        tok.build([subtokens(json.loads(l)["structured"]) for l in open(ADV / "corpus.test.jsonl")])
        tok.build([subtokens(json.loads(l)["text"]) for l in open(ADV / "queries.test.jsonl")])
    tq, tp, tgold = read_eval("test", tok, a.qlen, a.plen)
    V = tok.size

    def mat(seqs):
        rows, cols = [], []
        for i, s in enumerate(seqs):
            rows += [i] * len(s)
            cols += s
        return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(seqs), V))
    k1, b = 1.2, 0.75
    tf = mat(tp)
    dl = np.asarray(tf.sum(1)).ravel()
    df = np.asarray((tf > 0).sum(0)).ravel()
    idf = np.log(1 + (len(tp) - df + 0.5) / (df + 0.5)).astype(np.float32)
    tf = tf.tocoo()
    w = tf.data * (k1 + 1) / (tf.data + k1 * (1 - b + b * dl[tf.row] / dl.mean()))
    W = sparse.csr_matrix((w * idf[tf.col], (tf.row, tf.col)), shape=tf.shape)
    Q = mat([sorted(set(s)) for s in tq])
    P = torch.tensor(W.T.toarray().T, dtype=torch.float32)  # dense (19210 x 32100) is ~2.5 GB; fine on GPU
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Pd = P.to(dev)
    Qd = torch.tensor(Q.toarray(), dtype=torch.float32)
    test = mrr(lambda q, p: q.to(dev) @ p.T, Qd, Pd, tgold, bs=256)
    json.dump({"eval_mrr": test, "k1": k1, "b": b}, open(res / "eval_test.json", "w"), indent=2)
    print("test MRR", test)


def check(dev):
    """The closed-form all-pairs Poincare distance used at eval = the repo's Distance."""
    m = Bag("poincare", 16, 1.0)
    u, v = torch.rand(5, 16) * 0.2, torch.rand(7, 16) * 0.2
    ref = torch.stack([Distance.apply(u[i:i + 1].expand(7, -1), v, EPS) for i in range(5)])
    assert torch.allclose(-m.eval_scores(u, v), ref, atol=1e-4), (m.eval_scores(u, v), ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", choices=["bag", "bm25"], default="bag")
    ap.add_argument("--geometry", choices=["poincare", "euclidean"], default="poincare")
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1.0)
    ap.add_argument("--burnin", type=int, default=500, help="steps at lr x burnin_mult")
    ap.add_argument("--burnin_mult", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--pretrain_epochs", type=int, default=0, help="CSN python SDA pretraining epochs (0 = none)")
    ap.add_argument("--qlen", type=int, default=50)
    ap.add_argument("--plen", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None, help="cap training pairs (quick probes)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tokenizer", choices=["codet5", "subtoken"], default="codet5")
    ap.add_argument("--agg", choices=["midpoint", "tangent"], default="midpoint",
                    help="midpoint: Einstein midpoint (Poincare) / mean (Euclidean); tangent: sum/sqrt(n) at origin")
    ap.add_argument("--euclid_dist", choices=["sq", "linear"], default="sq", help="Euclidean control's distance")
    ap.add_argument("--patience", type=int, default=0, help="stop after N epochs without a dev gain (0 = never)")
    ap.add_argument("--cache", help="tokenized AdvTest training pairs (subtoken, no pretraining, no --limit)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--results_root", default=str(REPO / "results/13_poincare_noencoder"))
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    from transformers import AutoTokenizer
    tok = Tokenizer(a.tokenizer, AutoTokenizer.from_pretrained("Salesforce/codet5-base"))
    res = Path(a.results_root) / a.tag
    out = REPO / "runs/xml/poincare_noencoder" / a.tag
    res.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(res / "config.json", "w"), indent=2)
    if a.mode == "bm25":
        return bm25(a, tok, res)

    if a.cache and (a.tokenizer != "subtoken" or a.pretrain_epochs or a.limit):
        ap.error("--cache needs --tokenizer subtoken, no pretraining and no --limit")
    dev = a.device
    check(dev)
    logf = open(res / "train_log.jsonl", "w")

    def log(rec):
        print(json.dumps(rec), flush=True)
        logf.write(json.dumps(rec) + "\n")
        logf.flush()

    # training rows -> this tokenizer's strings; the vocabulary comes from training text only (unseen eval tokens drop)
    stages = ([("pretrain", CSN / "pretrain/python.jsonl")] if a.pretrain_epochs else []) + \
             [("finetune", CSN / "finetune/python.jsonl")]
    data = {}
    if a.cache:
        data["finetune"] = load_cached(tok, a.cache)
    else:
        for stage, path in stages:
            qs, ps = read_pairs(path, a.limit)
            data[stage] = (tok.from_ids(qs), tok.from_ids(ps))
            tok.build(data[stage][0] + data[stage][1])
        data = {s: (tok.ids(q), tok.ids(p)) for s, (q, p) in data.items()}
    log({"tokenizer": a.tokenizer, "vocab": tok.size})

    model = Bag(a.geometry, a.dim, a.temperature, tok.size, a.agg, a.euclid_dist).to(dev)
    dev_data = read_eval("dev", tok, a.qlen, a.plen)
    if a.pretrain_epochs:
        e = a.epochs
        a.epochs = a.pretrain_epochs
        r = run_stage(model, data["pretrain"], dev_data, a, "pretrain", out, log)
        a.epochs = e
        json.dump(r, open(res / "best_dev_pretrain.json", "w"), indent=2)
    r = run_stage(model, data["finetune"], dev_data, a, "finetune", out, log)
    json.dump(r, open(res / "best_dev_finetune.json", "w"), indent=2)

    tq, tp, tgold = read_eval("test", tok, a.qlen, a.plen)
    model.eval()
    test = mrr(model.eval_scores, encode_all(model, tq, a.qlen, dev), encode_all(model, tp, a.plen, dev), tgold)
    json.dump({"eval_mrr": test, **r}, open(res / "eval_test.json", "w"), indent=2)
    log({"test_mrr": test})


if __name__ == "__main__":
    main()
