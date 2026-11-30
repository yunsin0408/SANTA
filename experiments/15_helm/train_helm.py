"""Exp 15: contrastive training of HELM-D (helm_backbone.HelmEncoder) as a code-search encoder, plus AdvTest eval.

One stage per call (pretrain on CodeSearchNet python pairs, or finetune on AdvTest train), same recipe shape as exp 12:
in-batch softmax over 128 (query, code) pairs, scores = -Lorentz geodesic distance / temperature, query and code
share the encoder. Dev MRR@100 on AdvTest valid after every epoch; the best epoch is kept as best.pt.

Resumable: last.pt (model + optimizers + schedulers + position) is written every --save_steps and at epoch ends; a
rerun with the same --out continues from it. A finished stage (done.json present) is skipped.

  train:  train_helm.py --data runs/xml/helm/data/pretrain.pt --init helm --out <dir> --lr 5e-5 --epochs 10
  test:   train_helm.py --eval_only <dir>/best.pt --split test --results <json>
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

SANTA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, SANTA)
import helm_backbone as hb  # noqa: E402

ADV = os.path.join(SANTA, "data/xml/retrieval_advtest/advtest")


def log(*a):
    print(time.strftime("[%m-%d %H:%M:%S]"), *a, flush=True)


def pad(seqs, pad_id, device):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    am = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s.long(); am[i, :len(s)] = 1
    return ids.to(device, non_blocking=True), am.to(device, non_blocking=True)


def load_model(init, grad_ckpt=False):
    if init == "helm":
        return hb.HelmEncoder(grad_checkpointing=grad_ckpt)
    m = hb.HelmEncoder(load_weights=False, grad_checkpointing=grad_ckpt)
    sd = torch.load(init, map_location="cpu", weights_only=True)
    m.load_state_dict(sd.get("model", sd))
    return m


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def encode_texts(model, tok, texts, max_len, device, bs=256, bf16=True):
    model.eval()
    enc = tok(texts, add_special_tokens=False, truncation=True, max_length=max_len - 2)["input_ids"]
    seqs = [torch.tensor([tok.bos_token_id] + x + [tok.eos_token_id]) for x in enc]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))   # length-bucketed batches
    out = torch.empty(len(seqs), model.decoder.width, device=device)
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        ids, am = pad([seqs[j] for j in idx], tok.pad_token_id, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
            out[idx] = model(ids, am).float()
    return out


def read_jsonl(path, id_field, text_field):
    ids, texts = [], []
    for line in open(path):
        if line.strip():
            r = json.loads(line); ids.append(str(r[id_field])); texts.append(r[text_field])
    return ids, texts


@torch.no_grad()
def evaluate(model, tok, split, device, q_max_len=50, p_max_len=256, bf16=True, limit=0):
    """MRR@100 (rank of the first relevant doc, 0 beyond 100), as evaluate_xml/evaluate_xml.py computes it."""
    cids, ctexts = read_jsonl(f"{ADV}/corpus.{split}.jsonl", "docid", "structured")
    qids, qtexts = read_jsonl(f"{ADV}/queries.{split}.jsonl", "qid", "text")
    if limit:  # quick checks only
        cids, ctexts, qids, qtexts = cids[:limit], ctexts[:limit], qids[:limit], qtexts[:limit]
    qrels = {}
    with open(f"{ADV}/qrels.{split}.tsv") as f:
        next(f)
        for line in f:
            q, d, s = line.rstrip("\n").split("\t")
            if int(s) > 0:
                qrels.setdefault(q, set()).add(d)
    P = encode_texts(model, tok, ctexts, p_max_len, device, bf16=bf16)
    Q = encode_texts(model, tok, qtexts, q_max_len, device, bf16=bf16)
    col = {d: i for i, d in enumerate(cids)}
    rr, dpos = [], []
    for i in range(0, len(qids), 1024):
        s = hb.lorentz_scores(Q[i:i + 1024], P, model.k)
        for r, qid in enumerate(qids[i:i + 1024]):
            rel = [col[d] for d in qrels.get(qid, ()) if d in col]
            if not rel:
                rr.append(0.0); continue
            best = s[r, rel].max()
            rank = int((s[r] > best).sum()) + 1
            rr.append(1.0 / rank if rank <= 100 else 0.0)
            dpos.append(-float(best))
    model.train()
    return {"eval_mrr": sum(rr) / len(rr), "n_queries": len(rr), "mean_pos_dist": sum(dpos) / max(len(dpos), 1)}


# ---------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--init", default="helm"); ap.add_argument("--out")
    ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=128); ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.03); ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--save_steps", type=int, default=1000)
    ap.add_argument("--log_steps", type=int, default=50); ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--bf16", type=int, default=1); ap.add_argument("--grad_ckpt", type=int, default=0)
    ap.add_argument("--eval_only"); ap.add_argument("--split", default="test"); ap.add_argument("--results")
    ap.add_argument("--eval_limit", type=int, default=0)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = hb.load_tokenizer()

    if a.eval_only:
        model = load_model(a.eval_only).to(device)
        res = evaluate(model, tok, a.split, device, bf16=bool(a.bf16), limit=a.eval_limit)
        res["model"] = a.eval_only
        log(res)
        if a.results:
            json.dump(res, open(a.results, "w"), indent=2)
        return

    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(f"{a.out}/done.json"):
        log("stage already done:", open(f"{a.out}/done.json").read()); return
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=2)
    random.seed(a.seed); torch.manual_seed(a.seed)

    data = torch.load(a.data, weights_only=False)
    Qs, Ps = data["q"], data["p"]
    n = len(Qs); steps_per_epoch = n // a.bs; total = steps_per_epoch * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    log(f"{n} pairs, {steps_per_epoch} steps/epoch, {total} steps, lr {a.lr}, temp {a.temp}")

    model = load_model(a.init, bool(a.grad_ckpt)).to(device)
    model.train()
    import geoopt
    man = [p for p in model.parameters() if isinstance(p, geoopt.ManifoldParameter)]
    euc_decay = [p for nme, p in model.named_parameters()
                 if not isinstance(p, geoopt.ManifoldParameter) and p.ndim >= 2]
    euc_nodecay = [p for nme, p in model.named_parameters()
                   if not isinstance(p, geoopt.ManifoldParameter) and p.ndim < 2]
    opt_e = torch.optim.AdamW([{"params": euc_decay, "weight_decay": a.wd},
                               {"params": euc_nodecay, "weight_decay": 0.0}], lr=a.lr)
    opt_h = geoopt.optim.RiemannianAdam(man, lr=a.lr, weight_decay=0.0, stabilize=10)
    warm = int(a.warmup * total)
    sched_fn = lambda s: (s + 1) / max(warm, 1) if s < warm else max(0.0, (total - s) / max(total - warm, 1))
    sch_e = torch.optim.lr_scheduler.LambdaLR(opt_e, sched_fn)
    sch_h = torch.optim.lr_scheduler.LambdaLR(opt_h, sched_fn)

    step, best, history, skipped_nonfinite = 0, -1.0, [], 0
    if os.path.exists(f"{a.out}/last.pt"):
        st = torch.load(f"{a.out}/last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt_e.load_state_dict(st["opt_e"]); opt_h.load_state_dict(st["opt_h"])
        sch_e.load_state_dict(st["sch_e"]); sch_h.load_state_dict(st["sch_h"])
        step, best, history = st["step"], st["best"], st["history"]
        skipped_nonfinite = st.get("skipped_nonfinite", 0)
        torch.set_rng_state(st["rng"])
        log(f"resumed at step {step}, best dev {best:.4f}")

    def save_last():
        tmp = f"{a.out}/last.pt.tmp"
        torch.save({"model": model.state_dict(), "opt_e": opt_e.state_dict(), "opt_h": opt_h.state_dict(),
                    "sch_e": sch_e.state_dict(), "sch_h": sch_h.state_dict(), "step": step, "best": best,
                    "history": history, "rng": torch.get_rng_state(), "skipped_nonfinite": skipped_nonfinite}, tmp)
        os.replace(tmp, f"{a.out}/last.pt")

    def dev_eval(tag):
        nonlocal best
        res = evaluate(model, tok, "dev", device, bf16=bool(a.bf16), limit=a.eval_limit)
        res.update(step=step, tag=tag); history.append(res)
        improved = res["eval_mrr"] > best
        if improved:
            best = res["eval_mrr"]
            torch.save({"model": model.state_dict(), "step": step, "dev": res}, f"{a.out}/best.pt")
        log(f"DEV {tag} step {step}: MRR {res['eval_mrr']:.4f} (best {best:.4f}{' *' if improved else ''}), "
            f"pos dist {res['mean_pos_dist']:.3f}")
        json.dump(history, open(f"{a.out}/dev_history.json", "w"), indent=2)

    if step == 0 and not history:
        dev_eval("init")
    t0, acc = time.time(), {"loss": 0.0, "acc": 0.0, "dpos": 0.0, "dneg": 0.0, "gn": 0.0, "n": 0}
    while step < total:
        epoch, k = divmod(step, steps_per_epoch)
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(a.seed * 1000 + epoch)).tolist()
        for b in range(k, steps_per_epoch):
            if step >= total:
                break
            idx = perm[b * a.bs:(b + 1) * a.bs]
            qi, qm = pad([Qs[i] for i in idx], tok.pad_token_id, device)
            pi, pm = pad([Ps[i] for i in idx], tok.pad_token_id, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(a.bf16)):
                q = model(qi, qm); p = model(pi, pm)
            s = hb.lorentz_scores(q, p, model.k)
            target = torch.arange(len(idx), device=device)
            loss = F.cross_entropy(s / a.temp, target)
            if not torch.isfinite(loss):
                skipped_nonfinite += 1; opt_e.zero_grad(set_to_none=True); opt_h.zero_grad(set_to_none=True)
                log(f"non-finite loss at step {step} (total skipped {skipped_nonfinite})")
                if skipped_nonfinite > 50:
                    raise RuntimeError("too many non-finite losses")
                step += 1; sch_e.step(); sch_h.step(); continue
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(gn):
                opt_e.step(); opt_h.step()
            else:
                skipped_nonfinite += 1
            opt_e.zero_grad(set_to_none=True); opt_h.zero_grad(set_to_none=True)
            sch_e.step(); sch_h.step(); step += 1
            with torch.no_grad():
                eye = torch.eye(len(idx), device=device, dtype=torch.bool)
                acc["loss"] += loss.item(); acc["acc"] += (s.argmax(1) == target).float().mean().item()
                acc["dpos"] += -s[eye].mean().item(); acc["dneg"] += -s[~eye].mean().item()
                acc["gn"] += float(gn); acc["n"] += 1
            if step % a.log_steps == 0:
                m = acc.pop("n"); dt = (time.time() - t0) / m
                log(f"step {step}/{total} ep {step / steps_per_epoch:.2f} loss {acc['loss'] / m:.4f} "
                    f"inbatch_acc {acc['acc'] / m:.3f} d+ {acc['dpos'] / m:.3f} d- {acc['dneg'] / m:.3f} "
                    f"gnorm {acc['gn'] / m:.2f} lr {sch_e.get_last_lr()[0]:.2e} {dt:.3f}s/step "
                    f"eta {dt * (total - step) / 3600:.1f}h")
                t0, acc = time.time(), {k_: 0.0 for k_ in acc}; acc["n"] = 0
            if step % steps_per_epoch == 0 or step == total:
                dev_eval(f"epoch{step / steps_per_epoch:.2f}"); save_last()
            elif step % a.save_steps == 0:
                save_last()
    json.dump({"best_dev_mrr": best, "steps": step, "skipped_nonfinite": skipped_nonfinite},
              open(f"{a.out}/done.json", "w"), indent=2)
    log(f"done: best dev {best:.4f}")


if __name__ == "__main__":
    main()
