"""AdvTest finetuning of a pretrained SANTA (CodeT5 + Poincare) model with optional add-ons, outside the HF Trainer.

Exp 16 (ast_branch.py) and exp 17 (hyplora.py) need extra inputs (syntax trees) or frozen bases, which OpenMatch's
trainer and index/eval scripts do not support, so this loop re-implements exp 12's finetune stage (ft_temp005):
same data (data/processed/code/python/finetune/python.jsonl, CodeT5 ids, encode_plus truncation as trainer.Sdataset),
q/p padded to 50/256 (QPCollator), in-batch softmax over batch 128 with -Poincare distance / 0.05 (SModel), AdamW
(HF defaults: wd 0, eps 1e-8), linear decay without warmup, grad-norm clip 1.0, bf16 autocast, 12 epochs.
Model selection differs slightly: AdvTest valid MRR@100 after every epoch (exp 12 compared the last 3 checkpoints).
Variant "full" is plain ft_temp005 in this loop -- the control the others are compared with.

Variants:
  full       finetune all of CodeT5 (lr --lr)
  ast_hyp    full + syntax-tree branch in a Poincare ball (c = 1), branch lr --branch_lr
  ast_flat   same branch with c = 0 (Euclidean): the control for "does hyperbolic tree encoding help"
  hyplora    CodeT5 frozen, HypLoRA adapters (r 32, alpha 64) on q/k/v/o/wi/wo, lr --adapter_lr
  lora       same with plain LoRA: the Euclidean control for HypLoRA

Resumable: last.pt every --save_steps and at epoch ends; a rerun with the same --out continues. done.json = finished.
  train: santa_ft.py --variant ast_hyp --init <pretrain best_dev> --out <dir>
  test:  santa_ft.py --variant ast_hyp --init <pretrain best_dev> --eval_only <dir>/best.pt --split test --results x.json
"""
import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

SANTA = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SANTA)
sys.path.insert(0, os.path.join(SANTA, "OpenMatch", "src"))
from transformers import AutoTokenizer  # noqa: E402

from model import SModel, poincare_scores  # noqa: E402
from openmatch.arguments import ModelArguments  # noqa: E402
from santa_arguments import SantaArguments  # noqa: E402

ADV = os.path.join(SANTA, "data/xml/retrieval_advtest/advtest")
FT_DATA = os.path.join(SANTA, "data/processed/code/python/finetune/python.jsonl")
VARIANTS = ("full", "ast_hyp", "ast_flat", "hyplora", "lora")


def log(*a):
    print(time.strftime("[%m-%d %H:%M:%S]"), *a, flush=True)


class FTModel(torch.nn.Module):
    def __init__(self, init, variant, ast_dir, grad_ckpt=False):
        super().__init__()
        self.variant = variant
        self.smodel = SModel.build(model_args=ModelArguments(model_name_or_path=init),
                                   santa_args=SantaArguments(use_generate=False))
        assert self.smodel.similarity == "poincare" and self.smodel.pooling == "first"
        lm = self.smodel.lm_q
        if grad_ckpt:
            lm.gradient_checkpointing_enable(); lm.config.use_cache = False
        self.branch = None
        if variant.startswith("ast"):
            from ast_branch import ASTBranch
            vocab = json.load(open(os.path.join(ast_dir, "vocab.json")))
            self.branch = ASTBranch(max(vocab.values()) + 1, c=1.0 if variant == "ast_hyp" else 0.0,
                                    out_dim=lm.config.d_model)
        if variant in ("hyplora", "lora"):
            from hyplora import add_adapters
            n = add_adapters(lm, "hyp" if variant == "hyplora" else "std")
            log(f"{variant}: {n} adapted linear layers")
            if grad_ckpt:
                lm.enable_input_require_grads()

    def encode_q(self, q):
        _, reps = self.smodel.encode_query(q)
        return self.smodel.to_ball(reps)

    def encode_p(self, p, ast=None):
        _, reps, _ = self.smodel.encode_passage(p, torch.tensor([0], device=p["input_ids"].device))
        x = self.smodel.to_ball(reps)
        if self.branch is not None:
            x = self.branch.fuse(x, self.branch(*ast))
        return x


def trainable_state(model):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v for k, v in model.state_dict().items() if k in names}


# ---------------------------------------------------------------- evaluation
def read_jsonl(path, id_field, text_field):
    ids, texts = [], []
    for line in open(path):
        if line.strip():
            r = json.loads(line); ids.append(str(r[id_field])); texts.append(r[text_field])
    return ids, texts


@torch.no_grad()
def evaluate(model, tok, split, device, ast_dir, bs=128, limit=0, bf16=True):
    """AdvTest MRR@100 with the tokenization of evaluate_xml/index_xml.py (padding to max_length, truncation)."""
    was_training = model.training
    model.eval()
    cids, ctexts = read_jsonl(f"{ADV}/corpus.{split}.jsonl", "docid", "structured")
    qids, qtexts = read_jsonl(f"{ADV}/queries.{split}.jsonl", "qid", "text")
    if limit:
        cids, ctexts, qids, qtexts = cids[:limit], ctexts[:limit], qids[:limit], qtexts[:limit]
    store = None
    if model.branch is not None:
        from ast_branch import ASTStore
        store = ASTStore(os.path.join(ast_dir, f"{split}.pt"))
    qrels = {}
    with open(f"{ADV}/qrels.{split}.tsv") as f:
        next(f)
        for line in f:
            q, d, s = line.rstrip("\n").split("\t")
            if int(s) > 0:
                qrels.setdefault(q, set()).add(d)
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda")

    def enc(texts, max_len, is_q):
        out = []
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], max_length=max_len, padding="max_length", truncation=True,
                    return_tensors="pt").to(device)
            with torch.autocast(**amp):
                if is_q:
                    out.append(model.encode_q(dict(b)).float())
                else:
                    ast = store.batch(range(i, min(i + bs, len(texts))), device) if store else None
                    out.append(model.encode_p(dict(b), ast).float())
        return torch.cat(out)

    P, Q = enc(ctexts, 256, False), enc(qtexts, 50, True)
    col = {d: i for i, d in enumerate(cids)}
    rr = []
    for i in range(0, len(qids), 1024):
        s = poincare_scores(Q[i:i + 1024], P)
        for r, qid in enumerate(qids[i:i + 1024]):
            rel = [col[d] for d in qrels.get(qid, ()) if d in col]
            if not rel:
                rr.append(0.0); continue
            rank = int((s[r] > s[r, rel].max()).sum()) + 1
            rr.append(1.0 / rank if rank <= 100 else 0.0)
    model.train(was_training)
    return {"eval_mrr": sum(rr) / len(rr), "n_queries": len(rr)}


# ---------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--init", default=os.path.join(SANTA, "runs/xml/advtest/ft_temp005/pretrain/checkpoints/best_dev"))
    ap.add_argument("--out"); ap.add_argument("--ast_dir", default=os.path.join(SANTA, "runs/xml/ast"))
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--branch_lr", type=float, default=1e-3)
    ap.add_argument("--adapter_lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.05); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--q_max_len", type=int, default=50); ap.add_argument("--p_max_len", type=int, default=256)
    ap.add_argument("--save_steps", type=int, default=1000); ap.add_argument("--log_steps", type=int, default=50)
    ap.add_argument("--bf16", type=int, default=1); ap.add_argument("--grad_ckpt", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--train_limit", type=int, default=0)
    ap.add_argument("--eval_limit", type=int, default=0)
    ap.add_argument("--eval_only"); ap.add_argument("--split", default="test"); ap.add_argument("--results")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(a.seed); torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.init, use_fast=False)
    model = FTModel(a.init, a.variant, a.ast_dir, bool(a.grad_ckpt)).to(device)

    if a.eval_only:
        model.load_state_dict(torch.load(a.eval_only, map_location="cpu", weights_only=True)["model"], strict=False)
        res = evaluate(model, tok, a.split, device, a.ast_dir, limit=a.eval_limit, bf16=bool(a.bf16))
        res.update(model=a.eval_only, variant=a.variant)
        log(res)
        if a.results:
            json.dump(res, open(a.results, "w"), indent=2)
        return

    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(f"{a.out}/done.json"):
        log("already done:", open(f"{a.out}/done.json").read()); return
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=2)

    # data: CodeT5 ids -> encode_plus (adds <s> </s>, truncates) exactly as trainer.Sdataset.create_one_example
    rows = []
    with open(FT_DATA) as f:
        for i, line in enumerate(f):
            if a.train_limit and i >= a.train_limit:
                break
            r = json.loads(line)
            rows.append((r["query"], r["positives"][0]))
    enc = lambda ids, n: tok.encode_plus(ids, truncation="only_first", max_length=n, padding=False,
                                          return_attention_mask=False, return_token_type_ids=False)["input_ids"]
    Q = [enc(q, a.q_max_len) for q, _ in rows]
    P = [enc(p, a.p_max_len) for _, p in rows]
    del rows
    store = None
    if model.branch is not None:
        from ast_branch import ASTStore
        store = ASTStore(os.path.join(a.ast_dir, "train.pt"))
        assert len(store) >= len(P)
    n = len(Q); steps_per_epoch = n // a.bs; total = steps_per_epoch * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)

    def pad(seqs, max_len):
        b = tok.pad({"input_ids": seqs}, padding="max_length", max_length=max_len, return_tensors="pt")
        return {k: v.to(device, non_blocking=True) for k, v in b.items()}

    lm_params = [p for nme, p in model.named_parameters() if p.requires_grad and not nme.startswith("branch.")]
    br_params = [p for nme, p in model.named_parameters() if p.requires_grad and nme.startswith("branch.")]
    lm_lr = a.adapter_lr if a.variant in ("hyplora", "lora") else a.lr
    groups = [{"params": lm_params, "lr": lm_lr}] + ([{"params": br_params, "lr": a.branch_lr}] if br_params else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.0, eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, (total - s) / total))
    log(f"{a.variant}: {n} pairs, {steps_per_epoch} steps/epoch, {total} steps; trainable "
        f"{sum(p.numel() for p in lm_params) / 1e6:.2f}M (lr {lm_lr}) + branch "
        f"{sum(p.numel() for p in br_params) / 1e6:.2f}M (lr {a.branch_lr if br_params else '-'})")

    step, best, history = 0, -1.0, []
    if os.path.exists(f"{a.out}/last.pt"):
        st = torch.load(f"{a.out}/last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=False); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); step, best, history = st["step"], st["best"], st["history"]
        torch.set_rng_state(st["rng"])
        log(f"resumed at step {step}, best dev {best:.4f}")

    def save_last():
        torch.save({"model": trainable_state(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "best": best, "history": history, "rng": torch.get_rng_state()},
                   f"{a.out}/last.pt.tmp")
        os.replace(f"{a.out}/last.pt.tmp", f"{a.out}/last.pt")

    def dev_eval(tag):
        nonlocal best
        res = evaluate(model, tok, "dev", device, a.ast_dir, limit=a.eval_limit, bf16=bool(a.bf16))
        res.update(step=step, tag=tag)
        if model.branch is not None:
            res["gate"] = float(model.branch.gate)
        if a.variant == "hyplora":
            ks = [F.softplus(m.k).item() for m in model.modules() if hasattr(m, "norm_scale")]
            res["hyplora_K_mean"], res["hyplora_K_min"], res["hyplora_K_max"] = sum(ks) / len(ks), min(ks), max(ks)
        history.append(res)
        improved = res["eval_mrr"] > best
        if improved:
            best = res["eval_mrr"]
            torch.save({"model": trainable_state(model), "step": step, "dev": res}, f"{a.out}/best.pt")
        log(f"DEV {tag} step {step}: MRR {res['eval_mrr']:.4f} (best {best:.4f}{' *' if improved else ''}) "
            + " ".join(f"{k} {v:.3f}" for k, v in res.items() if k.startswith(("gate", "hyplora"))))
        json.dump(history, open(f"{a.out}/dev_history.json", "w"), indent=2)

    if step == 0 and not history:
        dev_eval("init")
    model.train()
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=bool(a.bf16) and device.type == "cuda")
    t0, acc = time.time(), {"loss": 0.0, "acc": 0.0, "n": 0}
    while step < total:
        epoch, k = divmod(step, steps_per_epoch)
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(a.seed * 1000 + epoch)).tolist()
        for b in range(k, steps_per_epoch):
            if step >= total:
                break
            idx = perm[b * a.bs:(b + 1) * a.bs]
            qb, pb = pad([Q[i] for i in idx], a.q_max_len), pad([P[i] for i in idx], a.p_max_len)
            ast = store.batch(idx, device) if store is not None else None
            with torch.autocast(**amp):
                q, p = model.encode_q(qb), model.encode_p(pb, ast)
            s = poincare_scores(q.float(), p.float()) / a.temp
            target = torch.arange(len(idx), device=device)
            loss = F.cross_entropy(s, target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_ for g in groups for p_ in g["params"]], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            acc["loss"] += loss.item(); acc["acc"] += (s.argmax(1) == target).float().mean().item(); acc["n"] += 1
            if step % a.log_steps == 0:
                m = acc["n"]; dt = (time.time() - t0) / m
                extra = f" gate {float(model.branch.gate):.3f}" if model.branch is not None else ""
                log(f"step {step}/{total} ep {step / steps_per_epoch:.2f} loss {acc['loss'] / m:.4f} "
                    f"inbatch_acc {acc['acc'] / m:.3f}{extra} lr {sched.get_last_lr()[0]:.2e} {dt:.3f}s/step "
                    f"eta {dt * (total - step) / 3600:.1f}h")
                t0, acc = time.time(), {"loss": 0.0, "acc": 0.0, "n": 0}
            if step % steps_per_epoch == 0 or step == total:
                dev_eval(f"epoch{step / steps_per_epoch:.2f}"); save_last()
            elif step % a.save_steps == 0:
                save_last()
    json.dump({"best_dev_mrr": best, "steps": step}, open(f"{a.out}/done.json", "w"), indent=2)
    os.remove(f"{a.out}/last.pt")      # optimizer state is large; best.pt holds the selected weights
    log(f"done: best dev {best:.4f}")


if __name__ == "__main__":
    main()
