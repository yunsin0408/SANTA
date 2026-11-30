"""Re-tokenize SANTA's python training data for HELM-D (Llama-3.1 tokenizer).

data/processed/code/python/{pretrain,finetune}/python.jsonl store CodeT5 token ids. Each text is decoded with the
CodeT5 tokenizer (clean_up_tokenization_spaces=False, which gives the same space-separated form as the AdvTest
corpus's "structured" field) and re-encoded as BOS + text + EOS, truncated to q/p max len (EOS kept).

Pretrain rows are SANTA's MEP examples: identifiers in the code are replaced by T5 sentinels and "labels" holds
<sentinel_k> identifier_k ... . HELM has no span-infilling objective, so the identifiers are put back (every
occurrence of sentinel k gets span k) and pretraining uses the (docstring, code) pair contrastively only.

Output: runs/xml/helm/data/{pretrain,finetune}.pt = {"q": [int32 tensor], "p": [...], "skipped": n}
"""
import argparse
import json
import os
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import helm_backbone as hb  # noqa: E402

SENT_LO, SENT_HI = 32000, 32099   # CodeT5 <extra_id_99> .. <extra_id_0>


def fill_sentinels(code_ids, label_ids):
    """Replace each sentinel in code_ids with its span from label_ids; None if a sentinel has no span."""
    spans, cur = {}, None
    for t in label_ids:
        if SENT_LO <= t <= SENT_HI:
            cur = t
            spans[cur] = []
        elif cur is not None:
            spans[cur].append(t)
    out = []
    for t in code_ids:
        if SENT_LO <= t <= SENT_HI:
            if not spans.get(t):
                return None
            out.extend(spans[t])
        else:
            out.append(t)
    return out


def encode(tok, texts, max_len):
    ids = tok(texts, add_special_tokens=False, truncation=True, max_length=max_len - 2)["input_ids"]
    return [torch.tensor([tok.bos_token_id] + x + [tok.eos_token_id], dtype=torch.int32) for x in ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/processed/code/python")
    ap.add_argument("--out", default="runs/xml/helm/data")
    ap.add_argument("--q_max_len", type=int, default=50)
    ap.add_argument("--p_max_len", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t5 = AutoTokenizer.from_pretrained("Salesforce/codet5-base")
    tok = hb.load_tokenizer()
    for split in ("pretrain", "finetune"):
        dst = os.path.join(a.out, f"{split}.pt")
        if os.path.exists(dst):
            print(f"{dst} exists, skipping"); continue
        qs, ps, skipped = [], [], 0
        with open(os.path.join(a.src, split, "python.jsonl")) as f:
            for i, line in enumerate(f):
                if a.limit and i >= a.limit:
                    break
                r = json.loads(line)
                code = r["positives"][0]
                if split == "pretrain":
                    code = fill_sentinels(code, r["labels"])
                    if code is None:
                        skipped += 1; continue
                qs.append(t5.decode(r["query"], skip_special_tokens=True, clean_up_tokenization_spaces=False))
                ps.append(t5.decode(code, skip_special_tokens=True, clean_up_tokenization_spaces=False))
        print(f"{split}: {len(qs)} pairs, {skipped} skipped (sentinel without span)")
        for k in range(3):
            print("  Q:", qs[k][:120]); print("  P:", ps[k][:200])
        data = {"q": encode(tok, qs, a.q_max_len), "p": encode(tok, ps, a.p_max_len), "skipped": skipped}
        lq = torch.tensor([len(x) for x in data["q"]]).float(); lp = torch.tensor([len(x) for x in data["p"]]).float()
        print(f"  llama lengths: q mean {lq.mean():.1f} (at max {(lq == a.q_max_len).float().mean():.1%}), "
              f"p mean {lp.mean():.1f} (at max {(lp == a.p_max_len).float().mean():.1%})")
        torch.save(data, dst)


if __name__ == "__main__":
    main()
