"""Parse every AdvTest function with tree-sitter-python and store its syntax tree as node types + parent links.

Sources (raw code, with newlines): data/AdvTest/train.jsonl "code" (row i = row i of
data/processed/code/python/finetune/python.jsonl, checked below), valid.jsonl / test.jsonl "function" (row i = doc_i of
data/xml/retrieval_advtest/advtest/corpus.{dev,test}.jsonl, checked by url). Only node *types* are kept, never
identifier text, so AdvTest's renaming (Func, arg_0, ...) does not change anything the branch sees.

Kept nodes: every named node plus anonymous keywords/operators (return, +, ==, ...); brackets and separators are
dropped. Preorder, capped at --max_nodes (later nodes dropped; a parent always precedes its children).
Output runs/xml/ast/{train,dev,test}.pt: {"types": int16 [N], "parent": int32 [N] (index within its tree, -1 = root),
"depth": int16 [N], "offsets": int64 [n_trees + 1]}, plus vocab.json (type -> id, 0 = <unk>, built on train).
"""
import argparse
import json
import os

import torch
import tree_sitter_python as tsp
from tree_sitter import Language, Parser

SKIP = {"(", ")", "[", "]", "{", "}", ",", ":", ".", ";", "\"", "'", "`", "comment", "string_start", "string_end",
        "string_content", "escape_sequence", "line_continuation"}


def tree_arrays(parser, code, vocab, grow, max_nodes):
    root = parser.parse(code.encode("utf8", "replace")).root_node
    types, parent, depth = [], [], []
    stack = [(root, -1, 0)]
    while stack and len(types) < max_nodes:
        node, par, d = stack.pop()
        t = node.type
        keep = t not in SKIP and (node.is_named or not t.isspace())
        if keep:
            if grow and t not in vocab:
                vocab[t] = len(vocab)
            me = len(types)
            types.append(vocab.get(t, 0)); parent.append(par); depth.append(d)
        else:
            me, d = par, d - 1
        for ch in reversed(node.children):
            stack.append((ch, me, d + 1))
    return types, parent, depth


def build(parser, codes, vocab, grow, max_nodes):
    T, P, D, offs, n_err = [], [], [], [0], 0
    for code in codes:
        t, p, d = tree_arrays(parser, code, vocab, grow, max_nodes)
        if not t:   # empty source: a single <unk> root
            t, p, d = [0], [-1], [0]
        T += t; P += p; D += d; offs.append(len(T))
    return {"types": torch.tensor(T, dtype=torch.int16), "parent": torch.tensor(P, dtype=torch.int32),
            "depth": torch.tensor(D, dtype=torch.int16).clamp(max=63), "offsets": torch.tensor(offs, dtype=torch.int64)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/AdvTest")
    ap.add_argument("--retrieval", default="data/xml/retrieval_advtest/advtest")
    ap.add_argument("--finetune", default="data/processed/code/python/finetune/python.jsonl")
    ap.add_argument("--out", default="runs/xml/ast")
    ap.add_argument("--max_nodes", type=int, default=512)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    parser = Parser(Language(tsp.language()))

    # alignment checks
    from transformers import AutoTokenizer
    t5 = AutoTokenizer.from_pretrained("Salesforce/codet5-base")
    with open(f"{a.raw}/train.jsonl") as fr, open(a.finetune) as ff:
        n_bad = n = 0
        for i, (lr, lf) in enumerate(zip(fr, ff)):
            if i % 5000:
                continue
            r, f = json.loads(lr), json.loads(lf)
            q = t5.decode(f["query"], skip_special_tokens=True).replace(" ", "")
            n += 1; n_bad += q[:30] != "".join(r["docstring_tokens"]).replace(" ", "")[:30]
        print(f"train/finetune alignment: {n - n_bad}/{n} sampled rows match")
        assert n_bad <= n // 20, "train.jsonl and finetune python.jsonl rows do not line up"
    for split, raw in (("dev", "valid"), ("test", "test")):
        urls = [json.loads(l)["url"] for l in open(f"{a.retrieval}/corpus.{split}.jsonl")]
        raws = [json.loads(l)["url"] for l in open(f"{a.raw}/{raw}.jsonl")]
        assert urls == raws, f"corpus.{split} and {raw}.jsonl differ"
    print("dev/test corpus order matches valid/test.jsonl")

    vocab = {"<unk>": 0}
    for split, raw, field, grow in (("train", "train", "code", True), ("dev", "valid", "function", False),
                                    ("test", "test", "function", False)):
        codes = [json.loads(l)[field] for l in open(f"{a.raw}/{raw}.jsonl")]
        before = len(vocab)
        data = build(parser, codes, vocab, grow, a.max_nodes)
        n = len(data["offsets"]) - 1
        sizes = data["offsets"].diff().float()
        unk = (data["types"] == 0).float().mean()
        print(f"{split}: {n} trees, nodes mean {sizes.mean():.0f} median {sizes.median():.0f} "
              f"capped {(sizes >= a.max_nodes).float().mean():.1%}, max depth {int(data['depth'].max())}, "
              f"unk {unk:.2%}, vocab {before}->{len(vocab)}")
        torch.save(data, f"{a.out}/{split}.pt")
    json.dump(vocab, open(f"{a.out}/vocab.json", "w"), indent=0)


if __name__ == "__main__":
    main()
