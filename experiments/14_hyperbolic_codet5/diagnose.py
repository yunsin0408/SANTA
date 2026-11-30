"""How curved is a trained HyperbolicCodeT5, layer by layer?

For a checkpoint, encodes a sample of AdvTest dev queries and code and reports, per sublayer:
  kappa~      the learned dimensionless curvature (0 = flat = CodeT5; -1 = strongly curved)
  edge_h      median position of the hidden states between the ball's centre (0) and edge (1)
  edge_v      same for the attention values
  dev_res %   how different the hyperbolic residual is from plain h + f
  dev_attn %  how different the gyromidpoint is from the plain weighted average
  dev_score % how different the distance-based attention logits are from q . k
If every dev_* is ~0, the model has quietly become Euclidean (curvature unused), whatever kappa~ says.
Usage: .venv/bin/python experiments/14_hyperbolic_codet5/diagnose.py --model_path <ckpt> --out <json> [--n 256]"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "evaluate_xml"))
from hyperbolic_t5 import hyp_modules  # noqa: E402
from index_xml import encode_all, load_jsonl  # noqa: E402
from model import SModel  # noqa: E402
from openmatch.arguments import ModelArguments  # noqa: E402
from santa_arguments import SantaArguments  # noqa: E402

ADV = REPO / "data/xml/retrieval_advtest/advtest"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=256)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model_path, use_fast=False)
    model = SModel.build(model_args=ModelArguments(model_name_or_path=args.model_path),
                         santa_args=SantaArguments(use_generate=False)).to(device).eval()
    mods = hyp_modules(model.lm_q)
    if not mods:
        sys.exit(f"{args.model_path} is not a HypT5 checkpoint")
    random.seed(0)
    _, q = load_jsonl(ADV / "queries.dev.jsonl", "qid", "text")
    _, p = load_jsonl(ADV / "corpus.dev.jsonl", "docid", "structured")
    q, p = random.sample(q, min(args.n, len(q))), random.sample(p, min(args.n, len(p)))

    report = {"model_path": args.model_path, "n": args.n, "layers": []}
    stats = {side: {name: {} for name, _ in mods} for side in ("query", "code")}
    for side, texts, L in (("query", q, 50), ("code", p, 256)):
        for name, m in mods:
            m.hyp_stats = stats[side][name]   # the modules append their statistics here
        encode_all(model, tok, texts, L, 32, device, is_query=(side == "query"))
    for name, m in mods:
        m.hyp_stats = None
        row = {"layer": name.replace("lm_q.", ""), "kappa_tilde": m.kappa_tilde().item()}
        for side in ("query", "code"):
            for k, v in stats[side][name].items():
                row[f"{side}_{k}"] = float(np.mean(v))
        report["layers"].append(row)

    kts = [r["kappa_tilde"] for r in report["layers"]]
    report["summary"] = {"kappa_tilde_mean": float(np.mean(kts)), "kappa_tilde_min": float(np.min(kts)),
                         **{k: float(np.mean([r[k] for r in report["layers"] if k in r]))
                            for k in ("code_dev_res", "code_dev_attn", "code_dev_score", "code_edge_h")}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=1)

    print(f"{'sublayer':48s} {'kappa~':>7s} {'edge_h':>6s} {'edge_v':>6s} {'res%':>6s} {'attn%':>6s} {'score%':>6s}"
          "   (code side)")
    for r in report["layers"]:
        g = lambda k, pct=False: (f"{100 * r[k]:6.1f}" if pct else f"{r[k]:6.2f}") if k in r else f"{'-':>6s}"
        print(f"{r['layer']:48s} {r['kappa_tilde']:7.3f} {g('code_edge_h')} {g('code_edge_v')} "
              f"{g('code_dev_res', 1)} {g('code_dev_attn', 1)} {g('code_dev_score', 1)}")
    print("summary:", json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
