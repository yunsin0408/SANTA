"""CPU checks for HyperbolicCodeT5 (no training, no GPU):
  1. the ball math is right (identities, distance / midpoint against explicit formulas);
  2. at curvature 0 every hyperbolic op is the T5 op (bitwise where possible);
  3. HypT5 built from CodeT5 with kappa~ = 0 gives CodeT5's outputs (encoder states, first-token rep, MEP loss);
  4. with kappa~ < 0 the outputs change, stay finite, and gradients reach kappa~ (also from kappa~ = 0);
  5. SModel save -> build round trip keeps the class, kappa~ and the calibrated scales.
Usage: .venv/bin/python experiments/14_hyperbolic_codet5/test_hyperbolic_t5.py"""
import json
import sys
import tempfile
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from hyperbolic_t5 import (HypT5ForConditionalGeneration, apply_hyp_config, expmap0, gyro_residual,  # noqa: E402
                           hyp_aggregate, hyp_modules, hyp_scores, logmap0, mobius_add)

torch.manual_seed(0)
FAILS = []


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILS.append(name)


def dist(x, y, c):
    """Explicit Poincare distance in the ball of curvature -c."""
    r = mobius_add(-x, y, c).norm(dim=-1)
    return 2 * torch.atanh(c.sqrt() * r) / c.sqrt()


# ---------------------------------------------------------------- 1-2. math
def test_math():
    d = torch.float64
    c = torch.tensor(0.7, dtype=d)
    z = torch.tensor(0.0, dtype=d)
    u = torch.randn(64, 16, dtype=d) * 0.6
    w = torch.randn(64, 16, dtype=d) * 0.6
    check("log0(exp0(u)) = u", torch.allclose(logmap0(expmap0(u, c), c), u, atol=1e-10))
    X, Y = expmap0(u, c), expmap0(w, c)
    check("all points inside the ball", bool((X.norm(dim=-1) * c.sqrt() < 1).all()))
    check("left cancellation (-x)+(x+y) = y", torch.allclose(mobius_add(-X, mobius_add(X, Y, c), c), Y, atol=1e-10))
    check("d(0, exp0 u) = 2|u|", torch.allclose(dist(torch.zeros_like(X), X, c), 2 * u.norm(dim=-1), atol=1e-9))

    # attention scores = (|q|^2 + |k|^2 - (d/2)^2) / 2
    q, k = torch.randn(2, 3, 5, 16, dtype=d) * 0.5, torch.randn(2, 3, 7, 16, dtype=d) * 0.5
    s = hyp_scores(q, k, c)
    Q, K = expmap0(q, c), expmap0(k, c)
    delta = dist(Q.unsqueeze(-2), K.unsqueeze(-3), c) / 2
    ref = 0.5 * ((q * q).sum(-1).unsqueeze(-1) + (k * k).sum(-1).unsqueeze(-2) - delta ** 2)
    check("hyp_scores = law-of-cosines formula", torch.allclose(s, ref, atol=1e-9), f"max err {(s - ref).abs().max():.1e}")
    check("hyp_scores differ from q.k at c>0", not torch.allclose(s, q @ k.transpose(-1, -2), atol=1e-3))

    # midpoint: two points, equal weights -> point halfway along the geodesic
    a = torch.full((1, 2), 0.5, dtype=d)
    v2 = torch.randn(2, 16, dtype=d) * 0.8
    m = expmap0(hyp_aggregate(a, v2, c), c)[0]
    P = expmap0(v2, c)
    dxm, dmy, dxy = dist(P[0], m, c), dist(m, P[1], c), dist(P[0], P[1], c)
    check("gyromidpoint is halfway on the geodesic", torch.allclose(dxm, dmy, atol=1e-9) and
          torch.allclose(dxm + dmy, dxy, atol=1e-9), f"{dxm:.6f} {dmy:.6f} {dxy:.6f}")
    same = torch.randn(1, 16, dtype=d).expand(4, 16)
    att = torch.softmax(torch.randn(3, 4, dtype=d), -1)
    check("midpoint of identical points is that point", torch.allclose(hyp_aggregate(att, same, c), same[:3], atol=1e-10))

    # curvature 0: T5 ops, bitwise where the formulas allow
    f32 = torch.randn(8, 32), torch.randn(8, 32)
    z32 = torch.tensor(0.0)
    check("c=0: exp0 is identity (bitwise)", torch.equal(expmap0(f32[0], z32), f32[0]))
    check("c=0: Mobius add is + (bitwise)", torch.equal(mobius_add(*f32, z32), f32[0] + f32[1]))
    check("c=0: residual is h+f (bitwise)", torch.equal(gyro_residual(*f32, z32), f32[0] + f32[1]))
    q32, k32 = torch.randn(2, 4, 6, 8) * 5, torch.randn(2, 4, 9, 8) * 5
    check("c=0: scores are q@k^T (bitwise)", torch.equal(hyp_scores(q32, k32, z32), q32 @ k32.transpose(-1, -2)))
    a32 = torch.nn.functional.dropout(torch.softmax(torch.randn(2, 4, 6, 9), -1), 0.3)   # weights no longer sum to 1
    v32 = torch.randn(2, 4, 9, 8) * 5
    out = hyp_aggregate(a32, v32, z32)
    check("c=0: aggregation is attn@v (also under dropout)", torch.allclose(out, a32 @ v32, rtol=1e-5, atol=1e-5),
          f"max err {(out - a32 @ v32).abs().max():.1e}")

    # kappa can move away from 0: d(score)/dc at c = 0 is finite and non-zero
    cz = torch.tensor(0.0, dtype=d, requires_grad=True)
    (hyp_scores(q, k, cz).sum() + hyp_aggregate(att, torch.randn(4, 16, dtype=d), cz).sum()
     + gyro_residual(u, w, cz).sum()).backward()
    check("gradient wrt c at c=0 finite and non-zero", bool(torch.isfinite(cz.grad)) and cz.grad.abs() > 0,
          f"{cz.grad.item():.3e}")
    _ = z


# ---------------------------------------------------------------- 3-5. model
def batch(n=4):
    rows = [json.loads(l) for _, l in zip(range(n), open(REPO / "data/processed/code/python/pretrain/python.jsonl"))]

    def pad(seqs, L):
        seqs = [s[:L] for s in seqs]
        m = max(map(len, seqs))
        ids = torch.tensor([s + [0] * (m - len(s)) for s in seqs])
        return ids, (ids != 0).long()
    code, code_mask = pad([r["positives"][0] for r in rows], 256)
    labels, _ = pad([r["labels"] for r in rows], 35)
    labels[labels == 0] = -100
    return code, code_mask, labels


def first_token(model, ids, mask, labels=None):
    dec = torch.zeros((ids.shape[0], 1), dtype=torch.long)
    out = model(input_ids=ids, attention_mask=mask, decoder_input_ids=None if labels is not None else dec,
                labels=labels, output_hidden_states=True, return_dict=True)
    return out


def set_kappa(model, kt):
    with torch.no_grad():
        for _, m in hyp_modules(model):
            m.hyp_kappa.fill_(kt / m.hyp_mult)


def test_model():
    from transformers import AutoConfig, T5ForConditionalGeneration
    name = "Salesforce/codet5-base"
    ids, mask, labels = batch()
    t5 = T5ForConditionalGeneration.from_pretrained(name).eval()
    hyp = HypT5ForConditionalGeneration.from_pretrained(name, config=apply_hyp_config(AutoConfig.from_pretrained(name)))
    hyp.eval()
    n_k = len(hyp_modules(hyp))
    check("one kappa~ per sublayer (12 enc x 2 + 12 dec x 3 = 60)", n_k == 60, str(n_k))
    with torch.no_grad():
        a, b = first_token(t5, ids, mask), first_token(hyp, ids, mask)
        la, lb = first_token(t5, ids, mask, labels).loss, first_token(hyp, ids, mask, labels).loss
    enc = (a.encoder_last_hidden_state - b.encoder_last_hidden_state).abs().max().item()
    rep_a, rep_b = a.decoder_hidden_states[-1][:, 0], b.decoder_hidden_states[-1][:, 0]
    rep = ((rep_a - rep_b).norm(dim=-1) / rep_a.norm(dim=-1)).max().item()
    check("kappa~=0: encoder output = CodeT5", enc < 1e-3, f"max abs diff {enc:.1e}")
    check("kappa~=0: first-token rep = CodeT5", rep < 1e-5, f"max rel diff {rep:.1e}")
    check("kappa~=0: MEP loss = CodeT5", abs(la - lb) < 1e-4, f"{la:.6f} vs {lb:.6f}")
    scales = [m.hyp_scale_h.item() for _, m in hyp_modules(hyp)]
    check("scales calibrated on first batch", all(s > 0 for s in scales),
          f"residual norm s: layer0 {scales[0]:.1f} ... last {scales[-1]:.1f}")

    # learnable from kappa~ = 0
    hyp.train()
    first_token(hyp, ids, mask, labels).loss.backward()
    g0 = torch.stack([m.hyp_kappa.grad for _, m in hyp_modules(hyp)])
    check("kappa~=0: every kappa~ gets a finite, non-zero gradient", bool(torch.isfinite(g0).all()) and
          bool((g0 != 0).all()), f"|grad| median {g0.abs().median():.2e}")
    hyp.zero_grad()

    # curved
    set_kappa(hyp, -0.5)
    hyp.eval()
    with torch.no_grad():
        c = first_token(hyp, ids, mask)
        lc = first_token(hyp, ids, mask, labels).loss
    rep_c = c.decoder_hidden_states[-1][:, 0]
    rel = ((rep_c - rep_a).norm(dim=-1) / rep_a.norm(dim=-1)).mean().item()
    check("kappa~=-0.5: outputs finite", bool(torch.isfinite(rep_c).all()) and bool(torch.isfinite(lc)),
          f"MEP loss {lc:.3f} (CodeT5 {la:.3f})")
    check("kappa~=-0.5: rep differs from CodeT5", rel > 1e-3, f"mean rel diff {rel:.3f}")
    hyp.train()
    first_token(hyp, ids, mask, labels).loss.backward()
    g = torch.stack([m.hyp_kappa.grad for _, m in hyp_modules(hyp)])
    check("kappa~=-0.5: gradients finite", bool(torch.isfinite(g).all()))
    hyp.zero_grad()
    return t5, ids, mask


def test_roundtrip():
    from openmatch.arguments import ModelArguments
    from santa_arguments import SantaArguments
    from model import SModel
    margs = ModelArguments(model_name_or_path="Salesforce/codet5-base")
    sargs = SantaArguments(hyperbolic=True, hyp_kappa_init=-0.3, similarity="poincare", poincare_scale=0.006)
    m = SModel.build(model_args=margs, santa_args=sargs).eval()
    check("SModel.build(--hyperbolic) gives HypT5", type(m.lm_q).__name__ == "HypT5ForConditionalGeneration")
    ids, mask, _ = batch(2)
    q = {"input_ids": ids, "attention_mask": mask}
    with torch.no_grad():
        _, r1 = m.encode_query(q)
    with tempfile.TemporaryDirectory() as tmp:
        m.save(tmp)
        m2 = SModel.build(model_args=ModelArguments(model_name_or_path=tmp), santa_args=SantaArguments()).eval()
        with torch.no_grad():
            _, r2 = m2.encode_query(q)
    kts = {round(mm.kappa_tilde().item(), 6) for _, mm in hyp_modules(m2.lm_q)}
    check("reload: class, kappa~ and scales kept", type(m2.lm_q).__name__ == "HypT5ForConditionalGeneration" and
          kts == {-0.3} and torch.allclose(r1, r2, atol=1e-5), f"kappa~ {kts}, max diff {(r1 - r2).abs().max():.1e}")
    check("reload: similarity kept", m2.similarity == "poincare" and m2.poincare_scale == 0.006)


if __name__ == "__main__":
    torch.set_num_threads(16)
    test_math()
    test_model()
    test_roundtrip()
    print("\nALL PASSED" if not FAILS else f"\nFAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)
