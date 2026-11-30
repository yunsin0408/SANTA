"""Exp 15: HELM-D (fully hyperbolic Lorentz decoder LM, He et al. NeurIPS 2025) as a SANTA retrieval encoder.

Code: third_party/helm (github Graph-and-Geometric-Learning/helm @ 7501dec). Weights: Zenodo record 18729608
(HELM_D_120M, CC-BY-4.0) in third_party/helm_ckpt. Tokenizer: Llama-3.1 (128,256 tokens).

HelmEncoder maps token ids to one point on the Lorentz hyperboloid per text: the HELM-D decoder runs up to (not
including) its vocabulary projection, and the point is the hidden state of the last real token (an EOS appended to
every text; causal attention means only the last token has seen the whole text). Texts are right-padded, so real
tokens never attend to padding. Similarity = negative Lorentz geodesic distance.
"""
import importlib.abc
import importlib.machinery
import os
import sys
import types

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
HELM_DIR = os.path.join(HERE, "third_party", "helm")
HELM_D_CKPT = os.path.join(HERE, "third_party", "helm_ckpt", "HELM_D_120M")
HELM_D_ARCH = "L6_W390_A6"          # lm-evaluation-harness/lm_eval/models/helm.py, helm_d_115M
HELM_D_CONTEXT = 2048
HELM_VOCAB = 128256
# unsloth/Meta-Llama-3.1-8B (same files as the gated meta-llama/Llama-3.1-8B), merges rewritten to the "a b" form that
# the tokenizers version pinned by transformers 4.35 reads
TOKENIZER = os.environ.get("HELM_TOKENIZER", os.path.join(HERE, "third_party", "llama31_tokenizer"))


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """hypercore's package __init__ imports graph/vision modules (torch_geometric, torch_scatter, torchvision) that
    HELM-D never calls. Serve empty stand-ins for them so the import succeeds; any real use raises."""
    PREFIXES = ("torch_geometric", "torch_scatter", "torchvision", "torch_sparse", "ftfy")

    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in self.PREFIXES:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        mod = types.ModuleType(spec.name)
        mod.__path__ = []

        def _getattr(attr, _n=spec.name):
            if attr.startswith("__"):
                raise AttributeError(attr)
            return type(attr, (), {"__init__": lambda self, *a, **k: (_ for _ in ()).throw(
                RuntimeError(f"stub {_n}.{attr} used (not installed)"))})
        mod.__getattr__ = _getattr
        return mod

    def exec_module(self, module):
        pass


def _import_helm():
    if "helm.modules.helm_d" in sys.modules:
        return sys.modules["helm.modules.helm_d"]
    # geoopt 0.5.0 imports scipy.optimize.linesearch names that newer scipy moved to a private module
    import scipy.optimize._linesearch as _priv
    import scipy.optimize.linesearch as _pub
    for n in ("scalar_search_wolfe2", "scalar_search_armijo"):
        if not hasattr(_pub, n):
            setattr(_pub, n, getattr(_priv, n))
    if not any(isinstance(f, _StubFinder) for f in sys.meta_path):
        sys.meta_path.append(_StubFinder())   # appended: only used when the real package is missing
    if HELM_DIR not in sys.path:
        sys.path.insert(0, HELM_DIR)
    return importlib.import_module("helm.modules.helm_d")


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    assert len(tok) == HELM_VOCAB, f"{TOKENIZER} has {len(tok)} tokens, HELM-D expects {HELM_VOCAB}"
    return tok


def lorentz_scores(q: torch.Tensor, p: torch.Tensor, k: float) -> torch.Tensor:
    """Negative geodesic distance on the hyperboloid <x,x>_L = -k (curvature -1/k): q (nq, d+1), p (np, d+1)."""
    q, p = q.float(), p.float()
    inner = q[:, 1:] @ p[:, 1:].T - q[:, :1] @ p[:, :1].T          # Lorentz inner product, <= -k
    return -(k ** 0.5) * torch.acosh((-inner / k).clamp(min=1 + 1e-6))


class HelmEncoder(nn.Module):
    def __init__(self, ckpt=HELM_D_CKPT, load_weights=True, grad_checkpointing=False):
        super().__init__()
        helm_d = _import_helm()
        Lorentz = sys.modules["helm.hypercore.manifolds"].Lorentz
        self.decoder = helm_d.LTransformerDecoder(Lorentz(1.0), Lorentz(1.0), Lorentz(1.0), arch=HELM_D_ARCH,
                                                  vocab_size=HELM_VOCAB, context_length=HELM_D_CONTEXT)
        self.decoder.mapping = None          # vocabulary projection: not needed for retrieval (~50M params)
        self.grad_checkpointing = grad_checkpointing
        self.load_report = None
        if load_weights:
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
            sd = sd.get("model_state_dict", sd)
            sd = {k.removeprefix("module."): v for k, v in sd.items() if not k.removeprefix("module.").startswith("mapping.")}
            missing, unexpected = self.decoder.load_state_dict(sd, strict=False)
            missing = [m for m in missing if not m.endswith(("attn_mask", "freqs_complex"))]
            self.load_report = {"missing": missing, "unexpected": unexpected}
            if missing or unexpected:
                raise RuntimeError(f"HELM-D checkpoint mismatch: {self.load_report}")

    @property
    def k(self) -> float:
        return float(self.decoder.manifold_hidden.k)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """(B, L) right-padded ids -> (B, width) Lorentz points (hidden state of the last real token)."""
        d = self.decoder
        n = input_ids.shape[-1]
        x = d.token_embed(input_ids)
        rope = d.freqs_complex[:n]
        mask = d.attn_mask[:n, :n]
        for block in d.resblocks:
            if self.grad_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, mask, rope, use_reentrant=False)
            else:
                x = block(x, mask, rope)
        x = d.ln_final(d.final_proj(x))
        last = attention_mask.sum(1).long() - 1
        return x[torch.arange(x.shape[0], device=x.device), last]
