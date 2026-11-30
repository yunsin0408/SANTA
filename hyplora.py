"""Exp 17: LoRA and HypLoRA adapters for CodeT5's linear layers (base weights frozen).

HypLoRA follows the HypLoRA paper's own layer (Yang et al., "Hyperbolic Fine-Tuning for LLMs", NeurIPS 2025;
third_party/hypllm/peft/tuners/lora/layer.py, lora_type "hyplora", commit c888e16): the input is lifted onto a
Lorentz hyperboloid of learnable curvature (exp map at the origin, after dividing by a learnable norm scale), the
low-rank A, B act on its space-like coordinates, and the result is mapped back with the log map:

    u = sqrt(K) sinh(|x| / (s sqrt(K))) x/|x|,   v = B A u,   out = sqrt(K) arccosh(x0 / sqrt(K)) v/|v|,
    x0 = sqrt(|v|^2 + 1/K),   K = softplus(k) + 1e-6

added to the frozen layer's output with LoRA's alpha/r scaling. B starts at 0, so both adapters start as the identity.
"Std" is plain LoRA (out = B A x), the Euclidean control with the same rank, placement and learning rate.
"""
import math

import torch
import torch.nn as nn

TARGETS = ("q", "k", "v", "o", "wi", "wo")    # T5Attention q/k/v/o and T5DenseActDense wi/wo, encoder + decoder


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=32, alpha=64, dropout=0.05, kind="hyp", k_init=1.0):
        super().__init__()
        self.base, self.kind, self.scaling = base, kind, alpha / r
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))     # peft's LoRA init
        nn.init.zeros_(self.B.weight)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        if kind == "hyp":
            self.k = nn.Parameter(torch.tensor(float(k_init)))
            self.k.register_hook(lambda g: g.clamp(-0.01, 0.01))     # as in the paper's code
            self.norm_scale = nn.Parameter(torch.tensor(math.sqrt(base.in_features)))

    @property
    def weight(self):          # T5DenseActDense reads self.wo.weight.dtype
        return self.base.weight

    def forward(self, x):
        out = self.base(x)
        x = self.drop(x)
        if self.kind == "std":
            return out + self.B(self.A(x.to(self.A.weight.dtype))) * self.scaling
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            xn = x.norm(dim=-1, keepdim=True).clamp_min(1e-7)
            K = nn.functional.softplus(self.k.float()) + 1e-6
            sK = K.sqrt()
            u = sK * torch.sinh((xn / self.norm_scale / sK).clamp(max=12.0)) * (x / xn)
            v = self.B(self.A(u))
            x0 = ((v * v).sum(-1, keepdim=True) + 1.0 / K.clamp_min(1e-6)).sqrt()
            vn = v.norm(dim=-1, keepdim=True).clamp_min(1e-7)
            theta = x0 / sK
            eps = (theta - 1.0).clamp_min(1e-6)
            dist = torch.where(theta < 1.01, (2.0 * eps).sqrt(), torch.acosh(theta.clamp_min(1.0 + 1e-7)))
            delta = sK * dist * v / vn
        return out + (delta * self.scaling).to(out.dtype)


def add_adapters(model: nn.Module, kind, r=32, alpha=64, dropout=0.05):
    """Freeze `model` and wrap every target nn.Linear with a LoRALinear; returns the number of wrapped layers."""
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in TARGETS and isinstance(child, nn.Linear):
                setattr(mod, child_name, LoRALinear(child, r, alpha, dropout, kind))
                n += 1
    return n
