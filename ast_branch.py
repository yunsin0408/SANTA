"""Exp 16: a syntax-tree branch for SANTA's code encoder, in a Poincare ball (c > 0) or flat space (c = 0).

The branch sees only the *types* of a function's tree-sitter syntax tree (experiments/16_ast_branch/prepare_ast.py), so
AdvTest's identifier renaming is invisible to it. Each node starts as type embedding + depth embedding (a tangent vector
at the ball's origin); `layers` rounds of tree message passing follow, each one

    m_v = gyromidpoint of {v, parent(v), children(v)}       (uniform weights; the plain mean at c = 0)
    h_v = h_v (+) MLP(norm(m_v))                             (Mobius residual; h + f at c = 0)

and the tree's point is the gyromidpoint of all its nodes, projected to CodeT5's width. All ops come from
hyperbolic_t5.py (kappa-stereographic, exact at c = 0), so `c` is the only difference between the hyperbolic branch and
its flat control.

Fusion (fuse()): code point = x (+) exp_0(g * s) on SANTA's scoring ball (curvature -1), where x is CodeT5's code point
(SModel.to_ball) and s the branch output; g is a learned scalar starting at 0.1, so training starts near the plain
CodeT5 model. Queries have no syntax tree and stay as CodeT5 points.
"""
import torch
import torch.nn as nn

from hyperbolic_t5 import BALL_EPS, MIN_NORM, expmap0, gyro_residual, logmap0, mobius_add


def scatter_midpoint(h, src, dst, n_out, c, weight=None):
    """Tangent coordinates of the gyromidpoint, for every output i, of the points exp_0(h[src[e]]) over edges e with
    dst[e] = i (weights `weight`, default uniform). Equals the weighted mean of h at c = 0."""
    V = expmap0(h, c)
    lam = 2 / (1 - c * (V * V).sum(-1, keepdim=True)).clamp_min(BALL_EPS)
    w = torch.ones(src.shape[0], 1, device=h.device, dtype=h.dtype) if weight is None else weight.unsqueeze(-1)
    deg = torch.zeros(n_out, 1, device=h.device, dtype=h.dtype).index_add_(0, dst, w)
    w = w / deg[dst].clamp_min(MIN_NORM)
    num = torch.zeros(n_out, h.shape[-1], device=h.device, dtype=h.dtype).index_add_(0, dst, w * lam[src] * V[src])
    den = torch.zeros(n_out, 1, device=h.device, dtype=h.dtype).index_add_(0, dst, w * (lam[src] - 1))
    return 0.5 * logmap0(num / den.clamp_min(MIN_NORM), c)


class ASTBranch(nn.Module):
    def __init__(self, n_types, dim=256, layers=3, c=1.0, out_dim=768, max_depth=64, gate_init=0.1):
        super().__init__()
        self.c = float(c)
        self.type_emb = nn.Embedding(n_types, dim)
        self.depth_emb = nn.Embedding(max_depth, dim)
        nn.init.normal_(self.type_emb.weight, std=dim ** -0.5)      # tangent norm ~1: inside the ball, not at its edge
        nn.init.normal_(self.depth_emb.weight, std=dim ** -0.5)
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(layers))
        self.mlps = nn.ModuleList(nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
                                  for _ in range(layers))
        for m in self.mlps:                                          # residual updates start small
            nn.init.normal_(m[-1].weight, std=0.02 / layers ** 0.5); nn.init.zeros_(m[-1].bias)
        self.out = nn.Linear(dim, out_dim)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, types, parent, depth, tree_of):
        """Flat batch of nodes: types/depth (N,), parent (N,) = global index of the parent or -1, tree_of (N,) = index of
        the node's tree in the batch. Returns (n_trees, out_dim) tangent vectors."""
        with torch.autocast(device_type=types.device.type, enabled=False):
            h = (self.type_emb(types.long()) + self.depth_emb(depth.long())).float()
            n = h.shape[0]
            idx = torch.arange(n, device=h.device)
            has_p = parent >= 0
            child, par = idx[has_p], parent[has_p].long()
            src = torch.cat([idx, child, par])        # self loop, child -> parent, parent -> child
            dst = torch.cat([idx, par, child])
            for norm, mlp in zip(self.norms, self.mlps):
                m = scatter_midpoint(h, src, dst, n, self.c)
                h = gyro_residual(h, mlp(norm(m)), self.c)
            n_trees = int(tree_of.max()) + 1
            s = scatter_midpoint(h, idx, tree_of.long(), n_trees, self.c)
            return self.out(s)

    def fuse(self, x_ball, s):
        """Code point on the scoring ball (curvature -1): x (+) exp_0(gate * s)."""
        with torch.autocast(device_type=x_ball.device.type, enabled=False):
            return mobius_add(x_ball.float(), expmap0(self.gate * s.float(), 1.0), 1.0)


class ASTStore:
    """Holds one split's trees (prepare_ast.py output) and builds flat batches for ASTBranch.forward."""

    def __init__(self, path):
        d = torch.load(path, weights_only=True)
        self.types, self.parent, self.depth, self.offsets = d["types"], d["parent"], d["depth"], d["offsets"]

    def __len__(self):
        return len(self.offsets) - 1

    def batch(self, ids, device):
        T, P, D, B, base = [], [], [], [], 0
        for b, i in enumerate(ids):
            lo, hi = int(self.offsets[i]), int(self.offsets[i + 1])
            par = self.parent[lo:hi].long()
            T.append(self.types[lo:hi]); D.append(self.depth[lo:hi])
            P.append(torch.where(par >= 0, par + base, par)); B.append(torch.full((hi - lo,), b))
            base += hi - lo
        cat = lambda xs: torch.cat(xs).to(device, non_blocking=True)
        return cat(T), cat(P), cat(D), cat(B)
