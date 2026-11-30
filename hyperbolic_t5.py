"""HyperbolicCodeT5 (exp 14): CodeT5 with its attention and residual connections computed in a Poincare ball.

Geometry: the kappa-stereographic model with kappa = -c <= 0 (c = 0: flat space, c > 0: Poincare ball of radius
1/sqrt(c)). Every operation below reduces *exactly* to the T5 operation at c = 0, so a model built from CodeT5 weights
with kappa = 0 is CodeT5 (checked by experiments/14_hyperbolic_codet5/test_hyperbolic_t5.py).

Hidden states stay in tangent coordinates at the origin (the "flat map" of the ball: log_0 of the point), so T5's
RMSNorm, linear layers, ReLU, relative position bias, masking, caching and gradient checkpointing are unchanged. Three
operations are replaced by their hyperbolic versions, each computed on the ball (exp_0 in, log_0 out):

  residual     h + f(h)          ->  log_0( exp_0(h) (+) exp_0(f(h)) )          Mobius addition
  attn score   q . k             ->  (|q|^2 + |k|^2 - delta(Q, K)^2) / 2        law of cosines with the ball's
                                                                                distance (delta = d / 2)
  attn output  sum_j a_j v_j     ->  (sum_j a_j) * gyromidpoint_a(V)            weighted Einstein/gyro midpoint

A plain projection (exp_0 -> Euclidean op -> log_0) would cancel out; these three do not, because they combine two or
more points and the result depends on where the points sit in the ball.

Curvature: one learnable dimensionless kappa~ <= 0 per sublayer (self-attention, cross-attention, feed-forward). Each
operation turns it into c = -kappa~ / s^2, where s is the median norm of that operation's inputs, measured once on the
first batch the model sees (buffers hyp_scale_*, saved with the checkpoint). So kappa~ = -1 puts a typical input at
tanh(1) = 76% of the way from the ball's centre to its edge, whatever the raw activation scale of that layer.
kappa~ is stored as hyp_kappa = kappa~ / lr_mult so Adam (step ~ lr) can move it at lr_mult x the model's rate.

All hyperbolic arithmetic runs in fp32 with autocast off (bf16 near the ball's edge is not stable).
"""
import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration
from transformers.models.t5.modeling_t5 import T5Attention, T5LayerCrossAttention, T5LayerFF, T5LayerSelfAttention

MIN_NORM = 1e-15
BALL_EPS = 1e-5     # keep sqrt(c) * |x| <= 1 - BALL_EPS inside artanh
TAYLOR_AT = 1e-6    # c * r^2 below this: use the series (exact at c = 0, smooth gradient in c)


# ------------------------------------------------------------------ kappa-stereographic math (kappa = -c, c >= 0)
def tan_ratio(r, c):
    """tan_kappa(r) / r = tanh(sqrt(c) r) / (sqrt(c) r); 1 at c = 0."""
    x = (c * r * r)
    sx = x.clamp_min(MIN_NORM).sqrt()
    return torch.where(x < TAYLOR_AT, 1 - x / 3, torch.tanh(sx) / sx)


def artan_ratio(r, c):
    """artan_kappa(r) / r = artanh(sqrt(c) r) / (sqrt(c) r); 1 at c = 0. Inputs past the edge are clamped."""
    x = (c * r * r)
    sx = x.clamp_min(MIN_NORM).sqrt().clamp_max(1 - BALL_EPS)
    return torch.where(x < TAYLOR_AT, 1 + x / 3, torch.atanh(sx) / sx)


def _norm(x):
    return x.norm(dim=-1, keepdim=True).clamp_min(MIN_NORM)


def expmap0(u, c):
    """Tangent vector at the origin -> point in the ball."""
    return tan_ratio(_norm(u), c) * u


def logmap0(x, c):
    """Point in the ball -> tangent vector at the origin (inverse of expmap0)."""
    return artan_ratio(_norm(x), c) * x


def mobius_add(x, y, c):
    """x (+) y in the ball of curvature -c; x + y at c = 0."""
    xy = (x * y).sum(-1, keepdim=True)
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    den = 1 + 2 * c * xy + c * c * x2 * y2
    return num / den.clamp_min(MIN_NORM)


def gyro_residual(h, f, c):
    """Residual connection on the ball, in tangent coordinates: log_0(exp_0(h) (+) exp_0(f)). h + f at c = 0."""
    return logmap0(mobius_add(expmap0(h, c), expmap0(f, c), c), c)


def hyp_scores(q, k, c):
    """Attention logits from the ball's distance (law of cosines), for tangent vectors q (..., Lq, d), k (..., Lk, d):
        score_ij = (|q_i|^2 + |k_j|^2 - delta_ij^2) / 2,   delta = d_ball(exp_0 q_i, exp_0 k_j) / 2,
    which is q_i . k_j at c = 0 (|q| = d_ball(0, exp_0 q) / 2). Written as Q.K plus correction terms that are exactly 0
    at c = 0, so the c = 0 case is T5's q @ k^T with no cancellation error."""
    tq, tk = tan_ratio(_norm(q), c), tan_ratio(_norm(k), c)
    Q, K = tq * q, tk * k
    q2, k2 = (q * q).sum(-1, keepdim=True), (k * k).sum(-1, keepdim=True)        # tangent |q|^2, |k|^2
    nq, nk = q2 * tq * tq, k2 * tk * tk                                             # ball |Q|^2, |K|^2
    G = Q @ K.transpose(-1, -2)                                                     # (..., Lq, Lk)
    nkT = nk.transpose(-1, -2)
    e2 = (nq + nkT - 2 * G).clamp_min(0)                                            # |Q - K|^2
    den = (1 - 2 * c * G + c * c * nq * nkT).clamp_min(MIN_NORM)                    # |(-Q)(+)K|^2 = e2 / den
    r2 = e2 / den
    rho = artan_ratio(r2.clamp_min(0).sqrt(), c)                                    # delta = rho * sqrt(r2)
    # delta^2 - e2 = e2 * (rho^2 / den - 1);  |q|^2 - |Q|^2 = q2 * (1 - tq^2)
    corr = 0.5 * (q2 * (1 - tq * tq) + (k2 * (1 - tk * tk)).transpose(-1, -2)) - 0.5 * e2 * (rho * rho / den - 1)
    return G + corr


def hyp_aggregate(attn, v, c):
    """Weighted gyromidpoint of the value points, scaled (Mobius scalar multiplication) by the total weight, returned
    in tangent coordinates: equals attn @ v at c = 0 (also under dropout, where the weights don't sum to 1).
        V_j = exp_0(v_j),  lambda_j = 2 / (1 - c |V_j|^2),
        m~  = sum_j a_j lambda_j V_j / sum_j a_j (lambda_j - 1),   midpoint = (1/2) (x) m~,
        out = (sum_j a_j) * log_0(midpoint) = (sum_j a_j) * log_0(m~) / 2."""
    V = expmap0(v, c)
    lam = 2 / (1 - c * (V * V).sum(-1, keepdim=True)).clamp_min(BALL_EPS)
    num = attn @ (lam * V)
    den = (attn @ (lam - 1)).clamp_min(MIN_NORM)
    total = attn.sum(-1, keepdim=True)
    return total * 0.5 * logmap0(num / den, c)


# ------------------------------------------------------------------ curvature + scale bookkeeping
def _fp32(*xs):
    return [x.float() for x in xs]


class _Curvature:
    """Mixin: one learnable dimensionless kappa~ <= 0 and lazily calibrated input scales."""

    def _init_hyp(self, config, scale_names):
        mult = float(config.hyp_kappa_lr_mult)
        self.hyp_mult = mult
        self.hyp_kappa = nn.Parameter(torch.tensor(float(config.hyp_kappa_init) / mult),
                                      requires_grad=bool(config.hyp_kappa_learn))
        for n in scale_names:
            self.register_buffer(f"hyp_scale_{n}", torch.zeros(()))
        self.hyp_stats = None   # set to a dict by diagnose.py to collect per-layer statistics

    def kappa_tilde(self):
        return (self.hyp_kappa * self.hyp_mult).clamp(max=0)

    @torch.no_grad()
    def _calibrate(self, name, *xs):
        """First call per scale: if the buffer is still 0 (fresh from CodeT5, not loaded from a HypT5 checkpoint), set it
        to the median input norm. The python-side flag avoids a GPU sync on every later forward."""
        done = self.__dict__.setdefault("_hyp_calibrated", set())
        if name in done:
            return
        buf = getattr(self, f"hyp_scale_{name}")
        if buf.item() == 0:
            norms = torch.cat([x.detach().float().reshape(-1, x.shape[-1]).norm(dim=-1) for x in xs])
            buf.fill_(max(norms.median().item(), 1e-6))
        done.add(name)

    def _c(self, name):
        """c = -kappa~ / s^2 for the operation whose inputs have median norm s."""
        s = getattr(self, f"hyp_scale_{name}")
        return -self.kappa_tilde().float() / (s.float() ** 2).clamp_min(1e-12)

    def _stat(self, key, value):
        if self.hyp_stats is not None:
            self.hyp_stats.setdefault(key, []).append(float(value))


def _rel_dev(a, b):
    return ((a - b).norm() / b.norm().clamp_min(MIN_NORM)).item()


class HypT5Attention(_Curvature, T5Attention):
    """T5Attention with hyperbolic scores (if config.hyp_attn_score == 'dist') and gyromidpoint aggregation."""

    def __init__(self, config, has_relative_attention_bias=False):
        super().__init__(config, has_relative_attention_bias=has_relative_attention_bias)
        self._init_hyp(config, ["qk", "v"])
        self.hyp_dist_scores = config.hyp_attn_score == "dist"

    def _scores(self, query_states, key_states):
        if not self.hyp_dist_scores:
            return torch.matmul(query_states, key_states.transpose(3, 2))
        self._calibrate("qk", query_states, key_states)
        with torch.autocast(device_type=query_states.device.type, enabled=False):
            q, k = _fp32(query_states, key_states)
            s = hyp_scores(q, k, self._c("qk"))
            if self.hyp_stats is not None:
                self._stat("dev_score", _rel_dev(s, q @ k.transpose(-1, -2)))
        return s.to(query_states.dtype)

    def _aggregate(self, attn_weights, value_states):
        self._calibrate("v", value_states)
        with torch.autocast(device_type=value_states.device.type, enabled=False):
            a, v = _fp32(attn_weights, value_states)
            c = self._c("v")
            out = hyp_aggregate(a, v, c)
            if self.hyp_stats is not None:
                self._stat("dev_attn", _rel_dev(out, a @ v))
                self._stat("edge_v", torch.tanh(c.sqrt() * v.norm(dim=-1)).median().item())
        return out.to(value_states.dtype)

    # Copy of transformers 4.35.2 T5Attention.forward; only the two lines marked HYP differ.
    def forward(self, hidden_states, mask=None, key_value_states=None, position_bias=None, past_key_value=None,
                layer_head_mask=None, query_length=None, use_cache=False, output_attentions=False):
        batch_size, seq_length = hidden_states.shape[:2]
        real_seq_length = seq_length
        if past_key_value is not None:
            if len(past_key_value) != 2:
                raise ValueError(f"past_key_value should have 2 past states: keys and values. Got {len(past_key_value)}")
            real_seq_length += past_key_value[0].shape[2] if query_length is None else query_length
        key_length = real_seq_length if key_value_states is None else key_value_states.shape[1]

        def shape(states):
            return states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)

        def unshape(states):
            return states.transpose(1, 2).contiguous().view(batch_size, -1, self.inner_dim)

        def project(hidden_states, proj_layer, key_value_states, past_key_value):
            if key_value_states is None:
                hidden_states = shape(proj_layer(hidden_states))
            elif past_key_value is None:
                hidden_states = shape(proj_layer(key_value_states))
            if past_key_value is not None:
                if key_value_states is None:
                    hidden_states = torch.cat([past_key_value, hidden_states], dim=2)
                elif past_key_value.shape[2] != key_value_states.shape[1]:
                    hidden_states = shape(proj_layer(key_value_states))
                else:
                    hidden_states = past_key_value
            return hidden_states

        query_states = shape(self.q(hidden_states))
        key_states = project(hidden_states, self.k, key_value_states,
                             past_key_value[0] if past_key_value is not None else None)
        value_states = project(hidden_states, self.v, key_value_states,
                               past_key_value[1] if past_key_value is not None else None)

        scores = self._scores(query_states, key_states)  # HYP (was: q @ k^T)

        if position_bias is None:
            if not self.has_relative_attention_bias:
                position_bias = torch.zeros((1, self.n_heads, real_seq_length, key_length), device=scores.device,
                                            dtype=scores.dtype)
                if self.gradient_checkpointing and self.training:
                    position_bias.requires_grad = True
            else:
                position_bias = self.compute_bias(real_seq_length, key_length, device=scores.device)
            if past_key_value is not None:
                position_bias = position_bias[:, :, -hidden_states.size(1):, :]
            if mask is not None:
                position_bias = position_bias + mask

        if self.pruned_heads:
            mask = torch.ones(position_bias.shape[1])
            mask[list(self.pruned_heads)] = 0
            position_bias_masked = position_bias[:, mask.bool()]
        else:
            position_bias_masked = position_bias

        scores += position_bias_masked
        attn_weights = nn.functional.softmax(scores.float(), dim=-1).type_as(scores)
        attn_weights = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)
        if layer_head_mask is not None:
            attn_weights = attn_weights * layer_head_mask

        attn_output = unshape(self._aggregate(attn_weights, value_states))  # HYP (was: attn @ v)
        attn_output = self.o(attn_output)

        present_key_value_state = (key_states, value_states) if (self.is_decoder and use_cache) else None
        outputs = (attn_output,) + (present_key_value_state,) + (position_bias,)
        if output_attentions:
            outputs = outputs + (attn_weights,)
        return outputs


def _residual(owner, hidden_states, update):
    """Mobius residual with owner's kappa~ (owner: the attention module or the FF layer)."""
    owner._calibrate("h", hidden_states)
    with torch.autocast(device_type=hidden_states.device.type, enabled=False):
        h, f = _fp32(hidden_states, update)
        c = owner._c("h")
        out = gyro_residual(h, f, c)
        if owner.hyp_stats is not None:
            owner._stat("dev_res", _rel_dev(out, h + f))
            owner._stat("edge_h", torch.tanh(c.sqrt() * h.norm(dim=-1)).median().item())
    return out.to(hidden_states.dtype)


class HypT5LayerSelfAttention(T5LayerSelfAttention):
    def __init__(self, config, has_relative_attention_bias=False):
        super().__init__(config, has_relative_attention_bias=has_relative_attention_bias)
        self.SelfAttention = HypT5Attention(config, has_relative_attention_bias=has_relative_attention_bias)
        self.SelfAttention.register_buffer("hyp_scale_h", torch.zeros(()))

    def forward(self, hidden_states, attention_mask=None, position_bias=None, layer_head_mask=None,
                past_key_value=None, use_cache=False, output_attentions=False):
        normed_hidden_states = self.layer_norm(hidden_states)
        attention_output = self.SelfAttention(normed_hidden_states, mask=attention_mask, position_bias=position_bias,
                                              layer_head_mask=layer_head_mask, past_key_value=past_key_value,
                                              use_cache=use_cache, output_attentions=output_attentions)
        hidden_states = _residual(self.SelfAttention, hidden_states, self.dropout(attention_output[0]))  # HYP
        return (hidden_states,) + attention_output[1:]


class HypT5LayerCrossAttention(T5LayerCrossAttention):
    def __init__(self, config):
        super().__init__(config)
        self.EncDecAttention = HypT5Attention(config, has_relative_attention_bias=False)
        self.EncDecAttention.register_buffer("hyp_scale_h", torch.zeros(()))

    def forward(self, hidden_states, key_value_states, attention_mask=None, position_bias=None, layer_head_mask=None,
                past_key_value=None, use_cache=False, query_length=None, output_attentions=False):
        normed_hidden_states = self.layer_norm(hidden_states)
        attention_output = self.EncDecAttention(normed_hidden_states, mask=attention_mask,
                                                key_value_states=key_value_states, position_bias=position_bias,
                                                layer_head_mask=layer_head_mask, past_key_value=past_key_value,
                                                use_cache=use_cache, query_length=query_length,
                                                output_attentions=output_attentions)
        layer_output = _residual(self.EncDecAttention, hidden_states, self.dropout(attention_output[0]))  # HYP
        return (layer_output,) + attention_output[1:]


class HypT5LayerFF(_Curvature, T5LayerFF):
    def __init__(self, config):
        super().__init__(config)
        self._init_hyp(config, ["h"])

    def forward(self, hidden_states):
        forwarded_states = self.DenseReluDense(self.layer_norm(hidden_states))
        return _residual(self, hidden_states, self.dropout(forwarded_states))  # HYP


# ------------------------------------------------------------------ model
HYP_DEFAULTS = dict(hyp_enabled=True, hyp_kappa_init=0.0, hyp_kappa_learn=True, hyp_kappa_lr_mult=10.0,
                    hyp_attn_score="dist", hyp_parts="both")


def apply_hyp_config(config, santa_args=None):
    """Write the hyperbolic settings into a T5Config. A config that is already hyperbolic (a saved HypT5 checkpoint)
    keeps its own settings: kappa~ is stored as hyp_kappa = kappa~ / lr_mult, so changing lr_mult would change it."""
    if getattr(config, "hyp_enabled", False):
        return config
    for key, default in HYP_DEFAULTS.items():
        setattr(config, key, getattr(santa_args, key, default) if santa_args is not None else default)
    config.hyp_enabled = True
    return config


class HypT5ForConditionalGeneration(T5ForConditionalGeneration):
    """CodeT5 / T5 with hyperbolic sublayers (see module docstring). Loads plain T5 checkpoints: parameter names and
    shapes are unchanged; only hyp_kappa / hyp_scale_* are new (initialised, not loaded)."""
    _keys_to_ignore_on_load_missing = [r"hyp_"]

    def __init__(self, config):
        apply_hyp_config(config)
        super().__init__(config)
        stacks = {"both": [self.encoder, self.decoder], "encoder": [self.encoder]}[config.hyp_parts]
        for stack in stacks:
            for i, block in enumerate(stack.block):
                old = block.layer
                new = nn.ModuleList()
                new.append(HypT5LayerSelfAttention(stack.config, has_relative_attention_bias=(i == 0)))
                if stack.is_decoder:
                    new.append(HypT5LayerCrossAttention(stack.config))
                new.append(HypT5LayerFF(stack.config))
                assert len(new) == len(old)
                block.layer = new
        self.post_init()


def hyp_modules(model):
    """(name, module) for every module that owns a kappa~ (attention modules and FF layers), in forward order."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, _Curvature)]
