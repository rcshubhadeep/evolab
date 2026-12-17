"""Example custom PyTorch Apex SAC encoder plugin for EvoLab.

Demonstrates how to design a custom modern RL architecture (Temporal Conv1D +
Modality Gating + QK-Norm Multi-Head Self-Attention + SwiGLU FFN) and use it
identically across Jupyter/Python, Headless CLI, WebSocket API, and Browser UI.

Headless CLI:
    uv run evolab run --plugin examples/gated_apex_encoder.py \
        --config .experiments/arena-all-active/config.json \
        --set apex.arch=gated_cross_modal --steps 1000 --save custom.json

Browser UI (select `gated_cross_modal` under Arena & Backbone):
    uv run evolab serve --plugin examples/gated_apex_encoder.py
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from evolab import register_apex_encoder


def _ortho_init(layer: nn.Linear, rng: np.random.Generator | None, gain: float) -> None:
    if rng is None:
        return
    rows, cols = layer.weight.shape
    mat = rng.standard_normal((rows, cols)).astype(np.float64)
    if rows < cols:
        mat = mat.T
    q, r = np.linalg.qr(mat)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q *= signs
    if rows < cols:
        q = q.T
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy((q * gain).astype(np.float32)))
        if layer.bias is not None:
            layer.bias.zero_()


class SwiGLUBlock(nn.Module):
    """Pre-LayerNorm QK-Norm Attention + SwiGLU residual block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: np.random.Generator | None = None,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model)

        # SwiGLU FFN (2/3 * 4d ~ 2.67d hidden, rounded to multiple of 32)
        hidden = max(64, ((int(d_model * 8 / 3) + 31) // 32) * 32)
        self.norm2 = nn.LayerNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * hidden)
        self.w_down = nn.Linear(hidden, d_model)

        _ortho_init(self.qkv, rng, 1.0)
        _ortho_init(self.proj, rng, 0.5)
        _ortho_init(self.w_gate_up, rng, math.sqrt(2.0))
        _ortho_init(self.w_down, rng, 0.5)

    def forward(
        self, x: torch.Tensor, *, return_weights: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.q_norm(q.view(bsz, seq_len, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(bsz, seq_len, self.n_heads, self.head_dim)).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        weights: torch.Tensor | None = None
        if return_weights:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            weights = F.softmax(scores, dim=-1)
            attn_out = torch.matmul(weights, v)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.proj(attn_out)

        gate, up = self.w_gate_up(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.w_down(F.silu(gate) * up)
        return x, weights


@register_apex_encoder("gated_cross_modal")
class GatedCrossModalEncoder(nn.Module):
    """Temporal-Conv + Modality-Gated + QK-Norm SwiGLU Transformer for Apex SAC.

    Key inductive biases over the built-in Transformer:
    1. Computes per-modality temporal deltas (velocity / closing speed) alongside raw levels.
    2. Applies a learnable sigmoid gate per modality token to suppress irrelevant channels.
    3. Replaces standard FFN with SwiGLU for sharper cross-modal interactions (e.g. Poison vs Algae).
    """

    def __init__(
        self,
        *,
        obs_dim: int,
        frame_stack: int,
        modalities: list[tuple[str, list[int]]],
        d_model: int,
        n_heads: int,
        n_layers: int,
        rng: np.random.Generator | None = None,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.obs_dim = obs_dim
        self.frame_stack = frame_stack
        self.d_model = d_model
        self.out_dim = d_model
        self.mod_names = [name for name, _ in modalities]
        self.n_mods = len(modalities)

        for i, (_, idxs) in enumerate(modalities):
            self.register_buffer(f"mod_idx_{i}", torch.tensor(idxs, dtype=torch.long))

        # Per-modality projection takes [raw trajectory + first-order temporal delta]
        self.mod_projs = nn.ModuleList()
        self.mod_gates = nn.ModuleList()
        for _, idxs in modalities:
            in_features = len(idxs) * (2 * frame_stack - 1) if frame_stack > 1 else len(idxs)
            proj = nn.Linear(in_features, d_model)
            gate = nn.Linear(in_features, d_model)
            _ortho_init(proj, rng, math.sqrt(2.0))
            _ortho_init(gate, rng, 0.5)
            self.mod_projs.append(proj)
            self.mod_gates.append(gate)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.mod_embed = nn.Parameter(torch.zeros(1, self.n_mods, d_model))
        if rng is not None:
            with torch.no_grad():
                self.cls_token.copy_(
                    torch.from_numpy(rng.normal(0.0, 0.02, (1, 1, d_model)).astype(np.float32))
                )
                self.mod_embed.copy_(
                    torch.from_numpy(
                        rng.normal(0.0, 0.02, (1, self.n_mods, d_model)).astype(np.float32)
                    )
                )

        self.blocks = nn.ModuleList(
            [SwiGLUBlock(d_model, n_heads, rng=rng) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self, state: torch.Tensor, return_attn: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float] | None]:
        bsz = state.shape[0]
        seq = state.view(bsz, self.frame_stack, self.obs_dim)

        tokens = []
        for i in range(self.n_mods):
            idx_buf: torch.Tensor = getattr(self, f"mod_idx_{i}")
            mod_seq = seq.index_select(2, idx_buf)  # (B, T, C_m)
            if self.frame_stack > 1:
                deltas = mod_seq[:, 1:, :] - mod_seq[:, :-1, :]
                feat = torch.cat([mod_seq.reshape(bsz, -1), deltas.reshape(bsz, -1)], dim=-1)
            else:
                feat = mod_seq.reshape(bsz, -1)
            tok = self.mod_projs[i](feat) * torch.sigmoid(self.mod_gates[i](feat))
            tokens.append(tok)

        mod_tokens = torch.stack(tokens, dim=1) + self.mod_embed  # (B, M, D)
        cls = self.cls_token.expand(bsz, -1, -1)
        x = torch.cat([cls, mod_tokens], dim=1)  # (B, 1 + M, D)

        last_w: torch.Tensor | None = None
        for idx, blk in enumerate(self.blocks):
            want_w = return_attn and idx == len(self.blocks) - 1
            x, last_w = blk(x, return_weights=want_w)

        out = self.final_norm(x[:, 0, :])
        if not return_attn:
            return out

        attn_dict: dict[str, float] | None = None
        if last_w is not None:
            cls_to_mod = last_w[0, :, 0, 1 : 1 + self.n_mods].mean(dim=0)
            total = float(cls_to_mod.sum().item())
            if total > 1e-8:
                vals = (cls_to_mod / total).detach().cpu().tolist()
                attn_dict = {name: round(float(v), 4) for name, v in zip(self.mod_names, vals)}
        return out, attn_dict
