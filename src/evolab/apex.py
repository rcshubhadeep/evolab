"""Solo Deep-RL brain (Soft Actor-Critic + Component Replay Buffer + Live Zero-Gated Rewards)."""

from __future__ import annotations

import base64
import inspect
import math
import zlib
from collections import deque
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from torch import nn

from .brains import OUTPUTS

BUILTIN_APEX_ARCHS = ("mlp", "resnet", "transformer")
ApexArch = str

APEX_ENCODER_REGISTRY: dict[str, type[nn.Module]] = {}


def register_apex_encoder(name: str, cls: type[nn.Module] | None = None):
    """Register a custom PyTorch nn.Module encoder for Apex SAC under a short name.

    The class constructor receives keyword arguments:
        obs_dim, frame_stack, modalities, d_model, n_heads, n_layers, rng
    and `forward(state)` (or `forward(state, return_attn=False)`) maps normalized
    stacked states `(B, frame_stack * obs_dim)` to `(B, d_model)` (or `(feat, attn_dict)`).
    """
    if not name or not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Apex encoder name must be non-empty alphanumeric (plus _ or -)")
    if name in BUILTIN_APEX_ARCHS:
        raise ValueError(f"{name!r} is reserved for a built-in Apex backbone")

    def _register(enc_cls: type[nn.Module]) -> type[nn.Module]:
        if not isinstance(enc_cls, type) or not issubclass(enc_cls, nn.Module):
            raise TypeError("Custom Apex encoder must subclass torch.nn.Module")
        APEX_ENCODER_REGISTRY[name] = enc_cls
        return enc_cls

    return _register if cls is None else _register(cls)


def unregister_apex_encoder(name: str) -> None:
    APEX_ENCODER_REGISTRY.pop(name, None)


def registered_apex_encoders() -> list[str]:
    return sorted(APEX_ENCODER_REGISTRY)

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0
GRAD_CLIP_NORM = 10.0
ENERGY_REWARD_SCALE = 10.0
MAX_SERIALIZED_TRANSITIONS = 8192
MAX_EPISODE_LOG = 200

COMPONENT_NAMES = (
    "energy_delta",
    "died",
    "alive",
    "phi_s",
    "phi_next",
    "rock_hit",
    "effort",
)
NUM_COMPONENTS = len(COMPONENT_NAMES)

APEX_LIVE_KEYS = {
    "lr",
    "gamma",
    "tau",
    "alpha",
    "auto_alpha",
    "batch_size",
    "train_every",
    "updates_per_step",
    "learning_starts",
    "respawn_mutation",
    "rewards",
}


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto' to 'cuda' when a CUDA GPU is available, otherwise 'cpu'."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device

APEX_GUIDES: dict[str, dict[str, str]] = {
    "count": {
        "label": "Solo Apex count",
        "effect": "0 disables the solo Deep-RL creature; 1 spawns a single persistent SAC mind that respawns across episodes keeping its weights and replay buffer.",
        "selection": "Runs continuous single-agent RL across episodes rather than population evolution.",
    },
    "arch": {
        "label": "Network backbone",
        "effect": "Backbone architecture for the solo SAC brain: mlp (LayerNorm MLP), resnet (SimBa/BroNet Pre-Norm residual blocks), or transformer (Modality + Temporal QK-Norm attention + residual FFN).",
        "selection": "ResNet and Transformer backbones scale cleanly to ~1M+ parameters without plasticity collapse and expose live modality attention focus.",
    },
    "d_model": {
        "label": "Model width (d_model)",
        "effect": "Latent embedding width (64 to 512) for ResNet and Transformer backbones. Must be divisible by n_heads for Transformer.",
        "selection": "Higher width increases representational capacity for multi-modality tactics (predators, rocks, pouch, seasons).",
    },
    "n_heads": {
        "label": "Attention heads",
        "effect": "Number of parallel multi-head QK-Norm self-attention heads (2 to 8) in each Transformer block.",
        "selection": "Multiple heads let the brain simultaneously track threats, cover, food motion and storage state.",
    },
    "n_layers": {
        "label": "Backbone depth",
        "effect": "Number of Pre-Norm residual blocks (ResNet) or attention+FFN blocks (Transformer), from 1 to 6.",
        "selection": "Deeper stacks support multi-step cross-modal reasoning without gradient degradation thanks to Pre-LayerNorm skip connections.",
    },
    "hidden": {
        "label": "MLP hidden layers",
        "effect": "1 to 4 LayerNorm + SiLU hidden layers (16 to 512 units each) used when arch is mlp.",
        "selection": "Lightweight CPU-friendly baseline when arch is mlp.",
    },
    "frame_stack": {
        "label": "Frame stack",
        "effect": "Number of consecutive sensor frames (1 to 16) fed into the network (and tokenized over time by the Transformer).",
        "selection": "Stacking 4 to 8 frames lets the brain perceive moving prey velocity, predator closing speed and day/night transitions.",
    },
    "buffer_size": {
        "label": "Replay capacity",
        "effect": "Maximum number of past experience transitions stored in the component replay buffer (1,000 to 200,000).",
        "selection": "Larger buffers stabilize off-policy SAC updates and allow instant re-scoring when reward knobs change mid-run.",
    },
    "lr": {
        "label": "Learning rate",
        "effect": "Live Adam step size for actor, twin critics, auto-entropy and RND curiosity.",
        "selection": "Higher values adapt faster to new regimes or knobs; lower values produce smoother convergence.",
    },
    "gamma": {
        "label": "Discount factor",
        "effect": "Live Bellman discount factor (0.5 to 0.999) weighting future returns and potential-based forage shaping.",
        "selection": "Closer to 1 encourages long-horizon foraging and poison avoidance over myopic grabs.",
    },
    "tau": {
        "label": "Target smoothing",
        "effect": "Polyak averaging rate (0 to 0.1) updating the slow twin target critics each gradient step.",
        "selection": "Smaller values stabilize Q-targets; larger values track reward-knob changes faster.",
    },
    "alpha": {
        "label": "Entropy temperature",
        "effect": "Exploration weight scaling policy entropy in SAC (used directly when auto_alpha is off, or as starting value when on).",
        "selection": "Higher alpha widens exploration; lower alpha sharpens greedy exploitation.",
    },
    "auto_alpha": {
        "label": "Auto entropy tuning",
        "effect": "Automatically tunes alpha toward target entropy -3.0 (true or false). Can be toggled live.",
        "selection": "Keeps exploration high early in training and tightens automatically as Q-estimates mature.",
    },
    "batch_size": {
        "label": "Mini-batch size",
        "effect": "Number of experience transitions sampled from the replay buffer per gradient step (16 to 512).",
        "selection": "Larger batches reduce gradient variance at higher compute cost per step.",
    },
    "train_every": {
        "label": "Train every N steps",
        "effect": "Run SAC gradient updates once every N simulation steps (1 to 32) and on episode end. Live knob.",
        "selection": "Training every 4 steps is standard in SAC and keeps live browser playback smooth while remaining sample-efficient.",
    },
    "updates_per_step": {
        "label": "Updates per step",
        "effect": "Number of SAC gradient updates executed each simulation tick after warmup (0 pauses learning live).",
        "selection": "Higher replay ratios speed up sample efficiency per episode at slightly slower wall-clock ticks.",
    },
    "learning_starts": {
        "label": "Warmup transitions",
        "effect": "Number of initial experience steps collected before the first gradient update runs.",
        "selection": "Populates the replay buffer with diverse trajectories before critic optimization begins.",
    },
    "respawn_mutation": {
        "label": "Respawn mutation",
        "effect": "Gentle Gaussian perturbation scale (0 to 0.05) applied to actor weights on each new generation respawn, preserving calibrated Q-critics and replay memory. Zero gives pure persistent RL.",
        "selection": "Adds subtle generational exploration across episodes without destabilizing critic value estimates.",
    },
    "rewards.energy": {
        "label": "Energy reward weight",
        "effect": "Live multiplier on normalized net energy gain (meal gain minus upkeep, divided by 10). Zero disables this term completely.",
        "selection": "Primary biological objective driving foraging and poison avoidance.",
    },
    "rewards.death_penalty": {
        "label": "Starvation penalty",
        "effect": "Live terminal penalty subtracted when energy hits zero and the episode ends. Zero disables this term completely.",
        "selection": "Teaches the critic to strongly avoid empty-energy trajectories.",
    },
    "rewards.survival_bonus": {
        "label": "Survival bonus",
        "effect": "Optional live reward added on every non-terminal step. Set to 0 to disable completely.",
        "selection": "Encourages staying alive longer even when meals are temporarily sparse.",
    },
    "rewards.forage_shaping": {
        "label": "Forage shaping (PBRS)",
        "effect": "Optional potential-based shaping weight on gamma * Phi(s') - Phi(s) over edible food sensors. Set to 0 to disable completely.",
        "selection": "Policy-invariant shaping (Ng et al. 1999) that accelerates early food tracking without hovering reward hacks.",
    },
    "rewards.novelty_bonus": {
        "label": "Curiosity bonus (RND)",
        "effect": "Optional live intrinsic reward from Random Network Distillation prediction error. Set to 0 to skip RND completely.",
        "selection": "Drives exploration of dark water, islands and unfamiliar sensor states; decays naturally as states become familiar.",
    },
    "rewards.collision_penalty": {
        "label": "Collision penalty",
        "effect": "Optional live penalty subtracted whenever the swimmer bounces off a rock or wall. Set to 0 to disable completely.",
        "selection": "Teaches smooth obstacle avoidance around Archipelago and Arena islands.",
    },
    "rewards.effort_penalty": {
        "label": "Effort penalty",
        "effect": "Optional live penalty on 0.5 * (turn^2 + thrust^2). Set to 0 to disable completely.",
        "selection": "Discourages jittery steering and wasted thrust.",
    },
}


class _Model(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")


class ApexRewardConfig(_Model):
    """Zero-gated live reward weights. Setting any knob to 0 disables that term completely."""

    energy: float = Field(default=1.0, ge=0.0, le=10.0)
    death_penalty: float = Field(default=5.0, ge=0.0, le=50.0)
    survival_bonus: float = Field(default=0.0, ge=0.0, le=2.0)
    forage_shaping: float = Field(default=0.0, ge=0.0, le=5.0)
    novelty_bonus: float = Field(default=0.0, ge=0.0, le=5.0)
    collision_penalty: float = Field(default=0.0, ge=0.0, le=5.0)
    effort_penalty: float = Field(default=0.0, ge=0.0, le=2.0)


class ApexConfig(_Model):
    """Architecture and live RL hyperparameters for the solo Deep-RL (SAC) swimmer."""

    count: int = Field(default=0, ge=0, le=1)
    arch: ApexArch = "mlp"
    d_model: int = Field(default=192, ge=64, le=512)
    n_heads: int = Field(default=4, ge=2, le=8)
    n_layers: int = Field(default=2, ge=1, le=6)
    hidden: list[int] = Field(default_factory=lambda: [128, 128])
    frame_stack: int = Field(default=4, ge=1, le=16)
    buffer_size: int = Field(default=50000, ge=1000, le=200000)
    lr: float = Field(default=3e-4, gt=0.0, le=1e-2)
    gamma: float = Field(default=0.99, ge=0.5, le=0.999)
    tau: float = Field(default=0.005, gt=0.0, le=0.1)
    alpha: float = Field(default=0.2, ge=0.0, le=2.0)
    auto_alpha: bool = True
    batch_size: int = Field(default=64, ge=16, le=512)
    train_every: int = Field(default=4, ge=1, le=32)
    updates_per_step: int = Field(default=1, ge=0, le=8)
    learning_starts: int = Field(default=256, ge=32, le=5000)
    respawn_mutation: float = Field(default=0.0, ge=0.0, le=0.05)
    rewards: ApexRewardConfig = Field(default_factory=ApexRewardConfig)

    @field_validator("arch")
    @classmethod
    def check_arch(cls, value: str) -> str:
        if value not in BUILTIN_APEX_ARCHS and value not in APEX_ENCODER_REGISTRY:
            known = ", ".join([*BUILTIN_APEX_ARCHS, *sorted(APEX_ENCODER_REGISTRY)])
            raise ValueError(f"Unknown Apex arch {value!r} (available: {known})")
        return value

    @field_validator("hidden")
    @classmethod
    def check_hidden(cls, value: list[int]) -> list[int]:
        if not 1 <= len(value) <= 4:
            raise ValueError("Apex hidden layers must have between 1 and 4 layers")
        if any(not isinstance(w, int) or isinstance(w, bool) or not 16 <= w <= 512 for w in value):
            raise ValueError("Each Apex hidden layer width must be an integer between 16 and 512")
        return list(value)

    @model_validator(mode="after")
    def check_heads(self) -> ApexConfig:
        if self.arch == "transformer" and self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        return self


def _init_orthogonal(lin: nn.Linear, rng: np.random.Generator | None, gain: float) -> None:
    if rng is None:
        return
    rows, cols = lin.weight.shape
    flat = rng.standard_normal((rows, cols)).astype(np.float64)
    if rows < cols:
        flat = flat.T
    q, r = np.linalg.qr(flat)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q *= signs
    if rows < cols:
        q = q.T
    with torch.no_grad():
        lin.weight.copy_(torch.from_numpy((q * gain).astype(np.float32)))
        if lin.bias is not None:
            lin.bias.zero_()


def _init_param_normal(param: nn.Parameter, rng: np.random.Generator | None, std: float = 0.02):
    if rng is None:
        return
    arr = rng.normal(0.0, std, size=tuple(param.shape)).astype(np.float32)
    with torch.no_grad():
        param.copy_(torch.from_numpy(arr))


class RunningObsNorm:
    """Welford running per-channel normalization shared across stacked frames."""

    def __init__(self, obs_dim: int):
        self.obs_dim = int(obs_dim)
        self.count = 0.0
        self.mean = np.zeros(self.obs_dim, dtype=np.float64)
        self.m2 = np.ones(self.obs_dim, dtype=np.float64)

    def update(self, obs_frame: np.ndarray) -> None:
        x = np.asarray(obs_frame, dtype=np.float64)
        self.count += 1.0
        delta = x - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (x - self.mean)

    def normalize_tensor(self, stacked: torch.Tensor, frame_stack: int) -> torch.Tensor:
        if self.count < 16.0:
            return stacked
        std = np.sqrt(self.m2 / max(1.0, self.count)) + 1e-4
        mean_t = torch.as_tensor(self.mean, dtype=torch.float32, device=stacked.device)
        std_t = torch.as_tensor(std, dtype=torch.float32, device=stacked.device)
        b = stacked.shape[0]
        view = stacked.view(b, frame_stack, self.obs_dim)
        normed = torch.clamp((view - mean_t) / std_t, -5.0, 5.0)
        return normed.reshape(b, frame_stack * self.obs_dim)

    def to_state(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": self.mean.tolist(),
            "m2": self.m2.tolist(),
        }

    def load_state(self, data: dict[str, Any] | None) -> None:
        if not data:
            return
        self.count = float(data.get("count", 0.0))
        mean = data.get("mean")
        m2 = data.get("m2")
        if mean is not None and len(mean) == self.obs_dim:
            self.mean = np.asarray(mean, dtype=np.float64)
        if m2 is not None and len(m2) == self.obs_dim:
            self.m2 = np.asarray(m2, dtype=np.float64)


class PreNormResBlock(nn.Module):
    """SimBa / BroNet-style Pre-LayerNorm inverted-bottleneck residual block."""

    def __init__(
        self, d_model: int, mult: int = 2, rng: np.random.Generator | None = None
    ):
        super().__init__()
        inner = d_model * mult
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, inner)
        self.fc2 = nn.Linear(inner, d_model)
        _init_orthogonal(self.fc1, rng, math.sqrt(2.0))
        _init_orthogonal(self.fc2, rng, 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class ResNetEncoder(nn.Module):
    """Pre-Norm Residual MLP encoder for high-capacity continuous-control SAC."""

    def __init__(
        self,
        state_dim: int,
        d_model: int,
        n_layers: int,
        rng: np.random.Generator | None = None,
    ):
        super().__init__()
        self.in_proj = nn.Linear(state_dim, d_model)
        _init_orthogonal(self.in_proj, rng, math.sqrt(2.0))
        self.blocks = nn.ModuleList(
            [PreNormResBlock(d_model, mult=2, rng=rng) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, state: torch.Tensor, return_attn: bool = False):
        h = self.in_proj(state)
        for blk in self.blocks:
            h = blk(h)
        out = self.final_norm(h)
        return (out, None) if return_attn else out


class QKAttentionBlock(nn.Module):
    """Pre-Norm Multi-Head Self-Attention with QK-Norm + Residual FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rng: np.random.Generator | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        _init_orthogonal(self.qkv, rng, 1.0)
        _init_orthogonal(self.proj, rng, 0.5)
        self.ffn = PreNormResBlock(d_model, mult=2, rng=rng)

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        b, seq, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # (B, H, S, Dh)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        if return_weights:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            attn = F.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v)
        else:
            attn = None
            ctx = F.scaled_dot_product_attention(q, k, v)

        ctx = ctx.transpose(1, 2).contiguous().view(b, seq, d)
        x = x + self.proj(ctx)
        x = self.ffn(x)
        return (x, attn) if return_weights else x


class ModalityTemporalTransformer(nn.Module):
    """Joint Modality + Temporal Transformer encoder with live modality attention focus."""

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
        self.obs_dim = obs_dim
        self.frame_stack = frame_stack
        self.modalities = [(name, list(idxs)) for name, idxs in modalities]
        self.d_model = d_model

        self.mod_projs = nn.ModuleList()
        for _, idxs in self.modalities:
            lin = nn.Linear(len(idxs) * frame_stack, d_model)
            _init_orthogonal(lin, rng, math.sqrt(2.0))
            self.mod_projs.append(lin)
        self.mod_emb = nn.Parameter(torch.zeros(1, len(self.modalities), d_model))
        _init_param_normal(self.mod_emb, rng, 0.02)

        self.time_proj = nn.Linear(obs_dim, d_model)
        _init_orthogonal(self.time_proj, rng, math.sqrt(2.0))
        self.time_pos = nn.Parameter(torch.zeros(1, frame_stack, d_model))
        _init_param_normal(self.time_pos, rng, 0.02)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        _init_param_normal(self.cls_token, rng, 0.02)

        self.blocks = nn.ModuleList(
            [QKAttentionBlock(d_model, n_heads, rng=rng) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, state: torch.Tensor, return_attn: bool = False):
        b = state.shape[0]
        seq = state.view(b, self.frame_stack, self.obs_dim)

        # 1. Semantic modality tokens (each carries its T-frame trajectory).
        mod_tokens = []
        for idx, (_, cols) in enumerate(self.modalities):
            chunk = seq[:, :, cols].reshape(b, self.frame_stack * len(cols))
            mod_tokens.append(self.mod_projs[idx](chunk))
        mod_seq = torch.stack(mod_tokens, dim=1) + self.mod_emb  # (B, M, D)

        # 2. Temporal frame tokens (each carries one full simultaneous frame).
        time_seq = self.time_proj(seq) + self.time_pos  # (B, T, D)

        # 3. Prepend [CLS] readout token -> total sequence = 1 + M + T.
        cls = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls, mod_seq, time_seq], dim=1)

        attn_weights = None
        for li, blk in enumerate(self.blocks):
            want = return_attn and li == len(self.blocks) - 1
            if want:
                tokens, attn_weights = blk(tokens, return_weights=True)
            else:
                tokens = blk(tokens, return_weights=False)

        out = self.final_norm(tokens[:, 0])
        if not return_attn:
            return out

        # Extract last-layer [CLS] attention over the M modality tokens (averaged across heads).
        m_count = len(self.modalities)
        cls_mod = attn_weights[0, :, 0, 1 : 1 + m_count].mean(dim=0)  # (M,)
        cls_mod = cls_mod / (cls_mod.sum() + 1e-8)
        focus = {
            name: round(float(cls_mod[i].item()), 3)
            for i, (name, _) in enumerate(self.modalities)
        }
        return out, focus


def _build_trunk(
    in_dim: int, hidden: tuple[int, ...], rng: np.random.Generator | None = None
) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for width in hidden:
        lin = nn.Linear(prev, width)
        _init_orthogonal(lin, rng, math.sqrt(2.0))
        layers.extend([lin, nn.LayerNorm(width), nn.SiLU()])
        prev = width
    return nn.Sequential(*layers)


class SquashedGaussianActor(nn.Module):
    """SAC stochastic policy outputting squashed actions a = tanh(u) in (-1, 1)^3."""

    def __init__(
        self,
        state_dim: int,
        hidden: tuple[int, ...],
        action_dim: int = OUTPUTS,
        rng: np.random.Generator | None = None,
    ):
        super().__init__()
        self.hidden = hidden
        self.trunk = _build_trunk(state_dim, hidden, rng)
        last = hidden[-1]
        self.mu_head = nn.Linear(last, action_dim)
        self.log_std_head = nn.Linear(last, action_dim)
        _init_orthogonal(self.mu_head, rng, 0.01)
        _init_orthogonal(self.log_std_head, rng, 0.01)
        with torch.no_grad():
            self.log_std_head.bias.fill_(-0.5)

    def forward_features(self, state: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        activations: list[torch.Tensor] = []
        h = state
        for i in range(0, len(self.trunk), 3):
            h = self.trunk[i + 2](self.trunk[i + 1](self.trunk[i](h)))
            activations.append(h)
        return h, activations

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(state)
        mu = self.mu_head(h)
        log_std = torch.clamp(self.log_std_head(h), LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std

    def sample(
        self, state: torch.Tensor, noise: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reparameterized squashed sample with numerically exact Jacobian log-prob."""
        mu, log_std = self.forward(state)
        std = log_std.exp()
        eps = torch.randn_like(mu) if noise is None else noise
        u = mu + std * eps
        action = torch.tanh(u)
        # Exact Gaussian log-prob minus numerically stable log(1 - tanh^2(u)) Jacobian.
        log_gauss = -0.5 * (((u - mu) / (std + 1e-8)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
        log_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        log_prob = (log_gauss - log_jac).sum(dim=-1)
        mean_action = torch.tanh(mu)
        return action, log_prob, mean_action


class QNetwork(nn.Module):
    """Single Q(s, a) critic with LayerNorm + SiLU for stable off-policy replay learning."""

    def __init__(
        self,
        state_dim: int,
        hidden: tuple[int, ...],
        action_dim: int = OUTPUTS,
        rng: np.random.Generator | None = None,
    ):
        super().__init__()
        self.trunk = _build_trunk(state_dim + action_dim, hidden, rng)
        self.head = nn.Linear(hidden[-1], 1)
        _init_orthogonal(self.head, rng, 1.0)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(torch.cat([state, action], dim=-1))).squeeze(-1)


class RNDModule(nn.Module):
    """Lightweight Random Network Distillation for live non-stationary curiosity."""

    def __init__(
        self, state_dim: int, embed_dim: int = 32, rng: np.random.Generator | None = None
    ):
        super().__init__()
        t1 = nn.Linear(state_dim, 64)
        t2 = nn.Linear(64, embed_dim)
        _init_orthogonal(t1, rng, math.sqrt(2.0))
        _init_orthogonal(t2, rng, 1.0)
        self.target = nn.Sequential(t1, nn.SiLU(), t2)
        for p in self.target.parameters():
            p.requires_grad_(False)
        p1 = nn.Linear(state_dim, 64)
        p2 = nn.Linear(64, 64)
        p3 = nn.Linear(64, embed_dim)
        _init_orthogonal(p1, rng, math.sqrt(2.0))
        _init_orthogonal(p2, rng, math.sqrt(2.0))
        _init_orthogonal(p3, rng, 1.0)
        self.predictor = nn.Sequential(p1, nn.LayerNorm(64), nn.SiLU(), p2, nn.SiLU(), p3)
        self.count = 0.0
        self.mean = 0.0
        self.m2 = 1.0

    def intrinsic_error(self, next_state: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            tgt = self.target(next_state)
        pred = self.predictor(next_state)
        return ((pred - tgt) ** 2).mean(dim=-1)

    def normalize(self, raw_err: torch.Tensor) -> torch.Tensor:
        vals = raw_err.detach().cpu().numpy()
        for v in vals:
            self.count += 1.0
            delta = float(v) - self.mean
            self.mean += delta / self.count
            self.m2 += delta * (float(v) - self.mean)
        std = math.sqrt(self.m2 / max(1.0, self.count)) + 1e-6
        return torch.clamp(raw_err.detach() / std, 0.0, 5.0)

    def stats_dict(self) -> dict[str, float]:
        return {"count": self.count, "mean": self.mean, "m2": self.m2}

    def load_stats(self, data: dict[str, float]) -> None:
        self.count = float(data.get("count", 0.0))
        self.mean = float(data.get("mean", 0.0))
        self.m2 = float(data.get("m2", 1.0))


class ComponentReplayBuffer:
    """Ring buffer storing raw transition components for instant live reward re-scoring."""

    def __init__(self, capacity: int, state_dim: int, action_dim: int = OUTPUTS):
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.obs = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self.comps = np.zeros((self.capacity, NUM_COMPONENTS), dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        comps: np.ndarray,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        i = self.ptr
        self.obs[i] = obs
        self.actions[i] = action
        self.comps[i] = comps
        self.next_obs[i] = next_obs
        self.dones[i] = 1.0 if done else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, rng: np.random.Generator, device: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.actions[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.comps[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_obs[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.dones[idx], dtype=torch.float32, device=device),
        )

    def to_state(self, max_items: int = MAX_SERIALIZED_TRANSITIONS) -> dict[str, Any]:
        keep = min(self.size, max_items)
        if keep == 0:
            return {
                "capacity": self.capacity,
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "count": 0,
                "blob": "",
            }
        if self.size < self.capacity:
            order = np.arange(self.size - keep, self.size)
        else:
            start = (self.ptr - keep) % self.capacity
            order = (np.arange(keep) + start) % self.capacity
        packed = np.concatenate(
            [
                self.obs[order],
                self.next_obs[order],
                self.actions[order],
                self.comps[order],
                self.dones[order, None],
            ],
            axis=1,
        ).astype(np.float32, copy=False)
        blob = base64.b64encode(zlib.compress(packed.tobytes(), level=1)).decode("ascii")
        return {
            "capacity": self.capacity,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "count": int(keep),
            "blob": blob,
        }

    @classmethod
    def from_state(
        cls, data: dict[str, Any], capacity: int, state_dim: int, action_dim: int = OUTPUTS
    ) -> ComponentReplayBuffer:
        buf = cls(capacity, state_dim, action_dim)
        count = int(data.get("count", 0))
        blob = data.get("blob", "")
        if count > 0 and blob:
            raw = zlib.decompress(base64.b64decode(blob.encode("ascii")))
            cols = state_dim * 2 + action_dim + NUM_COMPONENTS + 1
            arr = np.frombuffer(raw, dtype=np.float32).reshape(count, cols)
            keep = min(count, capacity)
            arr = arr[-keep:]
            s = state_dim
            buf.obs[:keep] = arr[:, :s]
            buf.next_obs[:keep] = arr[:, s : 2 * s]
            buf.actions[:keep] = arr[:, 2 * s : 2 * s + action_dim]
            buf.comps[:keep] = arr[:, 2 * s + action_dim : 2 * s + action_dim + NUM_COMPONENTS]
            buf.dones[:keep] = arr[:, -1]
            buf.size = keep
            buf.ptr = keep % capacity
        return buf


def _encode_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in sd.items():
        arr = v.detach().cpu().numpy().astype(np.float32, copy=False)
        out[k] = {
            "shape": list(arr.shape),
            "data": base64.b64encode(zlib.compress(arr.tobytes(), level=1)).decode("ascii"),
        }
    return out


def _decode_state_dict(encoded: dict[str, Any]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, item in encoded.items():
        raw = zlib.decompress(base64.b64decode(item["data"].encode("ascii")))
        arr = np.frombuffer(raw, dtype=np.float32).reshape(item["shape"]).copy()
        out[k] = torch.from_numpy(arr)
    return out


def _encode_opt_state(opt: torch.optim.Optimizer) -> dict[str, Any]:
    sd = opt.state_dict()
    enc_state: dict[str, dict[str, Any]] = {}
    for pid, pstate in sd["state"].items():
        entry: dict[str, Any] = {}
        for k, v in pstate.items():
            if isinstance(v, torch.Tensor):
                arr = v.detach().cpu().numpy().astype(np.float32, copy=False)
                entry[k] = {
                    "t": True,
                    "shape": list(arr.shape),
                    "data": base64.b64encode(zlib.compress(arr.tobytes(), level=1)).decode("ascii"),
                }
            else:
                entry[k] = {"t": False, "v": v}
        enc_state[str(pid)] = entry
    return {"state": enc_state, "param_groups": sd["param_groups"]}


def _decode_opt_state(opt: torch.optim.Optimizer, encoded: dict[str, Any] | None) -> None:
    if not encoded or not encoded.get("state"):
        return
    dec_state: dict[int, dict[str, Any]] = {}
    for pid, pstate in encoded["state"].items():
        entry: dict[str, Any] = {}
        for k, item in pstate.items():
            if item.get("t"):
                raw = zlib.decompress(base64.b64decode(item["data"].encode("ascii")))
                arr = np.frombuffer(raw, dtype=np.float32).reshape(item["shape"]).copy()
                entry[k] = torch.from_numpy(arr)
            else:
                entry[k] = item["v"]
        dec_state[int(pid)] = entry
    opt.load_state_dict({"state": dec_state, "param_groups": encoded["param_groups"]})


class ApexBrain:
    """Single-creature Deep SAC brain with component replay buffer and live reward knobs."""

    kind = "apex"

    def __init__(
        self,
        *,
        inputs: int,
        hidden: tuple[int, ...],
        frame_stack: int,
        buffer_size: int,
        outputs: int = OUTPUTS,
        arch: ApexArch = "mlp",
        d_model: int = 192,
        n_heads: int = 4,
        n_layers: int = 2,
        modalities: list[tuple[str, list[int]]] | None = None,
        lr: float = 3e-4,
        alpha: float = 0.2,
        device: str = "cpu",
        rng: np.random.Generator | None = None,
    ):
        self.inputs = int(inputs)
        self.outputs = int(outputs)
        self.arch: ApexArch = arch
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.hidden = tuple(int(w) for w in hidden)
        self.activation = "silu"
        self.frame_stack = int(frame_stack)
        self.state_dim = self.inputs * self.frame_stack
        self.modalities: list[tuple[str, list[int]]] = (
            [(n, list(idx)) for n, idx in modalities]
            if modalities
            else [("Sensors", list(range(self.inputs)))]
        )
        self.device = resolve_device(device)
        if self.device == "cpu" and torch.get_num_threads() > 1:
            torch.set_num_threads(1)

        self.obs_norm = RunningObsNorm(self.inputs)

        if self.arch == "transformer":
            self.encoder: nn.Module | None = ModalityTemporalTransformer(
                obs_dim=self.inputs,
                frame_stack=self.frame_stack,
                modalities=self.modalities,
                d_model=self.d_model,
                n_heads=self.n_heads,
                n_layers=self.n_layers,
                rng=rng,
            ).to(self.device)
            self.encoder_target: nn.Module | None = ModalityTemporalTransformer(
                obs_dim=self.inputs,
                frame_stack=self.frame_stack,
                modalities=self.modalities,
                d_model=self.d_model,
                n_heads=self.n_heads,
                n_layers=self.n_layers,
            ).to(self.device)
            self.encoder_target.load_state_dict(self.encoder.state_dict())
            feat_dim = self.d_model
            head_hidden = (self.d_model,)
        elif self.arch == "resnet":
            self.encoder = ResNetEncoder(
                self.state_dim, self.d_model, self.n_layers, rng=rng
            ).to(self.device)
            self.encoder_target = ResNetEncoder(
                self.state_dim, self.d_model, self.n_layers
            ).to(self.device)
            self.encoder_target.load_state_dict(self.encoder.state_dict())
            feat_dim = self.d_model
            head_hidden = (self.d_model,)
        elif self.arch in APEX_ENCODER_REGISTRY:
            enc_cls = APEX_ENCODER_REGISTRY[self.arch]
            enc_kw = {
                "obs_dim": self.inputs,
                "frame_stack": self.frame_stack,
                "modalities": self.modalities,
                "d_model": self.d_model,
                "n_heads": self.n_heads,
                "n_layers": self.n_layers,
            }
            self.encoder = enc_cls(**enc_kw, rng=rng).to(self.device)
            self.encoder_target = enc_cls(**enc_kw, rng=None).to(self.device)
            self.encoder_target.load_state_dict(self.encoder.state_dict())
            feat_dim = int(getattr(self.encoder, "out_dim", self.d_model))
            head_hidden = (self.d_model,)
        else:
            self.encoder = None
            self.encoder_target = None
            feat_dim = self.state_dim
            head_hidden = self.hidden
        self._encoder_accepts_attn = (
            self.encoder is not None
            and "return_attn" in inspect.signature(self.encoder.forward).parameters
        )

        self.actor = SquashedGaussianActor(
            feat_dim, head_hidden, action_dim=self.outputs, rng=rng
        ).to(self.device)
        self.q1 = QNetwork(feat_dim, head_hidden, action_dim=self.outputs, rng=rng).to(self.device)
        self.q2 = QNetwork(feat_dim, head_hidden, action_dim=self.outputs, rng=rng).to(self.device)
        self.q1_target = QNetwork(feat_dim, head_hidden, action_dim=self.outputs).to(self.device)
        self.q2_target = QNetwork(feat_dim, head_hidden, action_dim=self.outputs).to(self.device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())

        self._q_head_params = [*self.q1.parameters(), *self.q2.parameters()]
        self._q_params = (
            [*self.encoder.parameters(), *self._q_head_params]
            if self.encoder is not None
            else list(self._q_head_params)
        )
        self._q_target_params = (
            [
                *self.encoder_target.parameters(),
                *self.q1_target.parameters(),
                *self.q2_target.parameters(),
            ]
            if self.encoder_target is not None
            else [*self.q1_target.parameters(), *self.q2_target.parameters()]
        )
        for p in self._q_target_params:
            p.requires_grad_(False)

        self.rnd = RNDModule(self.state_dim, rng=rng).to(self.device)

        init_alpha = max(1e-4, float(alpha))
        self.log_alpha = torch.tensor(
            math.log(init_alpha), dtype=torch.float32, device=self.device, requires_grad=True
        )
        self.target_entropy = -float(self.outputs)

        self._lr = float(lr)
        opt_cls = torch.optim.AdamW if self.arch != "mlp" else torch.optim.Adam
        opt_kw = {"weight_decay": 1e-4} if self.arch != "mlp" else {}
        self.actor_opt = opt_cls(self.actor.parameters(), lr=self._lr, **opt_kw)
        self.critic_opt = opt_cls(self._q_params, lr=self._lr, **opt_kw)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self._lr)
        self.rnd_opt = torch.optim.Adam(self.rnd.predictor.parameters(), lr=self._lr)

        self.buffer = ComponentReplayBuffer(buffer_size, self.state_dim, action_dim=self.outputs)
        self.frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self.env_steps = 0

        # Pending transition awaiting next_obs on the following tick.
        self.pending_state: np.ndarray | None = None
        self.pending_action: np.ndarray | None = None
        self.pending_comps: np.ndarray | None = None

        # Live telemetry & episode tracking.
        self.episode = 1
        self.episode_start_tick = 0
        self.episode_return = 0.0
        self.episode_meals = 0
        self.episode_spores = 0
        self.episode_poisons = 0
        self.episode_stored = 0
        self.episode_stored_poisons = 0
        self.episode_ate_stored = 0
        self.episode_collisions = 0
        self.episode_predator_chases = 0
        self.episode_predator_hits = 0
        self.episode_predator_escapes = 0
        self.episode_q_sum = 0.0
        self.episode_steps = 0
        self.episodes: list[dict[str, Any]] = []

        self.updates = 0
        self.last_reward: float | None = None
        self.last_td: float | None = None
        self.last_q: float | None = None
        self.last_actor_loss: float | None = None
        self.last_critic_loss: float | None = None
        self.last_entropy: float | None = None
        self.last_alpha: float = init_alpha
        self.last_breakdown: dict[str, float] = {}
        self.last_rnd_loss: float | None = None
        self.last_attention: dict[str, float] = {}

    @classmethod
    def create(
        cls,
        rng: np.random.Generator,
        inputs: int,
        cfg: ApexConfig,
        device: str = "cpu",
        outputs: int = OUTPUTS,
        modalities: list[tuple[str, list[int]]] | None = None,
    ) -> ApexBrain:
        return cls(
            inputs=inputs,
            hidden=tuple(cfg.hidden),
            frame_stack=cfg.frame_stack,
            buffer_size=cfg.buffer_size,
            outputs=outputs,
            arch=cfg.arch,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            modalities=modalities,
            lr=cfg.lr,
            alpha=cfg.alpha,
            device=device,
            rng=rng,
        )

    def mutate_actor(self, rng: np.random.Generator, scale: float) -> None:
        """Apply gentle generational perturbation to actor weights while preserving critics."""
        if scale <= 0.0:
            return
        with torch.no_grad():
            for p in self.actor.parameters():
                if p.ndim >= 2:
                    std = float(p.std().item()) or 0.1
                    noise = rng.normal(0.0, scale * std, size=tuple(p.shape)).astype(np.float32)
                    p.add_(torch.from_numpy(noise).to(self.device))

    def to(self, device: str) -> ApexBrain:
        target = resolve_device(device)
        if target == self.device:
            return self
        self.device = target
        if self.device == "cpu" and torch.get_num_threads() > 1:
            torch.set_num_threads(1)
        if self.encoder is not None:
            self.encoder.to(target)
        if self.encoder_target is not None:
            self.encoder_target.to(target)
        self.actor.to(target)
        self.q1.to(target)
        self.q2.to(target)
        self.q1_target.to(target)
        self.q2_target.to(target)
        self._q_head_params = [*self.q1.parameters(), *self.q2.parameters()]
        self._q_params = (
            [*self.encoder.parameters(), *self._q_head_params]
            if self.encoder is not None
            else list(self._q_head_params)
        )
        self._q_target_params = (
            [
                *self.encoder_target.parameters(),
                *self.q1_target.parameters(),
                *self.q2_target.parameters(),
            ]
            if self.encoder_target is not None
            else [*self.q1_target.parameters(), *self.q2_target.parameters()]
        )
        self.rnd.to(target)
        saved_alpha_opt = _encode_opt_state(self.alpha_opt)
        self.log_alpha = self.log_alpha.detach().to(target).requires_grad_(True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self._lr)
        _decode_opt_state(self.alpha_opt, saved_alpha_opt)
        for opt in (self.actor_opt, self.critic_opt, self.alpha_opt, self.rnd_opt):
            for pstate in opt.state.values():
                for k, v in pstate.items():
                    if isinstance(v, torch.Tensor):
                        pstate[k] = v.to(target)
        return self

    def sync_lr(self, lr: float) -> None:
        if abs(lr - self._lr) < 1e-12:
            return
        self._lr = float(lr)
        for opt in (self.actor_opt, self.critic_opt, self.alpha_opt, self.rnd_opt):
            for group in opt.param_groups:
                group["lr"] = self._lr

    @property
    def enabled_units(self) -> int:
        if self.arch == "mlp":
            return sum(self.hidden)
        return self.d_model * self.n_layers

    @property
    def total_weights(self) -> int:
        mods: list[nn.Module] = [self.actor, self.q1, self.q2]
        if self.encoder is not None:
            mods.append(self.encoder)
        return sum(p.numel() for mod in mods for p in mod.parameters())

    def _encode(
        self, state: torch.Tensor, *, target: bool = False, return_attn: bool = False
    ) -> tuple[torch.Tensor, dict[str, float] | None]:
        normed = (
            self.obs_norm.normalize_tensor(state, self.frame_stack)
            if self.arch != "mlp"
            else state
        )
        enc = self.encoder_target if target else self.encoder
        if enc is None:
            return normed, None
        if return_attn and self._encoder_accepts_attn:
            res = enc(normed, return_attn=True)
            if isinstance(res, tuple):
                return res[0], res[1]
            return res, None
        res = enc(normed, return_attn=False) if self._encoder_accepts_attn else enc(normed)
        if isinstance(res, tuple):
            return res[0], None
        return res, None

    @property
    def plastic_weights(self) -> int:
        return self.total_weights

    def mute(self, layer: int, index: int) -> None:
        raise ValueError("Muting individual units is not supported on Apex SAC brains")

    def spawn(self, rng: np.random.Generator, mutation: float) -> ApexBrain:
        # Solo persistent mind does not reproduce/clone.
        return self

    def reset_episode_buffer(self) -> None:
        self.frames.clear()
        self.pending_state = None
        self.pending_action = None
        self.pending_comps = None

    def stack_obs(self, obs: np.ndarray, *, mutate: bool = True) -> np.ndarray:
        vec = np.asarray(obs, dtype=np.float32)
        if not mutate:
            if not self.frames:
                return np.tile(vec, self.frame_stack)
            items = list(self.frames)[-(self.frame_stack - 1) :] if self.frame_stack > 1 else []
            while len(items) < self.frame_stack - 1:
                items.insert(0, vec)
            return np.concatenate([*items, vec], axis=0)
        if not self.frames:
            for _ in range(self.frame_stack):
                self.frames.append(vec.copy())
        else:
            self.frames.append(vec.copy())
        return np.concatenate(list(self.frames), axis=0)

    def current_alpha(self, cfg: ApexConfig) -> float:
        if cfg.auto_alpha:
            return float(self.log_alpha.exp().item())
        return float(cfg.alpha)

    def score_components_scalar(
        self,
        comps: np.ndarray,
        next_state: np.ndarray,
        cfg: ApexConfig,
    ) -> tuple[float, dict[str, float]]:
        """Evaluate live reward for a single transition, skipping zero-weighted terms completely."""
        rw = cfg.rewards
        total = 0.0
        breakdown: dict[str, float] = {}
        if rw.energy != 0.0:
            val = float(rw.energy * comps[0])
            total += val
            breakdown["energy"] = round(val, 4)
        if rw.death_penalty != 0.0:
            val = float(-rw.death_penalty * comps[1])
            total += val
            if val != 0.0:
                breakdown["death_penalty"] = round(val, 4)
        if rw.survival_bonus != 0.0:
            val = float(rw.survival_bonus * comps[2])
            total += val
            breakdown["survival_bonus"] = round(val, 4)
        if rw.forage_shaping != 0.0:
            val = float(rw.forage_shaping * (cfg.gamma * comps[4] - comps[3]))
            total += val
            breakdown["forage_shaping"] = round(val, 4)
        if rw.collision_penalty != 0.0:
            val = float(-rw.collision_penalty * comps[5])
            total += val
            if val != 0.0:
                breakdown["collision_penalty"] = round(val, 4)
        if rw.effort_penalty != 0.0:
            val = float(-rw.effort_penalty * comps[6])
            total += val
            breakdown["effort_penalty"] = round(val, 4)
        if rw.novelty_bonus != 0.0:
            with torch.no_grad():
                ns = torch.as_tensor(next_state[None, :], dtype=torch.float32, device=self.device)
                err = self.rnd.intrinsic_error(ns)
                std = math.sqrt(self.rnd.m2 / max(1.0, self.rnd.count)) + 1e-6
                norm = float(torch.clamp(err / std, 0.0, 5.0).item())
            val = float(rw.novelty_bonus * norm)
            total += val
            breakdown["novelty_bonus"] = round(val, 4)
        return total, breakdown

    def _batch_rewards(
        self,
        comps: torch.Tensor,
        next_obs: torch.Tensor,
        cfg: ApexConfig,
    ) -> torch.Tensor:
        rw = cfg.rewards
        reward = torch.zeros(comps.shape[0], dtype=torch.float32, device=self.device)
        if rw.energy != 0.0:
            reward = reward + rw.energy * comps[:, 0]
        if rw.death_penalty != 0.0:
            reward = reward - rw.death_penalty * comps[:, 1]
        if rw.survival_bonus != 0.0:
            reward = reward + rw.survival_bonus * comps[:, 2]
        if rw.forage_shaping != 0.0:
            reward = reward + rw.forage_shaping * (cfg.gamma * comps[:, 4] - comps[:, 3])
        if rw.collision_penalty != 0.0:
            reward = reward - rw.collision_penalty * comps[:, 5]
        if rw.effort_penalty != 0.0:
            reward = reward - rw.effort_penalty * comps[:, 6]
        if rw.novelty_bonus != 0.0:
            raw_err = self.rnd.intrinsic_error(next_obs)
            rnd_loss = raw_err.mean()
            self.rnd_opt.zero_grad(set_to_none=True)
            rnd_loss.backward()
            nn.utils.clip_grad_norm_(self.rnd.predictor.parameters(), GRAD_CLIP_NORM)
            self.rnd_opt.step()
            self.last_rnd_loss = float(rnd_loss.item())
            reward = reward + rw.novelty_bonus * self.rnd.normalize(raw_err)
        else:
            self.last_rnd_loss = None
        return reward

    def act(
        self,
        state: np.ndarray,
        rng: np.random.Generator,
        cfg: ApexConfig,
        *,
        deterministic: bool = False,
    ) -> np.ndarray:
        self.to(self.device)
        st = torch.as_tensor(state[None, :], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            want_attn = self.arch == "transformer" or (
                self.arch not in BUILTIN_APEX_ARCHS and self._encoder_accepts_attn
            )
            feat, attn = self._encode(st, return_attn=want_attn)
            if attn is not None:
                self.last_attention = attn
            if not deterministic and self.buffer.size < cfg.learning_starts:
                action_np = rng.uniform(-1.0, 1.0, size=self.outputs).astype(np.float32)
                act_t = torch.as_tensor(action_np[None, :], dtype=torch.float32, device=self.device)
                q_val = torch.minimum(self.q1(feat, act_t), self.q2(feat, act_t)).item()
            else:
                eps_np = rng.standard_normal((1, self.outputs)).astype(np.float32)
                eps = torch.as_tensor(eps_np, dtype=torch.float32, device=self.device)
                sampled, log_prob, mean_action = self.actor.sample(feat, noise=eps)
                chosen = mean_action if deterministic else sampled
                q_val = torch.minimum(self.q1(feat, chosen), self.q2(feat, chosen)).item()
                self.last_entropy = float((-log_prob).item())
                action_np = chosen[0].cpu().numpy().astype(np.float32)
        self.last_q = round(float(q_val), 6)
        self.last_alpha = self.current_alpha(cfg)
        self.episode_q_sum = round(self.episode_q_sum + self.last_q, 6)
        self.episode_steps += 1
        return action_np

    def finish_transition(
        self,
        *,
        next_state: np.ndarray,
        phi_next: float,
        done: bool,
        cfg: ApexConfig,
        rng: np.random.Generator,
        frozen: bool = False,
    ) -> None:
        if self.pending_state is None or self.pending_action is None or self.pending_comps is None:
            return
        comps = self.pending_comps.copy()
        comps[4] = 0.0 if done else float(phi_next)
        if done:
            comps[1] = 1.0
            comps[2] = 0.0
        reward, breakdown = self.score_components_scalar(comps, next_state, cfg)
        self.last_reward = reward
        self.last_breakdown = breakdown
        self.episode_return += reward
        self.buffer.add(self.pending_state, self.pending_action, comps, next_state, done)
        if self.arch != "mlp":
            self.obs_norm.update(self.pending_state[-self.inputs :])
        self.env_steps += 1
        self.pending_state = None
        self.pending_action = None
        self.pending_comps = None
        if (
            not frozen
            and cfg.updates_per_step > 0
            and self.buffer.size >= cfg.learning_starts
            and (done or self.env_steps % cfg.train_every == 0)
        ):
            self.train_steps(cfg, rng)

    def train_steps(self, cfg: ApexConfig, rng: np.random.Generator) -> None:
        self.sync_lr(cfg.lr)
        batch = min(cfg.batch_size, self.buffer.size)
        for _ in range(cfg.updates_per_step):
            obs, actions, comps, next_obs, dones = self.buffer.sample(batch, rng, self.device)
            rewards = self._batch_rewards(comps, next_obs, cfg)
            alpha = (
                self.log_alpha.exp().detach()
                if cfg.auto_alpha
                else torch.tensor(cfg.alpha, dtype=torch.float32, device=self.device)
            )

            # 1. Critic + shared encoder update (twin clipped Q-targets)
            with torch.no_grad():
                eps_next = torch.as_tensor(
                    rng.standard_normal((batch, self.outputs)).astype(np.float32),
                    device=self.device,
                )
                next_feat_pi, _ = self._encode(next_obs, target=False)
                next_action, next_log_prob, _ = self.actor.sample(next_feat_pi, noise=eps_next)
                next_feat_targ, _ = self._encode(next_obs, target=True)
                q1_next = self.q1_target(next_feat_targ, next_action)
                q2_next = self.q2_target(next_feat_targ, next_action)
                min_q_next = torch.minimum(q1_next, q2_next) - alpha * next_log_prob
                target_q = rewards + cfg.gamma * (1.0 - dones) * min_q_next

            feat, _ = self._encode(obs, target=False)
            q1_pred = self.q1(feat, actions)
            q2_pred = self.q2(feat, actions)
            td_err = (target_q - 0.5 * (q1_pred + q2_pred)).detach().abs().mean()
            critic_loss = F.mse_loss(q1_pred, target_q) + F.mse_loss(q2_pred, target_q)

            self.critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self._q_params, GRAD_CLIP_NORM)
            self.critic_opt.step()

            # 2. Actor update on detached encoder features (DrQ-v2 / TD-MPC2 stability)
            feat_det = feat.detach()
            for p in self._q_head_params:
                p.requires_grad_(False)
            eps_pi = torch.as_tensor(
                rng.standard_normal((batch, self.outputs)).astype(np.float32), device=self.device
            )
            pi_action, log_prob, _ = self.actor.sample(feat_det, noise=eps_pi)
            q_pi = torch.minimum(self.q1(feat_det, pi_action), self.q2(feat_det, pi_action))
            actor_loss = (alpha * log_prob - q_pi).mean()

            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), GRAD_CLIP_NORM)
            self.actor_opt.step()
            for p in self._q_head_params:
                p.requires_grad_(True)

            # 3. Auto-entropy temperature update
            if cfg.auto_alpha:
                alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
                self.alpha_opt.zero_grad(set_to_none=True)
                alpha_loss.backward()
                self.alpha_opt.step()
                with torch.no_grad():
                    self.log_alpha.clamp_(-7.0, 2.0)

            # 4. Batched Polyak soft target update
            with torch.no_grad():
                torch._foreach_lerp_(self._q_target_params, self._q_params, cfg.tau)

            self.updates += 1
            self.last_critic_loss = float(critic_loss.item())
            self.last_actor_loss = float(actor_loss.item())
            self.last_td = float(td_err.item())
            self.last_entropy = float((-log_prob.detach()).mean().item())
            self.last_alpha = self.current_alpha(cfg)

    def complete_episode(self, tick: int) -> dict[str, Any]:
        duration = max(1, tick - self.episode_start_tick)
        record = {
            "episode": self.episode,
            "start_tick": self.episode_start_tick,
            "end_tick": tick,
            "steps": duration,
            "meals": self.episode_meals,
            "spores": self.episode_spores,
            "poisons": self.episode_poisons,
            "stored": self.episode_stored,
            "stored_poisons": self.episode_stored_poisons,
            "ate_stored": self.episode_ate_stored,
            "collisions": self.episode_collisions,
            "predator_chases": self.episode_predator_chases,
            "predator_hits": self.episode_predator_hits,
            "predator_escapes": self.episode_predator_escapes,
            "total_return": round(self.episode_return, 3),
            "mean_q": round(self.episode_q_sum / max(1, self.episode_steps), 3),
            "alpha": round(self.last_alpha, 4),
            "critic_loss": (
                None if self.last_critic_loss is None else round(self.last_critic_loss, 4)
            ),
            "updates": self.updates,
        }
        self.episodes.append(record)
        if len(self.episodes) > MAX_EPISODE_LOG:
            del self.episodes[:-MAX_EPISODE_LOG]
        self.episode += 1
        self.episode_start_tick = tick
        self.episode_return = 0.0
        self.episode_meals = 0
        self.episode_spores = 0
        self.episode_poisons = 0
        self.episode_stored = 0
        self.episode_stored_poisons = 0
        self.episode_ate_stored = 0
        self.episode_collisions = 0
        self.episode_predator_chases = 0
        self.episode_predator_hits = 0
        self.episode_predator_escapes = 0
        self.episode_q_sum = 0.0
        self.episode_steps = 0
        self.reset_episode_buffer()
        return record

    def telemetry(self, tick: int) -> dict[str, Any]:
        recent = self.episodes[-10:]
        return {
            "device": self.device,
            "arch": self.arch,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "attention": dict(self.last_attention),
            "episode": self.episode,
            "episode_steps": max(0, tick - self.episode_start_tick),
            "episode_return": round(self.episode_return, 3),
            "episode_meals": self.episode_meals,
            "episode_poisons": self.episode_poisons,
            "episode_stored": self.episode_stored,
            "episode_stored_poisons": self.episode_stored_poisons,
            "episode_ate_stored": self.episode_ate_stored,
            "episode_collisions": self.episode_collisions,
            "episode_predator_chases": self.episode_predator_chases,
            "episode_predator_hits": self.episode_predator_hits,
            "episode_predator_escapes": self.episode_predator_escapes,
            "buffer_size": self.buffer.size,
            "buffer_capacity": self.buffer.capacity,
            "updates": self.updates,
            "alpha": round(self.last_alpha, 4),
            "q_value": None if self.last_q is None else round(self.last_q, 3),
            "actor_loss": None if self.last_actor_loss is None else round(self.last_actor_loss, 4),
            "critic_loss": (
                None if self.last_critic_loss is None else round(self.last_critic_loss, 4)
            ),
            "entropy": None if self.last_entropy is None else round(self.last_entropy, 3),
            "rnd_loss": None if self.last_rnd_loss is None else round(self.last_rnd_loss, 4),
            "reward_breakdown": dict(self.last_breakdown),
            "recent_mean_steps": (
                round(sum(e["steps"] for e in recent) / len(recent), 1) if recent else 0.0
            ),
            "recent_mean_return": (
                round(sum(e["total_return"] for e in recent) / len(recent), 2) if recent else 0.0
            ),
            "best_steps": max((e["steps"] for e in self.episodes), default=0),
            "episodes": self.episodes[-200:],
        }

    def arch_label(self) -> str:
        if self.arch == "transformer":
            return (
                f"SAC Transformer {self.n_layers}L × {self.d_model}d × {self.n_heads}H "
                f"(stack {self.frame_stack})"
            )
        if self.arch == "resnet":
            return f"SAC ResNet {self.n_layers}B × {self.d_model}d (stack {self.frame_stack})"
        if self.arch != "mlp":
            return f"SAC {self.arch} {self.n_layers}L × {self.d_model}d (stack {self.frame_stack})"
        return f"SAC MLP [{', '.join(map(str, self.hidden))}] ×3 · stack {self.frame_stack}"

    def inspect_dict(self, obs: np.ndarray, device: str = "cpu") -> dict[str, Any]:
        """Lightweight read-only actor/critic snapshot (no node-edge graph for large SAC nets)."""
        self.to(device)
        stacked = self.stack_obs(obs, mutate=False)
        st = torch.as_tensor(stacked[None, :], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            feat, _ = self._encode(st, return_attn=False)
            mu, _ = self.actor(feat)
            mean_action = torch.tanh(mu)
            q_val = torch.minimum(self.q1(feat, mean_action), self.q2(feat, mean_action)).item()

        return {
            "inputs": [round(float(v), 3) for v in obs],
            "layers": [],
            "outputs": [round(float(v), 3) for v in mean_action[0].cpu().numpy()],
            "muted": [],
            "activation": self.arch_label(),
            "connections": [],
            "value": round(float(q_val), 3),
            "params": self.total_weights,
            "plastic": self.plastic_weights,
        }

    def to_state(self) -> dict[str, Any]:
        return {
            "apex": True,
            "arch": self.arch,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "modalities": [[name, idxs] for name, idxs in self.modalities],
            "obs_norm": self.obs_norm.to_state(),
            "inputs": self.inputs,
            "outputs": self.outputs,
            "hidden": list(self.hidden),
            "frame_stack": self.frame_stack,
            "lr": self._lr,
            "log_alpha": float(self.log_alpha.detach().item()),
            "encoder": (
                None if self.encoder is None else _encode_state_dict(self.encoder.state_dict())
            ),
            "encoder_target": (
                None
                if self.encoder_target is None
                else _encode_state_dict(self.encoder_target.state_dict())
            ),
            "actor": _encode_state_dict(self.actor.state_dict()),
            "q1": _encode_state_dict(self.q1.state_dict()),
            "q2": _encode_state_dict(self.q2.state_dict()),
            "q1_target": _encode_state_dict(self.q1_target.state_dict()),
            "q2_target": _encode_state_dict(self.q2_target.state_dict()),
            "rnd": _encode_state_dict(self.rnd.state_dict()),
            "rnd_stats": self.rnd.stats_dict(),
            "actor_opt": _encode_opt_state(self.actor_opt),
            "critic_opt": _encode_opt_state(self.critic_opt),
            "alpha_opt": _encode_opt_state(self.alpha_opt),
            "rnd_opt": _encode_opt_state(self.rnd_opt),
            "buffer": self.buffer.to_state(),
            "env_steps": self.env_steps,
            "frames": [f.tolist() for f in self.frames],
            "pending_state": None if self.pending_state is None else self.pending_state.tolist(),
            "pending_action": None if self.pending_action is None else self.pending_action.tolist(),
            "pending_comps": None if self.pending_comps is None else self.pending_comps.tolist(),
            "episode": self.episode,
            "episode_start_tick": self.episode_start_tick,
            "episode_return": self.episode_return,
            "episode_meals": self.episode_meals,
            "episode_spores": self.episode_spores,
            "episode_poisons": self.episode_poisons,
            "episode_stored": self.episode_stored,
            "episode_stored_poisons": self.episode_stored_poisons,
            "episode_ate_stored": self.episode_ate_stored,
            "episode_collisions": self.episode_collisions,
            "episode_predator_chases": self.episode_predator_chases,
            "episode_predator_hits": self.episode_predator_hits,
            "episode_predator_escapes": self.episode_predator_escapes,
            "episode_q_sum": self.episode_q_sum,
            "episode_steps": self.episode_steps,
            "episodes": list(self.episodes),
            "updates": self.updates,
            "last_reward": self.last_reward,
            "last_td": self.last_td,
            "last_q": self.last_q,
            "last_actor_loss": self.last_actor_loss,
            "last_critic_loss": self.last_critic_loss,
            "last_entropy": self.last_entropy,
            "last_alpha": self.last_alpha,
            "last_breakdown": dict(self.last_breakdown),
            "last_rnd_loss": self.last_rnd_loss,
            "last_attention": dict(self.last_attention),
        }

    @classmethod
    def from_state(
        cls,
        data: dict[str, Any],
        *,
        inputs: int,
        cfg: ApexConfig,
        outputs: int = OUTPUTS,
        modalities: list[tuple[str, list[int]]] | None = None,
        device: str = "cpu",
    ) -> ApexBrain:
        if not data.get("apex"):
            raise ValueError("Invalid Apex brain state")
        hidden = tuple(cfg.hidden)
        saved_out = int(data.get("outputs", OUTPUTS))
        saved_arch = data.get("arch", "mlp")
        if (
            int(data["inputs"]) != inputs
            or saved_out != outputs
            or saved_arch != cfg.arch
            or (saved_arch == "mlp" and tuple(data["hidden"]) != hidden)
            or (
                saved_arch != "mlp"
                and (
                    int(data.get("d_model", cfg.d_model)) != cfg.d_model
                    or int(data.get("n_layers", cfg.n_layers)) != cfg.n_layers
                )
            )
            or (saved_arch == "transformer" and int(data.get("n_heads", cfg.n_heads)) != cfg.n_heads)
        ):
            raise ValueError("Apex brain dimensions do not match settings")
        if int(data["frame_stack"]) != cfg.frame_stack:
            raise ValueError("Apex frame_stack does not match settings")
        saved_mods = data.get("modalities")
        mod_list = (
            [(str(n), [int(i) for i in idxs]) for n, idxs in saved_mods]
            if saved_mods
            else modalities
        )
        brain = cls(
            inputs=inputs,
            hidden=hidden,
            frame_stack=cfg.frame_stack,
            buffer_size=cfg.buffer_size,
            outputs=outputs,
            arch=cfg.arch,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            modalities=mod_list,
            lr=cfg.lr,
            alpha=math.exp(float(data.get("log_alpha", math.log(max(1e-4, cfg.alpha))))),
            device=device,
        )
        brain.obs_norm.load_state(data.get("obs_norm"))
        if brain.encoder is not None and data.get("encoder"):
            brain.encoder.load_state_dict(_decode_state_dict(data["encoder"]))
        if brain.encoder_target is not None and data.get("encoder_target"):
            brain.encoder_target.load_state_dict(_decode_state_dict(data["encoder_target"]))
        brain.actor.load_state_dict(_decode_state_dict(data["actor"]))
        brain.q1.load_state_dict(_decode_state_dict(data["q1"]))
        brain.q2.load_state_dict(_decode_state_dict(data["q2"]))
        brain.q1_target.load_state_dict(_decode_state_dict(data["q1_target"]))
        brain.q2_target.load_state_dict(_decode_state_dict(data["q2_target"]))
        brain.rnd.load_state_dict(_decode_state_dict(data["rnd"]))
        brain.rnd.load_stats(data.get("rnd_stats", {}))
        _decode_opt_state(brain.actor_opt, data.get("actor_opt"))
        _decode_opt_state(brain.critic_opt, data.get("critic_opt"))
        _decode_opt_state(brain.alpha_opt, data.get("alpha_opt"))
        _decode_opt_state(brain.rnd_opt, data.get("rnd_opt"))
        brain.sync_lr(cfg.lr)
        brain.buffer = ComponentReplayBuffer.from_state(
            data.get("buffer", {}), cfg.buffer_size, brain.state_dim, action_dim=outputs
        )
        brain.env_steps = int(data.get("env_steps", brain.buffer.size))
        brain.frames = deque(
            (np.asarray(f, dtype=np.float32) for f in data.get("frames", ())),
            maxlen=cfg.frame_stack,
        )
        ps = data.get("pending_state")
        pa = data.get("pending_action")
        pc = data.get("pending_comps")
        brain.pending_state = None if ps is None else np.asarray(ps, dtype=np.float32)
        brain.pending_action = None if pa is None else np.asarray(pa, dtype=np.float32)
        brain.pending_comps = None if pc is None else np.asarray(pc, dtype=np.float32)
        brain.episode = int(data.get("episode", 1))
        brain.episode_start_tick = int(data.get("episode_start_tick", 0))
        brain.episode_return = float(data.get("episode_return", 0.0))
        brain.episode_meals = int(data.get("episode_meals", 0))
        brain.episode_spores = int(data.get("episode_spores", 0))
        brain.episode_poisons = int(data.get("episode_poisons", 0))
        brain.episode_stored = int(data.get("episode_stored", 0))
        brain.episode_stored_poisons = int(data.get("episode_stored_poisons", 0))
        brain.episode_ate_stored = int(data.get("episode_ate_stored", 0))
        brain.episode_collisions = int(data.get("episode_collisions", 0))
        brain.episode_predator_chases = int(data.get("episode_predator_chases", 0))
        brain.episode_predator_hits = int(data.get("episode_predator_hits", 0))
        brain.episode_predator_escapes = int(data.get("episode_predator_escapes", 0))
        brain.episode_q_sum = float(data.get("episode_q_sum", 0.0))
        brain.episode_steps = int(data.get("episode_steps", 0))
        brain.episodes = list(data.get("episodes", ()))
        brain.updates = int(data.get("updates", 0))
        brain.last_reward = data.get("last_reward")
        brain.last_td = data.get("last_td")
        brain.last_q = data.get("last_q")
        brain.last_actor_loss = data.get("last_actor_loss")
        brain.last_critic_loss = data.get("last_critic_loss")
        brain.last_entropy = data.get("last_entropy")
        brain.last_alpha = float(data.get("last_alpha", cfg.alpha))
        brain.last_breakdown = dict(data.get("last_breakdown", {}))
        brain.last_rnd_loss = data.get("last_rnd_loss")
        brain.last_attention = dict(data.get("last_attention", {}))
        return brain
