"""PyTorch-определение Ноки (Llama + Short Conv1d, QK-Norm, BitNet b1.58 QAT, SubLN, Value Residual)."""

import json
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    name: str = "noki-26m"
    arch: str = "llama"
    vocab_size: int = 4096
    d_model: int = 448
    n_layers: int = 12
    n_heads: int = 14
    n_kv_heads: int = 2
    head_dim: int = 32
    ffn_hidden: int = 1152
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    rms_eps: float = 1e-5
    tie_embeddings: bool = True
    bos_id: int = 0
    eos_id: int = 1
    user_id: int = 2
    bot_id: int = 3
    dropout: float = 0.0
    qk_norm: bool = False
    short_conv: bool = False
    bitnet: bool = False
    sub_ln: bool = False
    v_resid: bool = False

    @classmethod
    def from_dict(cls, data):
        fields = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in fields})

    def validate(self):
        if self.arch != "llama":
            raise ValueError(f"Неподдерживаемая архитектура: {self.arch}")
        if not self.tie_embeddings:
            raise ValueError("Weight tying обязателен для этой модели")
        if self.d_model != self.n_heads * self.head_dim:
            raise ValueError("d_model != n_heads * head_dim")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads должно делиться на n_kv_heads")
        if self.d_model % 32 != 0 or self.ffn_hidden % 32 != 0:
            raise ValueError("d_model и ffn_hidden должны делиться на 32")
        if self.max_seq_len < 64:
            raise ValueError("max_seq_len слишком мал")
        if self.dropout < 0.0 or self.dropout >= 1.0:
            raise ValueError("dropout должен быть в [0, 1)")
        return self


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    cfg = ModelConfig.from_dict(data).validate()
    return cfg, data


class BitLinear(nn.Linear):
    """100% BitNet b1.58 QAT: поблочная (32) тернарная квантизация весов + int8 активации (STE).
    1:1 совпадает с C-ядром slm_matmul_tq2q8_rows.
    """

    def __init__(self, in_features, out_features, bias=False):
        super().__init__(in_features, out_features, bias=bias)

    def forward(self, x):
        orig_dtype = x.dtype
        xf = x.float()
        wf = self.weight.float()

        x_blk = xf.reshape(*xf.shape[:-1], -1, 32)
        x_scale = x_blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
        x_q = ((x_blk / x_scale).round().clamp(-127.0, 127.0) * x_scale).reshape_as(xf)
        x_ste = xf + (x_q - xf).detach()

        w_blk = wf.reshape(wf.shape[0], -1, 32)
        w_scale = w_blk.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
        w_q = ((w_blk / w_scale).round().clamp(-1.0, 1.0) * w_scale).reshape_as(wf)
        w_ste = wf + (w_q - wf).detach()

        return F.linear(x_ste.to(orig_dtype), w_ste.to(orig_dtype))


def make_linear(cfg: ModelConfig, in_dim: int, out_dim: int):
    cls = BitLinear if cfg.bitnet else nn.Linear
    return cls(in_dim, out_dim, bias=False)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        xf = xf * torch.rsqrt(var + self.eps)
        return (xf * self.weight.float()).to(dtype)


def build_rope_cache(seq_len, head_dim, theta, device):
    freqs = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    """x: [B, H, T, D]; cos/sin: [T, D/2]. Interleaved-пары."""
    dtype = x.dtype
    xf = x.float()
    xf = xf.view(*xf.shape[:-1], -1, 2)
    even = xf[..., 0]
    odd = xf[..., 1]
    out_even = even * cos - odd * sin
    out_odd = even * sin + odd * cos
    out = torch.stack((out_even, out_odd), dim=-1)
    return out.flatten(-2).to(dtype)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.wq = make_linear(cfg, cfg.d_model, cfg.n_heads * cfg.head_dim)
        self.wk = make_linear(cfg, cfg.d_model, cfg.n_kv_heads * cfg.head_dim)
        self.wv = make_linear(cfg, cfg.d_model, cfg.n_kv_heads * cfg.head_dim)
        self.wo = make_linear(cfg, cfg.n_heads * cfg.head_dim, cfg.d_model)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_eps) if cfg.qk_norm else None
        self.sub_norm = RMSNorm(cfg.d_model, cfg.rms_eps) if cfg.sub_ln else None
        self.v_resid_lambda = (
            nn.Parameter(torch.tensor([-2.0])) if cfg.v_resid else None
        )

    def forward(self, x, cos, sin, attn_mask=None, v0=None):
        bsz, seq_len, _ = x.shape
        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.v_resid_lambda is not None:
            if v0 is None:
                v0 = v
            else:
                lam = torch.sigmoid(self.v_resid_lambda.float()).to(v.dtype)
                v = (1.0 - lam) * v + lam * v0

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        if attn_mask is None:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True
            )
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
            )
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        if self.sub_norm is not None:
            y = self.sub_norm(y)
        return self.wo(y), v0


class FeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w1 = make_linear(cfg, cfg.d_model, cfg.ffn_hidden)
        self.w3 = make_linear(cfg, cfg.d_model, cfg.ffn_hidden)
        self.w2 = make_linear(cfg, cfg.ffn_hidden, cfg.d_model)
        self.sub_norm = RMSNorm(cfg.ffn_hidden, cfg.rms_eps) if cfg.sub_ln else None

    def forward(self, x):
        h = F.silu(self.w1(x)) * self.w3(x)
        if self.sub_norm is not None:
            h = self.sub_norm(h)
        return self.w2(h)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.attn_conv = (
            nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=4, groups=cfg.d_model, bias=False)
            if cfg.short_conv
            else None
        )
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.ffn = FeedForward(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, attn_mask=None, v0=None):
        h = self.attn_norm(x)
        if self.attn_conv is not None:
            h = self.attn_conv(F.pad(h.transpose(1, 2), (3, 0))).transpose(1, 2)
        attn_out, v0 = self.attn(h, cos, sin, attn_mask, v0=v0)
        x = x + self.drop(attn_out)
        x = x + self.drop(self.ffn(self.ffn_norm(x)))
        return x, v0


class LlamaModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.apply(self._init_weights)
        scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)
        for block in self.blocks:
            block.attn.wo.weight.data.mul_(scale)
            block.ffn.w2.weight.data.mul_(scale)
            if block.attn_conv is not None:
                nn.init.zeros_(block.attn_conv.weight)
                block.attn_conv.weight.data[:, 0, -1] = 1.0

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding=False):
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.tok_emb.weight.numel()
        return total

    def forward(self, input_ids, attention_mask=None, labels=None,
                loss_weights=None):
        bsz, seq_len = input_ids.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(
                f"seq_len={seq_len} больше max_seq_len={self.cfg.max_seq_len}"
            )
        x = self.emb_drop(self.tok_emb(input_ids))
        cos, sin = build_rope_cache(
            seq_len, self.cfg.head_dim, self.cfg.rope_theta, input_ids.device
        )

        attn_mask = None
        if attention_mask is not None:
            causal = torch.triu(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=input_ids.device),
                diagonal=1,
            )
            mask = torch.zeros(
                bsz, 1, seq_len, seq_len, dtype=x.dtype, device=x.device
            )
            mask.masked_fill_(causal, torch.finfo(x.dtype).min)
            pad = attention_mask.to(torch.bool)[:, None, None, :]
            mask.masked_fill_(~pad, torch.finfo(x.dtype).min)
            attn_mask = mask

        v0 = None
        for block in self.blocks:
            x, v0 = block(x, cos, sin, attn_mask, v0=v0)
        x = self.norm(x)
        logits = F.linear(x, self.tok_emb.weight)
        loss = None
        if labels is not None:
            ce = F.cross_entropy(
                logits.view(-1, self.cfg.vocab_size),
                labels.view(-1),
                ignore_index=-100,
                reduction="none",
            )
            if loss_weights is not None:
                w = loss_weights.view(-1).to(ce.dtype)
                denom = w.sum().clamp_min(1e-6)
                loss = (ce * w).sum() / denom
            else:
                loss = ce.mean()
        return logits, loss


def build_model(cfg: ModelConfig):
    return LlamaModel(cfg)


def load_model_from_checkpoint(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(checkpoint["config"]).validate()
    model = build_model(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    model.eval()
    return model, cfg, checkpoint