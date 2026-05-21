from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


class GLU(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc = nn.Linear(dim, dim * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.fc(x).chunk(2, dim=-1)
        return a * torch.sigmoid(b)


class GRN(nn.Module):
    def __init__(self, d_in: int, d_hid: int, d_out: int, drop: float = 0.1, d_ctx: int | None = None):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ctx = nn.Linear(int(d_ctx), d_hid, bias=False) if d_ctx is not None else None
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(d_hid, d_out)
        self.drop = nn.Dropout(drop)
        self.glu = GLU(d_out)
        self.norm = nn.LayerNorm(d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()

    def forward(self, x: torch.Tensor, ctx: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = self.skip(x)
        h = self.fc1(x)
        if self.ctx is not None and ctx is not None:
            h = h + self.ctx(ctx)
        h = self.elu(h)
        h = self.fc2(h)
        h = self.drop(h)
        h = self.glu(h)
        return self.norm(h + residual)


class VariableSelectionNetwork(nn.Module):
    def __init__(self, n_feat: int, d_model: int, d_ff: int, drop: float = 0.1, d_static: int | None = None):
        super().__init__()
        self.n_feat = int(n_feat)
        self.weight_grn = GRN(self.n_feat, d_ff, self.n_feat, drop, d_ctx=d_static)
        self.var_grns = nn.ModuleList([GRN(1, d_ff, d_model, drop, d_ctx=d_static) for _ in range(self.n_feat)])
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor, static_ctx: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, n_feat), static_ctx: (B, 1, d_static)
        w = self.weight_grn(x, ctx=static_ctx)  # (B, T, n_feat)
        w = self.softmax(w)
        out = []
        for i in range(self.n_feat):
            out.append(self.var_grns[i](x[..., i : i + 1], ctx=static_ctx))  # (B, T, d_model)
        stack = torch.stack(out, dim=2)  # (B, T, n_feat, d_model)
        selected = (stack * w.unsqueeze(-1)).sum(dim=2)  # (B, T, d_model)
        return selected, w


@dataclass(frozen=True)
class TFTOutput:
    logits: torch.Tensor  # (B, H, 2)
    past_weights: Optional[torch.Tensor] = None  # (B, L, n_past_feat)
    future_weights: Optional[torch.Tensor] = None  # (B, H, n_known_feat)
    attention: Optional[torch.Tensor] = None  # (B, H, L)


class TFTClassifier(nn.Module):
    def __init__(
        self,
        n_observed_feat: int,
        n_known_feat: int,
        n_assets: int,
        d_model: int = 64,
        nhead: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
        drop: float = 0.1,
        n_class: int = 2,
        max_len: int = 5000,
        d_static: int = 16,
        use_bm: bool = False,
        sector_cardinalities: tuple[int, ...] | None = None,
    ):
        super().__init__()
        if int(d_model) % int(nhead) != 0:
            raise ValueError("d_model must be divisible by nhead.")
        if int(n_assets) <= 0:
            raise ValueError("n_assets must be positive.")
        if int(n_observed_feat) <= 0:
            raise ValueError("n_observed_feat must be positive.")
        if int(n_known_feat) <= 0:
            raise ValueError("n_known_feat must be positive.")

        self.n_observed_feat = int(n_observed_feat)
        self.n_known_feat = int(n_known_feat)
        self.max_len = int(max_len)
        self.d_model = int(d_model)
        self.d_static = int(d_static)

        self.asset_embed = nn.Embedding(int(n_assets), self.d_static)
        if sector_cardinalities:
            cards = tuple(int(c) for c in sector_cardinalities)
            if any(c <= 0 for c in cards):
                raise ValueError("sector_cardinalities must be positive integers.")
            self.sector_embeds = nn.ModuleList([nn.Embedding(c, self.d_static) for c in cards])
        else:
            self.sector_embeds = None
        self.static_ctx = GRN(self.d_static, int(d_ff), self.d_model, float(drop))

        self.past_vsn = VariableSelectionNetwork(
            n_feat=self.n_observed_feat + self.n_known_feat,
            d_model=self.d_model,
            d_ff=int(d_ff),
            drop=float(drop),
            d_static=self.d_model,
        )
        self.future_vsn = VariableSelectionNetwork(
            n_feat=self.n_known_feat,
            d_model=self.d_model,
            d_ff=int(d_ff),
            drop=float(drop),
            d_static=self.d_model,
        )

        self.pos = nn.Parameter(torch.zeros(1, self.max_len, self.d_model))
        self.enc_lstm = nn.LSTM(
            input_size=self.d_model,
            hidden_size=self.d_model,
            num_layers=int(n_layers),
            batch_first=True,
            dropout=float(drop) if int(n_layers) > 1 else 0.0,
        )
        self.dec_lstm = nn.LSTM(
            input_size=self.d_model,
            hidden_size=self.d_model,
            num_layers=int(n_layers),
            batch_first=True,
            dropout=float(drop) if int(n_layers) > 1 else 0.0,
        )

        self.enc_gate = GLU(self.d_model)
        self.enc_norm = nn.LayerNorm(self.d_model)
        self.enc_enrich = GRN(self.d_model, int(d_ff), self.d_model, float(drop), d_ctx=self.d_model)
        self.dec_gate = GLU(self.d_model)
        self.dec_norm = nn.LayerNorm(self.d_model)
        self.dec_enrich = GRN(self.d_model, int(d_ff), self.d_model, float(drop), d_ctx=self.d_model)

        self.attn = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=int(nhead),
            dropout=float(drop),
            batch_first=True,
        )
        self.attn_gate = GLU(self.d_model)
        self.attn_norm = nn.LayerNorm(self.d_model)

        self.post = GRN(self.d_model, int(d_ff), self.d_model, float(drop), d_ctx=self.d_model)
        self.head = nn.Linear(self.d_model, int(n_class))

        self.h0_proj = nn.Linear(self.d_model, int(n_layers) * self.d_model)
        self.c0_proj = nn.Linear(self.d_model, int(n_layers) * self.d_model)

        self._init_weights()

    def _init_weights(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        *,
        x_past_observed: torch.Tensor,
        x_known_past: torch.Tensor,
        x_known_future: torch.Tensor,
        x_past_valid: Optional[torch.Tensor] = None,
        asset_id: torch.Tensor,
        sector_id: Optional[torch.Tensor] = None,
        return_interpret: bool = False,
    ) -> TFTOutput:
        if x_past_observed.dim() != 3 or x_known_past.dim() != 3 or x_known_future.dim() != 3:
            raise ValueError("Inputs must be 3D tensors: (B, T, F).")
        if x_past_observed.size(0) != x_known_past.size(0) or x_past_observed.size(0) != x_known_future.size(0):
            raise ValueError("Batch size mismatch among inputs.")
        if x_past_observed.size(1) != x_known_past.size(1):
            raise ValueError("Past sequence length mismatch between observed and known past.")
        if x_past_observed.size(2) != self.n_observed_feat:
            raise ValueError(f"Observed feature dim mismatch: {x_past_observed.size(2)} != {self.n_observed_feat}")
        if x_known_past.size(2) != self.n_known_feat or x_known_future.size(2) != self.n_known_feat:
            raise ValueError("Known feature dim mismatch.")
        past_len = int(x_past_observed.size(1))
        fut_len = int(x_known_future.size(1))
        if past_len + fut_len > self.max_len:
            raise ValueError(
                f"past+future length ({past_len + fut_len}) exceeds max_len={self.max_len}."
            )
        if x_past_valid is not None:
            if x_past_valid.dim() != 2:
                raise ValueError("x_past_valid must be a 2D tensor: (B, L).")
            if x_past_valid.size(0) != x_past_observed.size(0) or x_past_valid.size(1) != past_len:
                raise ValueError("x_past_valid shape must match past sequence: (B, L).")
        if sector_id is not None and self.sector_embeds is None:
            raise ValueError("sector_id was provided but model has no sector embeddings.")
        if sector_id is not None and self.sector_embeds is not None:
            if sector_id.dim() == 1:
                sector_id = sector_id.unsqueeze(1)
            if sector_id.dim() != 2:
                raise ValueError("sector_id must be 2D tensor: (B, n_static_levels).")
            if sector_id.size(0) != x_past_observed.size(0):
                raise ValueError("sector_id batch size mismatch.")
            if sector_id.size(1) != len(self.sector_embeds):
                raise ValueError(
                    f"sector_id level mismatch: {sector_id.size(1)} != {len(self.sector_embeds)}"
                )

        bsz = x_past_observed.size(0)
        n_layers = self.enc_lstm.num_layers

        asset_id = asset_id.long().view(bsz)
        s = self.asset_embed(asset_id)  # (B, d_static)
        if sector_id is not None and self.sector_embeds is not None:
            sector_id = sector_id.long()
            s_sector = torch.zeros_like(s)
            for li, emb in enumerate(self.sector_embeds):
                s_sector = s_sector + emb(sector_id[:, li])
            s = s + s_sector
        s_ctx = self.static_ctx(s.unsqueeze(1))  # (B, 1, d_model)

        x_past = torch.cat([x_past_observed, x_known_past], dim=-1)
        enc_in, past_w = self.past_vsn(x_past, static_ctx=s_ctx)
        dec_in, fut_w = self.future_vsn(x_known_future, static_ctx=s_ctx)

        enc_in = enc_in + self.pos[:, :past_len, :]
        dec_in = dec_in + self.pos[:, past_len : past_len + fut_len, :]

        h0 = self.h0_proj(s_ctx.squeeze(1)).view(n_layers, bsz, self.d_model).contiguous()
        c0 = self.c0_proj(s_ctx.squeeze(1)).view(n_layers, bsz, self.d_model).contiguous()

        enc_out, (h_n, c_n) = self.enc_lstm(enc_in, (h0, c0))
        enc_out = self.enc_norm(self.enc_gate(enc_out) + enc_in)
        enc_out = self.enc_enrich(enc_out, ctx=s_ctx)

        dec_out, _ = self.dec_lstm(dec_in, (h_n, c_n))
        dec_out = self.dec_norm(self.dec_gate(dec_out) + dec_in)
        dec_out = self.dec_enrich(dec_out, ctx=s_ctx)

        key_padding_mask = None
        if x_past_valid is not None:
            # PyTorch convention: key_padding_mask=True means "ignore this key position".
            # We keep x_past_valid=True for valid timesteps and invert once here.
            key_padding_mask = ~x_past_valid.to(device=enc_out.device, dtype=torch.bool)

        attn_out, attn_w = self.attn(
            query=dec_out,
            key=enc_out,
            value=enc_out,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        attn_w = self._normalize_attention(attn_w, batch_size=bsz, tgt_len=fut_len, src_len=past_len)
        fused = self.attn_norm(self.attn_gate(attn_out) + dec_out)
        fused = self.post(fused, ctx=s_ctx)
        logits = self.head(fused)  # (B, H, C)

        if return_interpret:
            return TFTOutput(
                logits=logits,
                past_weights=past_w,
                future_weights=fut_w,
                attention=attn_w,
            )
        return TFTOutput(logits=logits)

    @staticmethod
    def _normalize_attention(
        attn_w: torch.Tensor, *, batch_size: int, tgt_len: int, src_len: int
    ) -> torch.Tensor:
        if attn_w.dim() == 3:
            if tuple(attn_w.shape) == (batch_size, tgt_len, src_len):
                return attn_w
            if tuple(attn_w.shape) == (tgt_len, batch_size, src_len):
                return attn_w.permute(1, 0, 2).contiguous()
        if attn_w.dim() == 4:
            if (
                int(attn_w.shape[0]) == int(batch_size)
                and int(attn_w.shape[2]) == int(tgt_len)
                and int(attn_w.shape[3]) == int(src_len)
            ):
                return attn_w.mean(dim=1)
            if (
                int(attn_w.shape[1]) == int(batch_size)
                and int(attn_w.shape[2]) == int(tgt_len)
                and int(attn_w.shape[3]) == int(src_len)
            ):
                return attn_w.permute(1, 0, 2, 3).mean(dim=1).contiguous()
        raise ValueError(f"Unexpected attention shape: {tuple(attn_w.shape)}")
