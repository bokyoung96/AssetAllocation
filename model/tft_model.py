from dataclasses import dataclass

import torch
from torch import nn


def resolve_torch_device(requested: str = "auto") -> torch.device:
    key = str(requested).strip().lower()
    if key == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if key == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("requested mps device is not available")
    return torch.device(key)


class GLU(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc = nn.Linear(dim, dim * 2)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        value, gate = self.fc(values).chunk(2, dim=-1)
        return value * torch.sigmoid(gate)


class GRN(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.dropout = nn.Dropout(dropout)
        self.glu = GLU(d_out)
        self.norm = nn.LayerNorm(d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        residual = self.skip(values)
        hidden = self.fc1(values)
        hidden = self.elu(hidden)
        hidden = self.fc2(hidden)
        hidden = self.dropout(hidden)
        hidden = self.glu(hidden)
        return self.norm(hidden + residual)


class VariableSelectionNetwork(nn.Module):
    def __init__(self, n_features: int, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.n_features = int(n_features)
        self.weight_grn = GRN(self.n_features, d_ff, self.n_features, dropout)
        self.var_grns = nn.ModuleList([GRN(1, d_ff, d_model, dropout) for _ in range(self.n_features)])
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = self.softmax(self.weight_grn(values))
        transformed = []
        for idx in range(self.n_features):
            transformed.append(self.var_grns[idx](values[..., idx : idx + 1]))
        stacked = torch.stack(transformed, dim=2)
        selected = (stacked * weights.unsqueeze(-1)).sum(dim=2)
        return selected, weights


@dataclass(frozen=True, slots=True)
class TFTRegressionConfig:
    observed_size: int
    known_size: int
    horizon: int = 20
    d_model: int = 32
    nhead: int = 4
    n_layers: int = 1
    d_ff: int = 64
    dropout: float = 0.15


@dataclass(frozen=True, slots=True)
class TFTRegressionOutput:
    prediction: torch.Tensor
    past_weights: torch.Tensor
    future_weights: torch.Tensor
    attention: torch.Tensor


class TFTRegressor(nn.Module):
    def __init__(self, config: TFTRegressionConfig):
        super().__init__()
        if config.d_model % config.nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        if config.observed_size <= 0 or config.known_size <= 0:
            raise ValueError("observed_size and known_size must be positive")

        self.config = config
        past_features = int(config.observed_size + config.known_size)
        self.past_vsn = VariableSelectionNetwork(past_features, config.d_model, config.d_ff, config.dropout)
        self.future_vsn = VariableSelectionNetwork(config.known_size, config.d_model, config.d_ff, config.dropout)
        self.encoder = nn.LSTM(
            input_size=config.d_model,
            hidden_size=config.d_model,
            num_layers=config.n_layers,
            batch_first=True,
            dropout=config.dropout if config.n_layers > 1 else 0.0,
        )
        self.decoder = nn.LSTM(
            input_size=config.d_model,
            hidden_size=config.d_model,
            num_layers=config.n_layers,
            batch_first=True,
            dropout=config.dropout if config.n_layers > 1 else 0.0,
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.nhead,
            dropout=config.dropout,
            batch_first=True,
        )
        self.post = GRN(config.d_model, config.d_ff, config.d_model, config.dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(
        self,
        *,
        observed: torch.Tensor,
        known_past: torch.Tensor,
        known_future: torch.Tensor,
    ) -> TFTRegressionOutput:
        if observed.dim() != 3 or known_past.dim() != 3 or known_future.dim() != 3:
            raise ValueError("TFT inputs must be 3D tensors")
        if observed.shape[:2] != known_past.shape[:2]:
            raise ValueError("observed and known_past must share batch and lookback dimensions")
        if known_future.shape[1] != self.config.horizon:
            raise ValueError("known_future length must equal config.horizon")

        past_values = torch.cat([observed, known_past], dim=-1)
        encoded_input, past_weights = self.past_vsn(past_values)
        decoded_input, future_weights = self.future_vsn(known_future)
        encoded, state = self.encoder(encoded_input)
        decoded, _ = self.decoder(decoded_input, state)
        attended, attention = self.attention(
            query=decoded,
            key=encoded,
            value=encoded,
            need_weights=True,
            average_attn_weights=True,
        )
        fused = self.post(attended + decoded)
        prediction = self.head(fused[:, -1, :]).squeeze(-1)
        return TFTRegressionOutput(
            prediction=prediction,
            past_weights=past_weights,
            future_weights=future_weights,
            attention=attention,
        )
