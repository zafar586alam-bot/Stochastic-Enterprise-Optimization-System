"""Deep learning sequence forecasting models (LSTM, GRU, Transformer) in PyTorch (CPU-compatible)."""

from __future__ import annotations

import math
import time
from typing import Literal

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.features.build_features import create_sequence_windows
from src.forecasting.base import ForecastResult


class _RecurrentNet(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden_size: int,
        horizon: int,
        cell_type: Literal["lstm", "gru"] = "lstm",
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.n_features = n_features
        rnn_cls = nn.LSTM if cell_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(n_features, hidden_size, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, horizon * n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        last = out[:, -1, :]
        pred = self.head(last)
        return pred.view(-1, self.horizon, self.n_features)


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class _TransformerNet(nn.Module):
    def __init__(self, n_features: int, d_model: int, horizon: int, nhead: int = 4) -> None:
        super().__init__()
        self.horizon = horizon
        self.n_features = n_features
        self.proj = nn.Linear(n_features, d_model)
        self.pos = _PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, horizon * n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pos(self.proj(x))
        z = self.encoder(z)
        pred = self.head(z[:, -1, :])
        return pred.view(-1, self.horizon, self.n_features)


class _BaseDLForecaster:
    def __init__(
        self,
        model_name: str,
        context_length: int = 28,
        hidden_size: int = 48,
        epochs: int = 35,
        batch_size: int = 32,
        lr: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self.name = model_name
        self.context_length = context_length
        self.hidden_size = hidden_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

    def _build_net(self, n_features: int, horizon: int) -> nn.Module:
        raise NotImplementedError

    def fit_predict(self, train_df: pd.DataFrame, horizon: int) -> ForecastResult:
        t0 = time.perf_counter()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        raw = train_df.values.astype(np.float32)
        mean = raw.mean(axis=0, keepdims=True)
        std = np.maximum(raw.std(axis=0, keepdims=True), 1.0)
        normed = (raw - mean) / std

        X_np, Y_np = create_sequence_windows(normed, self.context_length, horizon)
        dataset = TensorDataset(torch.from_numpy(X_np), torch.from_numpy(Y_np))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        net = self._build_net(raw.shape[1], horizon)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        net.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                opt.zero_grad()
                pred = net(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()

        net.eval()
        with torch.no_grad():
            train_pred_norm = net(torch.from_numpy(X_np)).numpy()
            resid_std = np.maximum(np.std((Y_np - train_pred_norm) * std, axis=0), 1.0)
            last_ctx = torch.from_numpy(normed[-self.context_length :]).unsqueeze(0)
            fc_norm = net(last_ctx).squeeze(0).numpy()

        fc = np.maximum(0.0, fc_norm * std + mean)
        z_map = {0.05: -1.64485, 0.25: -0.67449, 0.50: 0.0, 0.75: 0.67449, 0.95: 1.64485}
        quants = {q: np.maximum(0.0, fc + z * resid_std) for q, z in z_map.items()}
        return ForecastResult(
            model_name=self.name,
            point_forecast=fc,
            lower_bound=quants[0.05],
            upper_bound=quants[0.95],
            quantile_forecasts=quants,
            aleatoric_std=resid_std,
            train_time_sec=time.perf_counter() - t0,
        )


class LSTMForecaster(_BaseDLForecaster):
    def __init__(self, **kwargs) -> None:
        super().__init__("LSTM", **kwargs)

    def _build_net(self, n_features: int, horizon: int) -> nn.Module:
        return _RecurrentNet(n_features, self.hidden_size, horizon, cell_type="lstm")


class GRUForecaster(_BaseDLForecaster):
    def __init__(self, **kwargs) -> None:
        super().__init__("GRU", **kwargs)

    def _build_net(self, n_features: int, horizon: int) -> nn.Module:
        return _RecurrentNet(n_features, self.hidden_size, horizon, cell_type="gru")


class TransformerForecaster(_BaseDLForecaster):
    def __init__(self, **kwargs) -> None:
        super().__init__("Transformer", **kwargs)

    def _build_net(self, n_features: int, horizon: int) -> nn.Module:
        d_model = max(32, (self.hidden_size // 4) * 4)
        return _TransformerNet(n_features, d_model, horizon, nhead=4)
