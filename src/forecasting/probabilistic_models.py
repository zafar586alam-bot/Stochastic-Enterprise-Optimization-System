"""Probabilistic forecasting: Multi-Quantile Neural Net (aleatoric) & Deep Ensembles (epistemic + aleatoric)."""

from __future__ import annotations

import time
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.features.build_features import create_sequence_windows
from src.forecasting.base import ForecastResult
from src.forecasting.dl_models import GRUForecaster


class _QuantileGRUNet(nn.Module):
    def __init__(self, n_features: int, hidden_size: int, horizon: int, n_quantiles: int) -> None:
        super().__init__()
        self.horizon = horizon
        self.n_features = n_features
        self.n_quantiles = n_quantiles
        self.gru = nn.GRU(n_features, hidden_size, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, horizon * n_features * n_quantiles),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        pred = self.head(out[:, -1, :])
        return pred.view(-1, self.horizon, self.n_features, self.n_quantiles)


def _pinball_loss(preds: torch.Tensor, target: torch.Tensor, quantiles: List[float]) -> torch.Tensor:
    losses = []
    for i, q in enumerate(quantiles):
        err = target - preds[..., i]
        losses.append(torch.maximum(q * err, (q - 1.0) * err))
    return torch.mean(torch.stack(losses, dim=-1))


class QuantileGRUForecaster:
    """Multi-quantile GRU trained directly with Pinball loss to capture aleatoric uncertainty."""

    def __init__(
        self,
        quantiles: List[float] | None = None,
        context_length: int = 28,
        hidden_size: int = 48,
        epochs: int = 40,
        batch_size: int = 32,
        lr: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self.name = "QuantileGRU"
        self.quantiles = sorted(quantiles or [0.05, 0.25, 0.50, 0.75, 0.95])
        self.context_length = context_length
        self.hidden_size = hidden_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

    def fit_predict(self, train_df: pd.DataFrame, horizon: int) -> ForecastResult:
        t0 = time.perf_counter()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        raw = train_df.values.astype(np.float32)
        mean = raw.mean(axis=0, keepdims=True)
        std = np.maximum(raw.std(axis=0, keepdims=True), 1.0)
        normed = (raw - mean) / std

        X_np, Y_np = create_sequence_windows(normed, self.context_length, horizon)
        loader = DataLoader(TensorDataset(torch.from_numpy(X_np), torch.from_numpy(Y_np)), batch_size=self.batch_size, shuffle=True)

        net = _QuantileGRUNet(raw.shape[1], self.hidden_size, horizon, len(self.quantiles))
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        net.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                opt.zero_grad()
                pred = net(xb)
                loss = _pinball_loss(pred, yb, self.quantiles)
                loss.backward()
                opt.step()

        net.eval()
        with torch.no_grad():
            last_ctx = torch.from_numpy(normed[-self.context_length :]).unsqueeze(0)
            q_norm = net(last_ctx).squeeze(0).numpy()  # (horizon, n_features, n_quantiles)

        q_dict = {}
        for i, q in enumerate(self.quantiles):
            q_dict[q] = np.maximum(0.0, q_norm[:, :, i] * std + mean)
        # Enforce non-crossing quantiles via sorting across quantile axis
        stacked = np.sort(np.stack([q_dict[q] for q in self.quantiles], axis=-1), axis=-1)
        for i, q in enumerate(self.quantiles):
            q_dict[q] = stacked[:, :, i]

        median = q_dict.get(0.50, stacked[:, :, len(self.quantiles) // 2])
        lower = q_dict[min(self.quantiles)]
        upper = q_dict[max(self.quantiles)]
        aleatoric_std = np.maximum((upper - lower) / (2.0 * 1.64485), 1.0)

        return ForecastResult(
            model_name=self.name,
            point_forecast=median,
            lower_bound=lower,
            upper_bound=upper,
            quantile_forecasts=q_dict,
            aleatoric_std=aleatoric_std,
            train_time_sec=time.perf_counter() - t0,
        )


class DeepEnsembleForecaster:
    """Deep Ensemble of GRU models separating epistemic (model disagreement) and aleatoric uncertainty."""

    def __init__(
        self,
        n_members: int = 5,
        context_length: int = 28,
        hidden_size: int = 48,
        epochs: int = 30,
        seed: int = 42,
    ) -> None:
        self.name = "DeepEnsemble"
        self.n_members = n_members
        self.context_length = context_length
        self.hidden_size = hidden_size
        self.epochs = epochs
        self.seed = seed

    def fit_predict(self, train_df: pd.DataFrame, horizon: int) -> ForecastResult:
        t0 = time.perf_counter()
        member_points = []
        member_aleatoric = []
        for m in range(self.n_members):
            model = GRUForecaster(
                context_length=self.context_length,
                hidden_size=self.hidden_size,
                epochs=self.epochs,
                seed=self.seed + m * 101,
            )
            res = model.fit_predict(train_df, horizon)
            member_points.append(res.point_forecast)
            if res.aleatoric_std is not None:
                member_aleatoric.append(res.aleatoric_std)

        pts = np.stack(member_points, axis=0)
        mean_fc = np.mean(pts, axis=0)
        epistemic_std = np.std(pts, axis=0)
        aleatoric_std = np.mean(np.stack(member_aleatoric, axis=0), axis=0) if member_aleatoric else np.ones_like(mean_fc)
        total_std = np.sqrt(epistemic_std ** 2 + aleatoric_std ** 2)

        z_map = {0.05: -1.64485, 0.25: -0.67449, 0.50: 0.0, 0.75: 0.67449, 0.95: 1.64485}
        quants = {q: np.maximum(0.0, mean_fc + z * total_std) for q, z in z_map.items()}
        return ForecastResult(
            model_name=self.name,
            point_forecast=mean_fc,
            lower_bound=quants[0.05],
            upper_bound=quants[0.95],
            quantile_forecasts=quants,
            epistemic_std=epistemic_std,
            aleatoric_std=aleatoric_std,
            train_time_sec=time.perf_counter() - t0,
        )
