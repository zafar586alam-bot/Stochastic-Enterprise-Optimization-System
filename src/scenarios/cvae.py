"""Conditional Variational Autoencoder (CVAE) for deep learning scenario generation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.features.build_features import create_sequence_windows


class _CVAENet(nn.Module):
    def __init__(self, cond_dim: int, target_dim: int, latent_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(cond_dim + target_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, target_dim),
        )

    def encode(self, x: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(torch.cat([x, c], dim=-1))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * torch.clamp(logvar, -10.0, 10.0))
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([z, c], dim=-1))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, c)
        return recon, mu, logvar


class CVAEScenarioGenerator:
    """CVAE conditioned on recent historical context to generate correlated future demand scenarios."""

    def __init__(
        self,
        context_length: int = 28,
        latent_dim: int = 8,
        epochs: int = 40,
        batch_size: int = 32,
        lr: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self.context_length = context_length
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

    def fit_generate(
        self,
        history_df: pd.DataFrame,
        horizon: int,
        n_scenarios: int,
        point_forecast: np.ndarray | None = None,
    ) -> np.ndarray:
        """Train CVAE on historical windows and sample n_scenarios future trajectories."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        raw = history_df.values.astype(np.float32)
        mean = raw.mean(axis=0, keepdims=True)
        std = np.maximum(raw.std(axis=0, keepdims=True), 1.0)
        normed = (raw - mean) / std
        P = raw.shape[1]

        X_ctx, Y_fut = create_sequence_windows(normed, self.context_length, horizon)
        # Summarize context as [last 7 days mean, overall context mean, context std] -> 3*P
        ctx_summary = np.concatenate(
            [X_ctx[:, -7:, :].mean(axis=1), X_ctx.mean(axis=1), X_ctx.std(axis=1)],
            axis=1,
        ).astype(np.float32)
        y_flat = Y_fut.reshape(len(Y_fut), -1).astype(np.float32)

        cond_dim = ctx_summary.shape[1]
        target_dim = y_flat.shape[1]

        net = _CVAENet(cond_dim=cond_dim, target_dim=target_dim, latent_dim=self.latent_dim)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(y_flat), torch.from_numpy(ctx_summary)),
            batch_size=self.batch_size,
            shuffle=True,
        )

        net.train()
        for _ in range(self.epochs):
            for yb, cb in loader:
                opt.zero_grad()
                recon, mu, logvar = net(yb, cb)
                recon_loss = nn.functional.mse_loss(recon, yb)
                kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
                loss = recon_loss + 0.05 * kl_loss
                loss.backward()
                opt.step()

        net.eval()
        last_ctx = normed[-self.context_length :]
        last_summary = np.concatenate(
            [last_ctx[-7:, :].mean(axis=0), last_ctx.mean(axis=0), last_ctx.std(axis=0)],
            axis=0,
        ).astype(np.float32)

        with torch.no_grad():
            c_rep = torch.from_numpy(last_summary).unsqueeze(0).repeat(n_scenarios, 1)
            z = torch.randn(n_scenarios, self.latent_dim)
            gen_flat = net.decode(z, c_rep).numpy()

        gen_norm = gen_flat.reshape(n_scenarios, horizon, P)
        scenarios = np.maximum(0.0, gen_norm * std[None, :, :] + mean[None, :, :])

        # Optionally recenter mean to external forecast if provided while preserving CVAE covariance/spread
        if point_forecast is not None:
            cvae_mean = np.mean(scenarios, axis=0, keepdims=True)
            scenarios = np.maximum(0.0, scenarios - cvae_mean + point_forecast[None, :, :])
        return scenarios
