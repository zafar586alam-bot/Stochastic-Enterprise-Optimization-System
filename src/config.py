"""Central configuration and reproducibility management for the Stochastic Enterprise Optimization System."""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml


def get_project_root() -> Path:
    """Return the root directory of the project."""
    return Path(__file__).resolve().parent.parent


@dataclass
class PathsConfig:
    """Project directory paths resolved dynamically from project root."""

    root: Path = field(default_factory=get_project_root)

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def synthetic_data_dir(self) -> Path:
        return self.data_dir / "synthetic"

    @property
    def external_data_dir(self) -> Path:
        return self.data_dir / "external"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def tables_dir(self) -> Path:
        return self.reports_dir / "tables"

    @property
    def experiment_results_dir(self) -> Path:
        return self.reports_dir / "experiment_results"

    def ensure_dirs(self) -> None:
        """Create all required project directories if they do not exist."""
        for d in [
            self.raw_data_dir,
            self.processed_data_dir,
            self.synthetic_data_dir,
            self.external_data_dir,
            self.models_dir,
            self.figures_dir,
            self.tables_dir,
            self.experiment_results_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)


@dataclass
class EnterpriseConfig:
    """Enterprise supply-chain & resource optimization problem dimensions and parameters."""

    n_products: int = 5
    n_warehouses: int = 3
    n_suppliers: int = 4
    n_markets: int = 4
    n_history_days: int = 365
    horizon_days: int = 14
    total_budget: float = 180000.0
    service_level_target: float = 0.95
    emergency_cost_multiplier: float = 1.65
    disposal_cost_fraction: float = 0.20


@dataclass
class ForecastingConfig:
    """Configuration for classical, ML, and deep learning forecasting models."""

    context_length: int = 28
    forecast_horizon: int = 14
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    quantiles: List[float] = field(default_factory=lambda: [0.05, 0.25, 0.50, 0.75, 0.95])
    dl_epochs: int = 35
    dl_batch_size: int = 32
    dl_lr: float = 1e-3
    dl_hidden_size: int = 48
    ensemble_size: int = 5


@dataclass
class ScenarioConfig:
    """Configuration for Monte Carlo and CVAE scenario generation."""

    default_n_scenarios: int = 200
    benchmark_scenario_counts: List[int] = field(default_factory=lambda: [50, 100, 250, 500])
    disruption_prob: float = 0.10
    spike_prob: float = 0.08
    spike_multiplier: float = 1.55
    cvae_latent_dim: int = 8
    cvae_epochs: int = 40


@dataclass
class OptimizationConfig:
    """Configuration for deterministic, stochastic, CVaR, chance-constrained, and robust models."""

    cvar_alpha: float = 0.95
    cvar_lambda: float = 0.50
    chance_epsilon: float = 0.05
    robust_gamma: float = 1.5
    dro_radius: float = 0.15
    solver_name: str = "highs"
    time_limit_seconds: float = 60.0


@dataclass
class SystemConfig:
    """Top-level system configuration."""

    seed: int = 42
    log_level: str = "INFO"
    paths: PathsConfig = field(default_factory=PathsConfig)
    enterprise: EnterpriseConfig = field(default_factory=EnterpriseConfig)
    forecasting: ForecastingConfig = field(default_factory=ForecastingConfig)
    scenarios: ScenarioConfig = field(default_factory=ScenarioConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure structured logging for the system."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("stochopt")


def load_config(config_path: Optional[Path] = None) -> SystemConfig:
    """Load SystemConfig from a YAML file, falling back to defaults."""
    cfg = SystemConfig()
    if config_path is None:
        default_yaml = cfg.paths.root / "configs" / "default.yaml"
        if default_yaml.exists():
            config_path = default_yaml

    if config_path is not None and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            raw: Dict[str, Any] = yaml.safe_load(f) or {}

        cfg.seed = int(raw.get("seed", cfg.seed))
        cfg.log_level = str(raw.get("log_level", cfg.log_level))

        for section_name, section_obj in [
            ("enterprise", cfg.enterprise),
            ("forecasting", cfg.forecasting),
            ("scenarios", cfg.scenarios),
            ("optimization", cfg.optimization),
        ]:
            if section_name in raw and isinstance(raw[section_name], dict):
                for k, v in raw[section_name].items():
                    if hasattr(section_obj, k):
                        setattr(section_obj, k, v)

    cfg.paths.ensure_dirs()
    set_global_seed(cfg.seed)
    return cfg
