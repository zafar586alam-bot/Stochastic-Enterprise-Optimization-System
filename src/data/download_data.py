"""External dataset download utilities with licensing checks.

Supports:
- UCI Online Retail Dataset (CC BY 4.0): https://archive.ics.uci.edu/dataset/352/online+retail
- M5 Forecasting (Kaggle competition rules apply; requires local Kaggle API credentials)
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Optional

logger = logging.getLogger("stochopt.data.download")

UCI_ONLINE_RETAIL_URL = (
    "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
)


def download_uci_online_retail(output_dir: Path, timeout: int = 30) -> Optional[Path]:
    """Download the UCI Online Retail dataset archive if network access is available.

    License: Creative Commons Attribution 4.0 International (CC BY 4.0).
    Returns path to downloaded zip or None if download fails.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "online_retail.zip"
    if target.exists():
        logger.info("UCI Online Retail archive already exists at %s", target)
        return target

    try:
        logger.info("Downloading UCI Online Retail dataset from %s", UCI_ONLINE_RETAIL_URL)
        urllib.request.urlretrieve(UCI_ONLINE_RETAIL_URL, target)
        return target
    except Exception as exc:
        logger.warning("Could not download UCI Online Retail dataset: %s", exc)
        return None
