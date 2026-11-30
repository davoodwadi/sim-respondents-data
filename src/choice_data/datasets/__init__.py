"""Dataset registry mapping canonical dataset keys to their builder modules."""

from __future__ import annotations

from collections.abc import Callable
import importlib
from pathlib import Path
from types import ModuleType

import pandas as pd

DATASET_KEYS: tuple[str, ...] = (
    "wu2025",
    "berke2023",
    "kriner2026",
    "forsythe2023",
    "grummon2025",
    "covid",
    "kantorowicz2026",
    "magistro2025",
    "kreps2021",
)


def get_dataset_module(dataset_key: str) -> ModuleType:
    """Import and return the builder module for a canonical dataset key."""
    if dataset_key not in DATASET_KEYS:
        raise KeyError(f"Unknown dataset key {dataset_key!r}; expected one of {DATASET_KEYS}")
    return importlib.import_module(f"choice_data.datasets.{dataset_key}.build")


def build_dataset_dataframe(
    dataset_key: str,
    raw_dir: Path | str,
    *,
    verify_raw: bool = True,
) -> pd.DataFrame:
    """Build and return the standardized long-format DataFrame for one dataset."""
    module = get_dataset_module(dataset_key)
    builder: Callable[..., pd.DataFrame] = module.build_dataframe
    return builder(raw_dir, verify_raw=verify_raw)


def build_dataset_parquet(
    dataset_key: str,
    raw_dir: Path | str,
    out_dir: Path | str,
    *,
    verify_raw: bool = True,
) -> Path:
    """Build, validate, and write the standardized Parquet table for one dataset."""
    module = get_dataset_module(dataset_key)
    builder: Callable[..., Path] = module.build_parquet
    return builder(raw_dir, out_dir, verify_raw=verify_raw)

