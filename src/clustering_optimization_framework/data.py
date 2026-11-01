"""Data loading and light cleaning utilities."""

from pathlib import Path
from typing import Mapping

import pandas as pd


def load_excel_dataset(path: str | Path, **read_excel_kwargs) -> pd.DataFrame:
    """Load an Excel dataset into a DataFrame."""
    return pd.read_excel(Path(path), **read_excel_kwargs)


def load_csv_dataset(path: str | Path, **read_csv_kwargs) -> pd.DataFrame:
    """Load a CSV dataset into a DataFrame."""
    return pd.read_csv(Path(path), **read_csv_kwargs)


def rename_columns(df: pd.DataFrame, mapping: Mapping[str, str]) -> pd.DataFrame:
    """Return a copy of *df* with selected columns renamed."""
    return df.rename(columns=dict(mapping)).copy()


def standardize_columns(df: pd.DataFrame, aliases: Mapping[str, str]) -> pd.DataFrame:
    """Rename known column aliases to canonical names, keeping existing canonical columns."""
    mapping = {
        alias: canonical
        for alias, canonical in aliases.items()
        if alias in df.columns and canonical not in df.columns
    }
    return rename_columns(df, mapping)


def save_dataframe(df: pd.DataFrame, path: str | Path, index: bool = False) -> Path:
    """Save a DataFrame as CSV or Excel based on the file suffix."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix.lower() in {".xlsx", ".xls"}:
        df.to_excel(output_path, index=index)
    else:
        df.to_csv(output_path, index=index)

    return output_path
