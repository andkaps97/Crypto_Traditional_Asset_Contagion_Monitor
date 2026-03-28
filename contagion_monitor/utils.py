from __future__ import annotations

from pathlib import Path
import json
from typing import Any

import numpy as np
import pandas as pd


def ensure_directory(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def to_serializable(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(v) for v in value]
    return value


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(to_serializable(payload), handle, indent=2, ensure_ascii=False)


def stable_corr(matrix: np.ndarray, jitter: float = 1e-10) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    matrix = (matrix + matrix.T) / 2.0
    diag = np.sqrt(np.clip(np.diag(matrix), jitter, None))
    denom = np.outer(diag, diag)
    corr = matrix / denom
    corr = np.clip(corr, -0.999999, 0.999999)
    np.fill_diagonal(corr, 1.0)
    return corr


def nearest_psd(matrix: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    matrix = (matrix + matrix.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(matrix)
    eigvals = np.clip(eigvals, epsilon, None)
    repaired = eigvecs @ np.diag(eigvals) @ eigvecs.T
    repaired = (repaired + repaired.T) / 2.0
    return repaired
