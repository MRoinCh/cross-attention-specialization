"""Shared utilities for saving/loading simulation results and linear algebra helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def save_experiment(
    name: str,
    arrays: dict[str, np.ndarray],
    config: dict[str, Any],
    raw_dir: str | Path = "results/raw",
) -> Path:
    """Save NumPy arrays to compressed .npz and metadata to a sidecar JSON file."""
    out_dir = Path(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = out_dir / f"{name}.npz"
    cfg_path = out_dir / f"{name}_config.json"

    np.savez_compressed(npz_path, **arrays)
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"[saved] {npz_path} (+ {cfg_path.name})")
    return npz_path


def load_experiment(
    name: str,
    raw_dir: str | Path = "results/raw",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load compressed .npz arrays and sidecar JSON configuration."""
    out_dir = Path(raw_dir)
    npz_path = out_dir / f"{name}.npz"
    cfg_path = out_dir / f"{name}_config.json"

    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}

    config: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            config = json.load(f)

    return arrays, config


def psd_sqrt(mat: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Symmetric positive semi-definite matrix square root U diag(sqrt(max(lam, eps))) U^T.

    Runs eigh on CPU (LAPACK) for small matrices to avoid cuSOLVER convergence issues
    on degenerate/low-rank matrices.
    """
    mat_sym = 0.5 * (mat + mat.T)
    if not torch.isfinite(mat_sym).all():
        raise ValueError("Non-finite values detected in covariance matrix before psd_sqrt.")
    mat_cpu = mat_sym.detach().cpu()
    eigvals, eigvecs = torch.linalg.eigh(mat_cpu)
    eigvals_clamped = torch.clamp(eigvals, min=eps)
    res = (eigvecs * torch.sqrt(eigvals_clamped).unsqueeze(0)) @ eigvecs.T
    return res.to(device=mat.device, dtype=mat.dtype)