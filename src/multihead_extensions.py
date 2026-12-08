"""Online ODE solvers, GPU-accelerated finite-d experiments, and phase-transition scans
for Sections 6 and 7:
  - General closed online ODEs (hierarchical teacher norms, fixed or trainable a_h, optional O(eta) diffusion)
  - Finite-d online SGD cross-validation for two-timescale (kappa_a) winner-take-all dynamics
  - Incommensurable frustration vs pruning (H=3, K=2)
  - Hierarchical saddle-to-saddle cascade (K=4)
  - Pruning-splitting staircase (lambda = rho_a / rho_0) and large-m continuous transition (lambda_tilde_c = 1)
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.multihead_basis import _resolve_device
from src.utils import psd_sqrt, save_experiment
from src.replicas import _ensure_pythonpath

DTYPE = torch.float64


# ---------------------------------------------------------------------------
# General closed online ODEs (Section 6 cascade & Section 7.2 two-timescale)
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_online_odes_general(
    H: int,
    K: int,
    m0: np.ndarray,
    C0: np.ndarray,
    a0: np.ndarray,
    norms: list[float] | np.ndarray | None = None,
    beta: float = 2.5,
    L: int = 3,
    rho0: float = 0.0,
    rho_a: float = 0.0,
    trainable_a: bool = False,
    kappa_a: float = 1.0,
    eta_w: float = 0.0,
    dtau: float = 0.05,
    n_steps: int = 400,
    M_mc: int = 40_000,
    seed: int = 0,
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Integrate closed online ODEs in gradient-flow time tau = eta_w * t via RK4 on GPU.

    Supports:
      - Arbitrary teacher norms w_k* = nu_k * u_k* (m_{hk} = w_h^T u_k* / d)
      - Fixed or trainable output weights a_h(tau) with timescale ratio kappa_a = d * eta_a / eta_w
      - Optional O(eta_w) SGD diffusion term in dC/dtau when eta_w > 0
    """
    dev = _resolve_device(device)
    nu = torch.ones((K,), dtype=DTYPE, device=dev) if norms is None else torch.as_tensor(norms, dtype=DTYPE, device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed)

    # Fixed Common Random Numbers for smooth RK4 integration
    xi_star = torch.randn((M_mc, K, L), generator=gen, dtype=DTYPE, device=dev)
    zeta = torch.randn((M_mc, H, L), generator=gen, dtype=DTYPE, device=dev)
    A_star_sum = torch.softmax(beta * xi_star * nu.view(1, K, 1), dim=-1).sum(dim=1)  # (M_mc, L)

    m_cur = torch.as_tensor(m0, dtype=DTYPE, device=dev).clone()  # (H, K)
    C_cur = torch.as_tensor(C0, dtype=DTYPE, device=dev).clone()  # (H, H)
    a_cur = torch.as_tensor(a0, dtype=DTYPE, device=dev).clone()  # (H,)

    def _rhs(m_mat: torch.Tensor, C_mat: torch.Tensor, a_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        S = C_mat - m_mat @ m_mat.T
        S = 0.5 * (S + S.T)
        S_sqrt = psd_sqrt(S, eps=1e-12)

        lam = torch.einsum("hk,mkl->mhl", m_mat, xi_star) + torch.einsum("hj,mjl->mhl", S_sqrt, zeta)
        A = torch.softmax(beta * lam, dim=-1)  # (M_mc, H, L)
        A_sum = (A * a_vec.view(1, H, 1)).sum(dim=1)  # (M_mc, L)
        dA = A_sum - A_star_sum  # (M_mc, L)
        E_g = 0.5 * dA.square().sum(dim=-1).mean().item()

        mean_dA = (A * dA.unsqueeze(1)).sum(dim=-1)  # (M_mc, H)
        Phi = A * (dA.unsqueeze(1) - mean_dA.unsqueeze(-1))  # (M_mc, H, L)

        # dm_{hk}/dtau = -rho0 * m_{hk} - beta * a_h * E[sum_l Phi_{h,l} xi*_{k,l}]
        cov_m = torch.einsum("mhl,mkl->hk", Phi, xi_star) / float(M_mc)
        dm = -rho0 * m_mat - beta * a_vec.unsqueeze(1) * cov_m

        # dC_{hh'}/dtau drift
        cov_c = torch.einsum("mhl,mil->hi", Phi, lam) / float(M_mc)
        drift_c = -beta * a_vec.unsqueeze(1) * cov_c
        dC = -2.0 * rho0 * C_mat + drift_c + drift_c.T

        if eta_w > 0.0:
            V = dA.square().sum(dim=-1)  # (M_mc,)
            # W_{hh',l} = 1 - A_{h,l} - A_{h',l} + sum_m A_{h,m} A_{h',m}
            AA_dot = torch.einsum("mhl,mil->mhi", A, A)  # (M_mc, H, H)
            A_sq_sum = torch.einsum("mhl,mil->mhi", A, A)  # sum_l A_{hl} A_{il}
            A2_A = torch.einsum("mhl,mil->mhi", A.square(), A)  # sum_l A_{hl}^2 A_{il}
            # sum_l A_{hl} A_{il} W_{hi,l} = A_sq_sum * (1 + AA_dot) - A2_A - A2_A^T
            term1 = (V.view(M_mc, 1, 1) * (A_sq_sum * (1.0 + AA_dot) - A2_A - A2_A.transpose(1, 2))).mean(dim=0)
            term2 = 2.0 * torch.einsum("mhl,mil->hi", Phi, Phi) / float(M_mc)
            dC = dC + (eta_w * (beta ** 2)) * torch.outer(a_vec, a_vec) * (term1 + term2)

        if trainable_a:
            da = -kappa_a * (rho_a * a_vec + mean_dA.mean(dim=0))
        else:
            da = torch.zeros_like(a_vec)

        return dm, dC, da, E_g

    taus = np.arange(n_steps + 1, dtype=np.float64) * dtau
    m_hist = np.zeros((n_steps + 1, H, K), dtype=np.float64)
    C_hist = np.zeros((n_steps + 1, H, H), dtype=np.float64)
    a_hist = np.zeros((n_steps + 1, H), dtype=np.float64)
    eg_hist = np.zeros((n_steps + 1,), dtype=np.float64)

    for step in range(n_steps + 1):
        m_hist[step] = m_cur.cpu().numpy()
        C_hist[step] = C_cur.cpu().numpy()
        a_hist[step] = a_cur.cpu().numpy()
        k1_m, k1_C, k1_a, eg = _rhs(m_cur, C_cur, a_cur)
        eg_hist[step] = eg
        if step == n_steps:
            break

        k2_m, k2_C, k2_a, _ = _rhs(m_cur + 0.5 * dtau * k1_m, C_cur + 0.5 * dtau * k1_C, a_cur + 0.5 * dtau * k1_a)
        k3_m, k3_C, k3_a, _ = _rhs(m_cur + 0.5 * dtau * k2_m, C_cur + 0.5 * dtau * k2_C, a_cur + 0.5 * dtau * k2_a)
        k4_m, k4_C, k4_a, _ = _rhs(m_cur + dtau * k3_m, C_cur + dtau * k3_C, a_cur + dtau * k3_a)

        m_cur = m_cur + (dtau / 6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m)
        C_cur = C_cur + (dtau / 6.0) * (k1_C + 2.0 * k2_C + 2.0 * k3_C + k4_C)
        C_cur = 0.5 * (C_cur + C_cur.T)
        a_cur = a_cur + (dtau / 6.0) * (k1_a + 2.0 * k2_a + 2.0 * k3_a + k4_a)

    return {
        "tau": taus,
        "m": m_hist,
        "C": C_hist,
        "a": a_hist,
        "E_g": eg_hist,
    }


@torch.no_grad()
def run_online_sgd_trainable_a(
    H: int = 4,
    K: int = 2,
    kappa_a: float = 1.0,
    params: dict[str, Any] | None = None,
    save_name: str | None = None,
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Finite-d online SGD with coupled two-timescale updates (eta_a = kappa_a * eta_w / d)
    cross-validated against closed online ODEs (Section 7.2).
    """
    cfg = {
        "H": H, "K": K, "kappa_a": kappa_a, "d": 1000, "L": 3, "beta": 2.5,
        "rho0": 0.02, "rho_a": 0.02, "eta_w": 0.25, "tau_max": 25.0,
        "sigma0": 0.15, "a0": float(K) / float(H), "n_seeds": 8,
        "log_every": 100, "N_test": 3000, "device": "cuda", "seed": 42,
    }
    if params:
        cfg.update(params)

    t0 = time.perf_counter()
    dev = _resolve_device(str(cfg["device"]))
    d, L = int(cfg["d"]), int(cfg["L"])
    beta, rho0, rho_a = float(cfg["beta"]), float(cfg["rho0"]), float(cfg["rho_a"])
    eta_w = float(cfg["eta_w"])
    eta_a = float(cfg["kappa_a"]) * eta_w / float(d)
    n_steps = int(round(float(cfg["tau_max"]) * d / eta_w))
    log_every = int(cfg["log_every"])
    n_log = n_steps // log_every + 1
    n_seeds = int(cfg["n_seeds"])
    inv_sqrt_d = 1.0 / math.sqrt(d)

    gen = torch.Generator(device=dev).manual_seed(int(cfg["seed"]))
    # Orthonormal teacher shared across batch (independent data per seed)
    raw = torch.randn((d, K), generator=gen, dtype=DTYPE, device=dev)
    Q_w, _ = torch.linalg.qr(raw, mode="reduced")
    W_star = Q_w * math.sqrt(d)  # (d, K)

    X_te = torch.randn((int(cfg["N_test"]), L, d), generator=gen, dtype=DTYPE, device=dev)
    A_star_te = torch.softmax(beta * torch.matmul(X_te, W_star) * inv_sqrt_d, dim=1).sum(dim=-1)  # (N_test, L)

    # Batch all seeds in parallel: W (S, d, H), a (S, H)
    W = float(cfg["sigma0"]) * torch.randn((n_seeds, d, H), generator=gen, dtype=DTYPE, device=dev)
    a_vec = torch.full((n_seeds, H), float(cfg["a0"]), dtype=DTYPE, device=dev)

    m_hist = np.zeros((n_seeds, n_log, H, K), dtype=np.float64)
    a_hist = np.zeros((n_seeds, n_log, H), dtype=np.float64)
    eg_hist = np.zeros((n_seeds, n_log), dtype=np.float64)

    for step in range(n_steps + 1):
        if step % log_every == 0:
            idx = step // log_every
            m_hist[:, idx] = (torch.einsum("sdh,dk->shk", W, W_star) / float(d)).cpu().numpy()
            a_hist[:, idx] = a_vec.cpu().numpy()
            # Generalization error per seed
            for s in range(n_seeds):
                A_te = torch.softmax(beta * torch.matmul(X_te, W[s]) * inv_sqrt_d, dim=1)
                A_sum = (A_te * a_vec[s].view(1, 1, H)).sum(dim=-1)
                eg_hist[s, idx] = 0.5 * (A_sum - A_star_te).square().sum(dim=-1).mean().item()
        if step == n_steps:
            break

        # Fresh online sample per seed: X (S, L, d), v (S, L)
        X = torch.randn((n_seeds, L, d), generator=gen, dtype=DTYPE, device=dev)
        v = torch.randn((n_seeds, L), generator=gen, dtype=DTYPE, device=dev)

        lam_s = torch.einsum("sld,dk->slk", X, W_star) * inv_sqrt_d
        y_star = (torch.softmax(beta * lam_s, dim=1).sum(dim=-1) * v).sum(dim=-1)  # (S,)

        lam = torch.einsum("sld,sdh->slh", X, W) * inv_sqrt_d
        A = torch.softmax(beta * lam, dim=1)  # (S, L, H)
        z = (A * v.unsqueeze(-1)).sum(dim=1)  # (S, H)
        Delta = (z * a_vec).sum(dim=-1) - y_star  # (S,)

        g = beta * Delta.view(n_seeds, 1, 1) * a_vec.view(n_seeds, 1, H) * A * (v.unsqueeze(-1) - z.unsqueeze(1))
        grad_W = torch.einsum("slh,sld->sdh", g, X) * inv_sqrt_d + (rho0 / float(d)) * W
        grad_a = Delta.unsqueeze(-1) * z + rho_a * a_vec

        W = W - eta_w * grad_W
        a_vec = a_vec - eta_a * grad_a

    taus = np.arange(n_log, dtype=np.float64) * (log_every * eta_w / float(d))
    arrays = {"tau": taus, "m": m_hist, "a": a_hist, "E_g": eg_hist}
    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    print(f"[Online SGD H={H}, K={K}, kappa_a={cfg['kappa_a']:g}] done in {cfg['runtime_sec']:.1f}s | E_g(T)={eg_hist[:,-1].mean():.5f}")
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


# ---------------------------------------------------------------------------
# Section 6: Geometric frustration vs pruning (H=3, K=2) & Hierarchical cascade
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_incommensurable_study(
    params: dict[str, Any] | None = None,
    save_name: str = "ext_incommensurable_H3_K2",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Compare fixed weights (a_h = 2/3) vs trainable weights (a_h in R) for H = 3, K = 2."""
    cfg = {
        "K": 2, "H": 3, "d": 400, "alpha": 10.0, "L": 3, "beta": 2.5,
        "rho0": 0.05, "rho_a": 0.05, "dt": 0.05, "n_steps": 3000, "log_every": 20,
        "sigma0": 0.25, "n_seeds": 8, "N_test": 3000, "device": "cuda", "seed": 42,
    }
    if params:
        cfg.update(params)

    t0 = time.perf_counter()
    dev = _resolve_device(str(cfg["device"]))
    K, H, d, L = int(cfg["K"]), int(cfg["H"]), int(cfg["d"]), int(cfg["L"])
    N = int(round(float(cfg["alpha"]) * d))
    beta, rho0, rho_a = float(cfg["beta"]), float(cfg["rho0"]), float(cfg["rho_a"])
    dt, n_steps, log_every = float(cfg["dt"]), int(cfg["n_steps"]), int(cfg["log_every"])
    inv_sqrt_d = 1.0 / math.sqrt(d)
    n_seeds = int(cfg["n_seeds"])

    # Dense logging at early times (every step up to step 20, every 2 steps up to 60,
    # every 5 steps up to 150) + uniform grid up to n_steps
    early = np.concatenate([
        np.arange(0, min(21, n_steps + 1), 1),
        np.arange(22, min(61, n_steps + 1), 2),
        np.arange(65, min(151, n_steps + 1), 5),
        np.arange(0, n_steps + 1, log_every),
        np.array([n_steps]),
    ])
    log_steps = np.unique(early)
    step_to_idx = {int(st): idx for idx, st in enumerate(log_steps)}
    n_log = len(log_steps)

    arrays: dict[str, np.ndarray] = {"t": log_steps.astype(np.float64) * dt}
    
    for mode in ("fixed", "trainable"):
        ov_all = np.zeros((n_seeds, n_log, H, K), dtype=np.float64)
        a_all = np.zeros((n_seeds, n_log, H), dtype=np.float64)
        wnorm_all = np.zeros((n_seeds, n_log, H), dtype=np.float64)
        eg_all = np.zeros((n_seeds, n_log), dtype=np.float64)
        et_all = np.zeros((n_seeds, n_log), dtype=np.float64)

        for s in range(n_seeds):
            gen = torch.Generator(device=dev).manual_seed(int(cfg["seed"]) + s)
            raw = torch.randn((d, K), generator=gen, device=dev, dtype=DTYPE)
            Q_w, _ = torch.linalg.qr(raw, mode="reduced")
            W_star = Q_w * math.sqrt(d)

            X = torch.randn((N, L, d), generator=gen, device=dev, dtype=DTYPE)
            v = torch.randn((N, L), generator=gen, device=dev, dtype=DTYPE)
            lam_s = torch.matmul(X, W_star) * inv_sqrt_d
            y_star = (torch.softmax(beta * lam_s, dim=1).sum(dim=-1) * v).sum(dim=-1)

            X_te = torch.randn((int(cfg["N_test"]), L, d), generator=gen, device=dev, dtype=DTYPE)
            A_star_te = torch.softmax(beta * torch.matmul(X_te, W_star) * inv_sqrt_d, dim=1).sum(dim=-1)

            W = float(cfg["sigma0"]) * torch.randn((d, H), generator=gen, device=dev, dtype=DTYPE)
            a_vec = torch.full((H,), float(K) / float(H), device=dev, dtype=DTYPE)

            for step in range(n_steps + 1):
                lam = torch.matmul(X, W) * inv_sqrt_d
                A = torch.softmax(beta * lam, dim=1)
                z = (A * v.unsqueeze(-1)).sum(dim=1)
                Delta = (z * a_vec.unsqueeze(0)).sum(dim=-1) - y_star

                if step in step_to_idx:
                    idx = step_to_idx[step]
                    ov_all[s, idx] = ((W.T @ W_star) / float(d)).cpu().numpy()
                    a_all[s, idx] = a_vec.cpu().numpy()
                    wnorm_all[s, idx] = torch.sqrt((W ** 2).mean(dim=0)).cpu().numpy()
                    et_all[s, idx] = 0.5 * (Delta ** 2).mean().item()

                    A_te = torch.softmax(beta * torch.matmul(X_te, W) * inv_sqrt_d, dim=1)
                    A_sum_te = (A_te * a_vec.view(1, 1, H)).sum(dim=-1)
                    eg_all[s, idx] = 0.5 * ((A_sum_te - A_star_te) ** 2).sum(dim=-1).mean().item()

                if step == n_steps:
                    break

                g = beta * Delta.view(N, 1, 1) * a_vec.view(1, 1, H) * A * (v.unsqueeze(-1) - z.unsqueeze(1))
                grad_W = torch.einsum("nlh,nld->dh", g, X) * inv_sqrt_d + rho0 * W
                if mode == "trainable":
                    grad_a = (Delta.unsqueeze(-1) * z).sum(dim=0) / float(d) + rho_a * a_vec
                    a_vec = a_vec - dt * grad_a
                W = W - dt * grad_W

        arrays[f"{mode}_overlaps"] = ov_all
        arrays[f"{mode}_a"] = a_all
        arrays[f"{mode}_wnorm"] = wnorm_all
        arrays[f"{mode}_E_gen"] = eg_all
        arrays[f"{mode}_E_train"] = et_all
        print(
            f"[H=3, K=2 | {mode:9s}] E_g(T)={eg_all[:, -1].mean():.5f} +/- {eg_all[:, -1].std():.5f} | "
            f"sorted |a|(T)={np.sort(np.abs(a_all[:, -1]), axis=1).mean(0).round(3)}"
        )

    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


@torch.no_grad()
def run_hierarchical_cascade(
    params: dict[str, Any] | None = None,
    save_name: str = "ext_hierarchical_K4_cascade",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Sequential saddle-to-saddle specialization for K = 4 hierarchical teachers (GD + online ODE reference)."""
    cfg = {
        "K": 4, "H": 4, "norms": [1.0, 0.70, 0.45, 0.25],
        "d": 400, "alpha": 15.0, "L": 3, "beta": 2.5, "rho0": 0.005,
        "dt": 0.015, "n_steps": 8000, "log_every": 40, "sigma0": 1e-3,
        "n_seeds": 64, "N_test": 3000, "device": "cuda", "seed": 42,
    }
    if params:
        cfg.update(params)

    t0 = time.perf_counter()
    dev = _resolve_device(str(cfg["device"]))
    K, H, d, L = int(cfg["K"]), int(cfg["H"]), int(cfg["d"]), int(cfg["L"])
    norms = torch.tensor(cfg["norms"], device=dev, dtype=DTYPE)
    N = int(round(float(cfg["alpha"]) * d))
    beta, rho0 = float(cfg["beta"]), float(cfg["rho0"])
    dt, n_steps, log_every = float(cfg["dt"]), int(cfg["n_steps"]), int(cfg["log_every"])
    inv_sqrt_d = 1.0 / math.sqrt(d)
    n_seeds = int(cfg["n_seeds"])
    n_log = n_steps // log_every + 1

    proj_all = np.zeros((n_seeds, n_log, H, K), dtype=np.float64)
    best_cos_per_teacher = np.zeros((n_seeds, n_log, K), dtype=np.float64)
    eg_all = np.zeros((n_seeds, n_log), dtype=np.float64)
    et_all = np.zeros((n_seeds, n_log), dtype=np.float64)

    for s in range(n_seeds):
        gen = torch.Generator(device=dev).manual_seed(int(cfg["seed"]) + s)
        raw = torch.randn((d, K), generator=gen, device=dev, dtype=DTYPE)
        Q_w, _ = torch.linalg.qr(raw, mode="reduced")
        U_star = Q_w * math.sqrt(d)
        W_star = U_star * norms.unsqueeze(0)

        X = torch.randn((N, L, d), generator=gen, device=dev, dtype=DTYPE)
        v = torch.randn((N, L), generator=gen, device=dev, dtype=DTYPE)
        y_star = (torch.softmax(beta * torch.matmul(X, W_star) * inv_sqrt_d, dim=1).sum(dim=-1) * v).sum(dim=-1)

        X_te = torch.randn((int(cfg["N_test"]), L, d), generator=gen, device=dev, dtype=DTYPE)
        A_star_te = torch.softmax(beta * torch.matmul(X_te, W_star) * inv_sqrt_d, dim=1).sum(dim=-1)

        W = float(cfg["sigma0"]) * torch.randn((d, H), generator=gen, device=dev, dtype=DTYPE)

        for step in range(n_steps + 1):
            lam = torch.matmul(X, W) * inv_sqrt_d
            A = torch.softmax(beta * lam, dim=1)
            z = (A * v.unsqueeze(-1)).sum(dim=1)
            Delta = z.sum(dim=-1) - y_star

            if step % log_every == 0:
                idx = step // log_every
                M_unit = ((W.T @ U_star) / float(d)).cpu().numpy()
                proj_all[s, idx] = M_unit
                w_norms = torch.sqrt((W ** 2).mean(dim=0)).clamp(min=1e-12).cpu().numpy()
                cos_mat = M_unit / w_norms[:, None]
                best_cos_per_teacher[s, idx] = cos_mat.max(axis=0)
                et_all[s, idx] = 0.5 * (Delta ** 2).mean().item()

                A_sum_te = torch.softmax(beta * torch.matmul(X_te, W) * inv_sqrt_d, dim=1).sum(dim=-1)
                eg_all[s, idx] = 0.5 * ((A_sum_te - A_star_te) ** 2).sum(dim=-1).mean().item()

            if step == n_steps:
                break

            g = beta * Delta.view(N, 1, 1) * A * (v.unsqueeze(-1) - z.unsqueeze(1))
            grad_W = torch.einsum("nlh,nld->dh", g, X) * inv_sqrt_d + rho0 * W
            W = W - dt * grad_W

        print(f"[Cascade K=4] seed {s+1}/{n_seeds} | E_g(T)={eg_all[s,-1]:.5f} | cos={best_cos_per_teacher[s,-1].round(3)}")

    arrays = {
        "t": np.arange(n_log, dtype=np.float64) * (log_every * dt),
        "norms": np.asarray(cfg["norms"], dtype=np.float64),
        "proj_unit": proj_all,
        "rel_recovery": best_cos_per_teacher,
        "E_gen": eg_all,
        "E_train": et_all,
    }
    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays

@torch.no_grad()
def run_hierarchical_cascade_online(
    params: dict[str, Any] | None = None,
    save_name: str = "ext_hierarchical_K4_cascade",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Batched GPU online SGD for K=4 hierarchical cascade, matched directly to closed online ODEs."""
    cfg = {
        "K": 4, "H": 4, "norms": [1.0, 0.70, 0.45, 0.25],
        "d": 1000, "L": 3, "beta": 2.5, "rho0": 0.0,
        "batch_size": 50, "eta_w": 2.5,
        "tau_max": 85.0, "log_every": 100, "sigma0": 1e-2,
        "n_seeds": 24, "N_test": 3000, "device": "cuda", "seed": 42,
    }
    if params:
        cfg.update(params)

    t0 = time.perf_counter()
    dev = _resolve_device(str(cfg["device"]))
    K, H, d, L = int(cfg["K"]), int(cfg["H"]), int(cfg["d"]), int(cfg["L"])
    B, eta_w = int(cfg["batch_size"]), float(cfg["eta_w"])
    norms = torch.tensor(cfg["norms"], device=dev, dtype=DTYPE)
    beta, rho0 = float(cfg["beta"]), float(cfg["rho0"])
    dtau = eta_w / float(d)
    n_steps = int(round(float(cfg["tau_max"]) / dtau))
    log_every = int(cfg["log_every"])
    n_log = n_steps // log_every + 1
    n_seeds = int(cfg["n_seeds"])
    inv_sqrt_d = 1.0 / math.sqrt(d)

    gen = torch.Generator(device=dev).manual_seed(int(cfg["seed"]))
    raw = torch.randn((d, K), generator=gen, device=dev, dtype=DTYPE)
    Q_w, _ = torch.linalg.qr(raw, mode="reduced")
    U_star = Q_w * math.sqrt(d)
    W_star = U_star * norms.unsqueeze(0)

    X_te = torch.randn((int(cfg["N_test"]), L, d), generator=gen, device=dev, dtype=DTYPE)
    A_star_te = torch.softmax(beta * torch.matmul(X_te, W_star) * inv_sqrt_d, dim=1).sum(dim=-1)

    W = float(cfg["sigma0"]) * torch.randn((n_seeds, d, H), generator=gen, device=dev, dtype=DTYPE)
    proj_all = np.zeros((n_seeds, n_log, H, K), dtype=np.float64)
    best_cos = np.zeros((n_seeds, n_log, K), dtype=np.float64)
    eg_all = np.zeros((n_seeds, n_log), dtype=np.float64)

    for step in range(n_steps + 1):
        if step % log_every == 0:
            idx = step // log_every
            M_unit = (torch.einsum("sdh,dk->shk", W, U_star) / float(d)).cpu().numpy()
            w_norms = torch.sqrt((W ** 2).mean(dim=1)).clamp(min=1e-12).cpu().numpy()
            proj_all[:, idx] = M_unit
            best_cos[:, idx] = (M_unit / w_norms[:, :, None]).max(axis=1)
            for s in range(n_seeds):
                A_sum_te = torch.softmax(beta * torch.matmul(X_te, W[s]) * inv_sqrt_d, dim=1).sum(dim=-1)
                eg_all[s, idx] = 0.5 * (A_sum_te - A_star_te).square().sum(dim=-1).mean().item()
        if step == n_steps:
            break

        X = torch.randn((n_seeds, B, L, d), generator=gen, device=dev, dtype=DTYPE)
        v = torch.randn((n_seeds, B, L), generator=gen, device=dev, dtype=DTYPE)
        y_star = (torch.softmax(beta * torch.einsum("sbld,dk->sblk", X, W_star) * inv_sqrt_d, dim=2).sum(dim=-1) * v).sum(dim=-1)

        lam = torch.einsum("sbld,sdh->sblh", X, W) * inv_sqrt_d
        A = torch.softmax(beta * lam, dim=2)
        z = (A * v.unsqueeze(-1)).sum(dim=2)
        Delta = z.sum(dim=-1) - y_star

        g = beta * Delta.view(n_seeds, B, 1, 1) * A * (v.unsqueeze(-1) - z.unsqueeze(2))
        grad_W = torch.einsum("sblh,sbld->sdh", g, X) * (inv_sqrt_d / float(B)) + (rho0 / float(d)) * W
        W = W - eta_w * grad_W

    taus = np.arange(n_log, dtype=np.float64) * (log_every * dtau)
    arrays = {
        "tau": taus,
        "norms": np.asarray(cfg["norms"], dtype=np.float64),
        "proj_unit": proj_all,
        "rel_recovery": best_cos,
        "E_gen": eg_all,
    }
    cfg["eta_eff"] = eta_w / float(B)
    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    print(f"[Online Cascade K=4] done in {cfg['runtime_sec']:.1f}s | E_g(T)={eg_all[:,-1].mean():.2e} | cos={best_cos[:,-1].mean(0).round(3)}")
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


# ---------------------------------------------------------------------------
# Section 7.1: Pruning-splitting staircase & large-m continuous transition
# ---------------------------------------------------------------------------

def _solve_erm_trainable_a_gpu(
    H: int,
    K: int,
    d: int,
    alpha: float,
    rho0: float,
    rho_a: float,
    beta: float,
    L: int,
    seed: int,
    device: torch.device,
    n_restarts: int = 2,
    candidate_ms: list[int] | None = None,
) -> dict[str, Any]:
    """Minimize the trainable-a ERM objective via GPU L-BFGS (keeping the best restart)."""
    N = int(round(alpha * d))
    inv_sqrt_d = 1.0 / math.sqrt(d)
    gen = torch.Generator(device=device).manual_seed(seed)

    with torch.no_grad():
        raw = torch.randn((d, K), generator=gen, dtype=DTYPE, device=device)
        Q_w, _ = torch.linalg.qr(raw, mode="reduced")
        W_star = Q_w * math.sqrt(d)  # (d, K)

        X = torch.randn((N, L, d), generator=gen, dtype=DTYPE, device=device)
        v = torch.randn((N, L), generator=gen, dtype=DTYPE, device=device)
        lam_s = torch.matmul(X, W_star) * inv_sqrt_d
        y_star = (torch.softmax(beta * lam_s, dim=1).sum(dim=-1) * v).sum(dim=-1)

        X_te = torch.randn((2000, L, d), generator=gen, dtype=DTYPE, device=device)
        A_star_te = torch.softmax(beta * torch.matmul(X_te, W_star) * inv_sqrt_d, dim=1).sum(dim=-1)

    best_loss = float("inf")
    best_res: dict[str, Any] = {}

    inits: list[tuple[torch.Tensor, torch.Tensor]] = []
    if candidate_ms is not None:
        for mc in candidate_ms:
            n_act_init = K * mc
            W_i = 0.02 * torch.randn((d, H), generator=gen, dtype=DTYPE, device=device)
            a_i = torch.full((H,), 1e-3, dtype=DTYPE, device=device)
            if n_act_init <= H:
                W_i[:, :n_act_init] = W_star.repeat_interleave(mc, dim=1) * 0.95 + 0.03 * torch.randn((d, n_act_init), generator=gen, dtype=DTYPE, device=device)
                a_i[:n_act_init] = (1.0 / float(mc)) * (1.0 + 0.03 * torch.randn((n_act_init,), generator=gen, dtype=DTYPE, device=device))
            inits.append((W_i, a_i))
    else:
        for _ in range(n_restarts):
            W_i = 0.25 * torch.randn((d, H), generator=gen, dtype=DTYPE, device=device)
            a_i = (float(K) / float(H)) * (1.0 + 0.03 * torch.randn((H,), generator=gen, dtype=DTYPE, device=device))
            inits.append((W_i, a_i))
    
    for W_init, a_init in inits:
        W = W_init.clone().detach().requires_grad_(True)
        a_vec = a_init.clone().detach().requires_grad_(True)

        opt = torch.optim.LBFGS(
            [W, a_vec], lr=1.0, max_iter=800, tolerance_grad=1e-9,
            tolerance_change=1e-12, history_size=40, line_search_fn="strong_wolfe",
        )

        def eval_obj() -> torch.Tensor:
            lam = torch.matmul(X, W) * inv_sqrt_d
            A = torch.softmax(beta * lam, dim=1)
            A_sum = (A * a_vec.view(1, 1, H)).sum(dim=-1)
            y_hat = (A_sum * v).sum(dim=-1)
            loss = 0.5 * (y_hat - y_star).square().sum() / float(d)
            reg = (0.5 * rho0) * W.square().sum() / float(d) + (0.5 * rho_a) * a_vec.square().sum()
            return loss + reg

        def closure() -> torch.Tensor:
            opt.zero_grad()
            tot = eval_obj()
            tot.backward()
            return tot

        opt.step(closure)

        with torch.no_grad():
            f_val = eval_obj().item()
            if f_val < best_loss:
                best_loss = f_val
                A_te = torch.softmax(beta * torch.matmul(X_te, W) * inv_sqrt_d, dim=1)
                A_sum_te = (A_te * a_vec.view(1, 1, H)).sum(dim=-1)
                E_g = 0.5 * (A_sum_te - A_star_te).square().sum(dim=-1).mean().item()
                a_abs = np.sort(np.abs(a_vec.detach().cpu().numpy()))
                w_norm = np.sort(torch.sqrt((W ** 2).mean(dim=0)).cpu().numpy())
                best_res = {"f_erm": f_val, "E_g": E_g, "a_sorted": a_abs, "wnorm_sorted": w_norm}

    return best_res


def _erm_trainable_a_cpu_worker(args: tuple[Any, ...]) -> tuple[int, int, dict[str, Any]]:
    """Top-level CPU worker for parallel L-BFGS (eliminates GPU sync bottleneck on small H)."""
    idx_param, s, H, K, d, alpha, rho0, rho_a, beta, L, seed, n_restarts, candidate_ms = args
    torch.set_num_threads(1)
    res = _solve_erm_trainable_a_gpu(
        H=H, K=K, d=d, alpha=alpha, rho0=rho0, rho_a=rho_a,
        beta=beta, L=L, seed=seed, device=torch.device("cpu"), n_restarts=n_restarts, candidate_ms=candidate_ms,
    )
    return idx_param, s, res


def run_pruning_splitting_staircase(
    H: int = 6,
    K: int = 2,
    params: dict[str, Any] | None = None,
    save_name: str | None = None,
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Sweep lambda = rho_a / rho0 at large alpha to expose the first-order pruning-splitting
    staircase at lambda_m* = m*(m+1) in {2, 6, 12, ...} (Section 7.1).
    """
    cfg = {
        "H": H, "K": K, "d": 250, "alpha": 40.0, "L": 3, "beta": 2.5,
        "rho0": 0.015,
        "lambdas": [0.5, 1.0, 1.5, 1.8, 1.9, 2.05, 2.2, 3.0, 4.5, 5.5, 5.8, 6.2, 6.5, 8.0, 10.0],
        "n_seeds": 6, "n_restarts": 2, "n_workers": 10, "device": "cpu", "seed": 42,
    }
    if params:
        cfg.update(params)
    if save_name is None:
        save_name = f"ext_staircase_H{H}_K{K}"

    t0 = time.perf_counter()
    dev = _resolve_device(str(cfg["device"]))
    lambdas = [float(l) for l in cfg["lambdas"]]
    n_seeds = int(cfg["n_seeds"])
    rho0 = float(cfg["rho0"])

    a_all = np.zeros((len(lambdas), n_seeds, H), dtype=np.float64)
    w_all = np.zeros((len(lambdas), n_seeds, H), dtype=np.float64)
    eg_all = np.zeros((len(lambdas), n_seeds), dtype=np.float64)
    f_all = np.zeros((len(lambdas), n_seeds), dtype=np.float64)
    n_active = np.zeros((len(lambdas), n_seeds), dtype=np.float64)

    _ensure_pythonpath()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    n_workers = min(int(cfg.get("n_workers", 15)), len(lambdas) * n_seeds, 15)
    candidate_ms = list(range(1, H // K + 1))
    tasks = [
        (i, s, H, K, int(cfg["d"]), float(cfg["alpha"]), rho0, lam * rho0,
         float(cfg["beta"]), int(cfg["L"]), int(cfg["seed"]) + 100 * i + s, int(cfg["n_restarts"]), candidate_ms)
        for i, lam in enumerate(lambdas) for s in range(n_seeds)
    ]
    print(f"[Staircase H={H}, K={K}] {len(tasks)} runs on {n_workers} CPU procs...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for done, fut in enumerate(as_completed([ex.submit(_erm_trainable_a_cpu_worker, t) for t in tasks]), 1):
            i, s, res = fut.result()
            a_all[i, s] = res["a_sorted"]
            w_all[i, s] = res["wnorm_sorted"]
            eg_all[i, s] = res["E_g"]
            f_all[i, s] = res["f_erm"]
            n_active[i, s] = float((res["a_sorted"] > 0.15 * res["a_sorted"].max()).sum())
            if done % 10 == 0 or done == len(tasks):
                print(f"  progress {done}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    for i, lam in enumerate(lambdas):
        print(f"[Staircase H={H}, K={K}] lam={lam:4.1f} | n_act={n_active[i].mean():.2f} | |a|={a_all[i].mean(0).round(3)} | E_g={eg_all[i].mean():.5f}")

    arrays = {
        "lambdas": np.asarray(lambdas, dtype=np.float64),
        "a_sorted": a_all,
        "wnorm_sorted": w_all,
        "E_g": eg_all,
        "f_erm": f_all,
        "n_active": n_active,
    }
    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


def run_meanfield_pruning_transition(
    params: dict[str, Any] | None = None,
    save_name: str = "ext_meanfield_pruning_H16_K2",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Verify the continuous second-order mean-field pruning transition p*(lam_tilde) = min(1, sqrt(lam_tilde))
    at large m (H = 16, K = 2, m = 8) under scaling rho0 = rho0_tilde / m, rho_a = m * rho_a_tilde (Section 7.1).
    """
    cfg = {
        "K": 2, "m": 8, "d": 300, "alpha": 25.0, "L": 3, "beta": 2.5,
        "rho0_tilde": 0.08,
        "lambda_tildes": [0.06, 0.12, 0.25, 0.40, 0.60, 0.80, 1.0, 1.25, 1.6],
        "n_seeds": 10, "n_restarts": 2, "n_workers": 10, "device": "cpu", "seed": 42,
    }
    if params:
        cfg.update(params)

    t0 = time.perf_counter()
    dev = _resolve_device(str(cfg["device"]))
    K, m = int(cfg["K"]), int(cfg["m"])
    H = K * m
    rho0 = float(cfg["rho0_tilde"]) / float(m)
    lam_tildes = [float(x) for x in cfg["lambda_tildes"]]
    n_seeds = int(cfg["n_seeds"])

    a_all = np.zeros((len(lam_tildes), n_seeds, H), dtype=np.float64)
    p_act = np.zeros((len(lam_tildes), n_seeds), dtype=np.float64)
    eg_all = np.zeros((len(lam_tildes), n_seeds), dtype=np.float64)

    _ensure_pythonpath()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    n_workers = min(int(cfg.get("n_workers", 15)), len(lam_tildes) * n_seeds, 15)
    tasks = [
        (i, s, H, K, int(cfg["d"]), float(cfg["alpha"]), rho0, float(m) * (lt * float(cfg["rho0_tilde"])),
         float(cfg["beta"]), int(cfg["L"]), int(cfg["seed"]) + 100 * i + s, int(cfg["n_restarts"]))
        for i, lt in enumerate(lam_tildes) for s in range(n_seeds)
    ]
    print(f"[MF Pruning H={H}, K={K}] {len(tasks)} runs on {n_workers} CPU procs...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for done, fut in enumerate(as_completed([ex.submit(_erm_trainable_a_cpu_worker, t) for t in tasks]), 1):
            i, s, res = fut.result()
            a_all[i, s] = res["a_sorted"]
            eg_all[i, s] = res["E_g"]
            p_act[i, s] = float((res["a_sorted"] > 0.15 / float(m)).sum()) / float(H)
            if done % 10 == 0 or done == len(tasks):
                print(f"  progress {done}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    for i, lt in enumerate(lam_tildes):
        p_th = min(1.0, math.sqrt(lt))
        print(f"[MF Pruning H={H}, K={K}] lam_tilde={lt:4.2f} | p_act={p_act[i].mean():.3f} (theory {p_th:.3f}) | E_g={eg_all[i].mean():.5f}")

    arrays = {
        "lambda_tildes": np.asarray(lam_tildes, dtype=np.float64),
        "p_active": p_act,
        "p_theory": np.minimum(1.0, np.sqrt(np.asarray(lam_tildes, dtype=np.float64))),
        "a_sorted": a_all,
        "E_g": eg_all,
    }
    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays