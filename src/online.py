"""Phase 1: Online learning dynamics (alpha -> infinity).

Implements:
- Closed-form deterministic ODEs for order parameters (m, C) and generalization error E_g.
- Finite-d online SGD simulation with exact analytical gradients.
- Theoretical Lyapunov exponent gamma on the symmetric plateau.
- Escape-time scaling <tau_esc> ~ (ln d) / (2 * gamma).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from src.utils import psd_sqrt, save_experiment


def _orthonormal_teacher(d: int, generator: torch.Generator, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Sample two orthonormal teacher vectors W_star (2, d) with (1/d) W_star @ W_star.T = I_2."""
    raw = torch.randn((d, 2), generator=generator, device=device, dtype=dtype)
    q_orth, _ = torch.linalg.qr(raw, mode="reduced")
    return q_orth.T * math.sqrt(d)


@torch.no_grad()
def _ode_rhs(
    m: torch.Tensor,
    C: torch.Tensor,
    Z: torch.Tensor,
    beta: float,
    eta: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Compute (dm/dt, dC/dt, E_g) from the closed online ODEs (Section 1.2)."""
    M_mc = Z.shape[0]
    Sigma = torch.zeros((4, 4), device=m.device, dtype=m.dtype)
    Sigma[:2, :2] = C
    Sigma[:2, 2:] = m
    Sigma[2:, :2] = m.T
    Sigma[2:, 2:] = torch.eye(2, device=m.device, dtype=m.dtype)

    L_sqrt = psd_sqrt(Sigma, eps=0.0)
    fields = Z @ L_sqrt.T  # (M_mc, L, 4)
    lam = fields[:, :, :2]
    lam_star = fields[:, :, 2:]

    A = torch.softmax(beta * lam, dim=1)
    A_star = torch.softmax(beta * lam_star, dim=1)
    dA = A.sum(dim=2) - A_star.sum(dim=2)  # (M_mc, L)

    # Phi_{h, l} = A_{h, l} * (dA_l - <dA>_{A_h})
    mean_dA = (A * dA.unsqueeze(2)).sum(dim=1, keepdim=True)
    Phi = A * (dA.unsqueeze(2) - mean_dA)

    # dm/dt = -eta * beta * E[Cov_{A_h}(dA, lam_star_k)]
    dm = -eta * beta * torch.einsum("mlh,mlk->hk", Phi, lam_star) / M_mc

    # dC/dt: O(eta) drift + O(eta^2) SGD diffusion (Wick's theorem)
    lin = torch.einsum("mlh,mlq->hq", Phi, lam)
    dC_lin = -eta * beta * (lin + lin.T) / M_mc

    V = (dA ** 2).sum(dim=1)  # (M_mc,)
    AA = torch.einsum("mnh,mnq->mhq", A, A)
    W_wick = 1.0 - A[:, :, :, None] - A[:, :, None, :] + AA[:, None, :, :]

    quad1 = torch.einsum("m,mlh,mlq,mlhq->hq", V, A, A, W_wick) / M_mc
    quad2 = 2.0 * torch.einsum("mlh,mlq->hq", Phi, Phi) / M_mc
    dC = dC_lin + (eta ** 2) * (beta ** 2) * (quad1 + quad2)

    E_g = 0.5 * V.mean().item()
    return dm, dC, E_g


@torch.no_grad()
def run_online_trajectory(
    params: dict[str, Any] | None = None,
    save_name: str = "online_trajectory_single",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Compare finite-d online SGD against the closed deterministic ODEs.

    Parameters in `params` (defaults):
        d=2000, L=3, beta=2.5, eta=0.4, T_max=80.0, dt_ode=0.05,
        init_std=0.2, eps0=0.0, M_mc=15000, N_test=2000, seed=42.
    """
    cfg = {
        "d": 2000,
        "L": 3,
        "beta": 2.5,
        "eta": 0.4,
        "T_max": 80.0,
        "dt_ode": 0.05,
        "init_std": 0.2,
        "eps0": 0.0,
        "M_mc": 15000,
        "N_test": 2000,
        "seed": 42,
    }
    if params:
        cfg.update(params)

    t0 = time.perf_counter()
    d, L, beta, eta = int(cfg["d"]), int(cfg["L"]), float(cfg["beta"]), float(cfg["eta"])
    T_max, dt_ode = float(cfg["T_max"]), float(cfg["dt_ode"])
    M_mc, N_test = int(cfg["M_mc"]), int(cfg["N_test"])
    init_std, eps0 = float(cfg["init_std"]), float(cfg["eps0"])

    # Single-sample sequential loop is fastest on CPU
    device = torch.device("cpu")
    dtype = torch.float32
    gen = torch.Generator(device=device).manual_seed(int(cfg["seed"]))

    W_star = _orthonormal_teacher(d, gen, device, dtype)  # (2, d)
    W = init_std * torch.randn((2, d), generator=gen, device=device, dtype=dtype)
    if eps0 != 0.0:
        W[0] += eps0 * (W_star[0] - W_star[1])
        W[1] -= eps0 * (W_star[0] - W_star[1])

    # Exact initial order parameters to synchronize ODE with finite-d run
    m0 = (W @ W_star.T) / d
    C0 = (W @ W.T) / d

    # 1. Finite-d online SGD (analytical gradient)
    # 1. Finite-d online SGD (analytical gradient, chunked RNG, single-thread BLAS)
    n_steps = int(round(T_max * d))
    log_every = max(1, int(round(dt_ode * d)))
    inv_sqrt_d = 1.0 / math.sqrt(d)
    step_scale = eta * inv_sqrt_d

    X_test = torch.randn((N_test, L, d), generator=gen, device=device, dtype=dtype)
    A_star_test = torch.softmax(beta * (X_test @ W_star.T) * inv_sqrt_d, dim=1).sum(dim=2)

    t_sim, m_sim, C_sim, eg_sim = [], [], [], []
    buf_size = 2048
    X_buf, v_buf = None, None

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for step in range(n_steps + 1):
            if step % log_every == 0:
                t_sim.append(step / d)
                m_sim.append(((W @ W_star.T) / d).numpy().copy())
                C_sim.append(((W @ W.T) / d).numpy().copy())
                A_test = torch.softmax(beta * (X_test @ W.T) * inv_sqrt_d, dim=1).sum(dim=2)
                eg_sim.append(0.5 * ((A_test - A_star_test) ** 2).sum(dim=1).mean().item())

            if step == n_steps:
                break

            buf_idx = step % buf_size
            if buf_idx == 0:
                n_gen = min(buf_size, n_steps - step)
                X_buf = torch.randn((n_gen, L, d), generator=gen, device=device, dtype=dtype)
                v_buf = torch.randn((n_gen, L), generator=gen, device=device, dtype=dtype)

            X = X_buf[buf_idx]
            v = v_buf[buf_idx]

            lam_star = (W_star @ X.T) * inv_sqrt_d
            y = (torch.softmax(beta * lam_star, dim=1) * v).sum()

            lam = (W @ X.T) * inv_sqrt_d
            A = torch.softmax(beta * lam, dim=1)
            z = (A * v).sum(dim=1)
            Delta = z.sum() - y

            g = beta * Delta * A * (v.unsqueeze(0) - z.unsqueeze(1))
            W.sub_(g @ X, alpha=step_scale)
    finally:
        torch.set_num_threads(prev_threads)

    # 2. Closed ODE integration (Common Random Numbers)
    n_ode = int(round(T_max / dt_ode))
    Z = torch.randn((M_mc, L, 4), generator=gen, device=device, dtype=dtype)
    m_cur, C_cur = m0.clone(), C0.clone()
    t_ode, m_ode, C_ode, eg_ode = [], [], [], []

    for step in range(n_ode + 1):
        dm, dC, eg = _ode_rhs(m_cur, C_cur, Z, beta=beta, eta=eta)
        t_ode.append(step * dt_ode)
        m_ode.append(m_cur.numpy().copy())
        C_ode.append(C_cur.numpy().copy())
        eg_ode.append(eg)
        if step < n_ode:
            m_cur = m_cur + dt_ode * dm
            C_cur = C_cur + dt_ode * dC

    arrays = {
        "t_sim": np.asarray(t_sim, dtype=np.float64),
        "m_sim": np.asarray(m_sim, dtype=np.float64),
        "C_sim": np.asarray(C_sim, dtype=np.float64),
        "E_g_sim": np.asarray(eg_sim, dtype=np.float64),
        "t_ode": np.asarray(t_ode, dtype=np.float64),
        "m_ode": np.asarray(m_ode, dtype=np.float64),
        "C_ode": np.asarray(C_ode, dtype=np.float64),
        "E_g_ode": np.asarray(eg_ode, dtype=np.float64),
    }
    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    print(f"[online trajectory] d={d}, L={L}, beta={beta} finished in {cfg['runtime_sec']:.1f}s")

    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


@torch.no_grad()
def compute_theoretical_gamma(
    L: int,
    beta: float,
    M_mc: int = 100000,
    seed: int = 0,
) -> tuple[float, float]:
    """Compute symmetric plateau overlap m_s and Lyapunov exponent gamma (Eq. 10)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    lam_star = torch.randn((M_mc, L, 2), generator=gen, dtype=torch.float64)
    s_lam = lam_star[:, :, 0] + lam_star[:, :, 1]
    d_lam = lam_star[:, :, 0] - lam_star[:, :, 1]
    A_star_sum = torch.softmax(beta * lam_star, dim=1).sum(dim=2)

    def dm_s_dtau(ms: float) -> float:
        A_bar = torch.softmax(beta * ms * s_lam, dim=1)
        dA_bar = 2.0 * A_bar - A_star_sum
        mean_dA = (A_bar * dA_bar).sum(dim=1, keepdim=True)
        mean_s = (A_bar * s_lam).sum(dim=1, keepdim=True)
        cov = (A_bar * (dA_bar - mean_dA) * (s_lam - mean_s)).sum(dim=1)
        return -0.5 * beta * cov.mean().item()

    lo, hi = 0.05, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if dm_s_dtau(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    m_s = 0.5 * (lo + hi)

    A_bar = torch.softmax(beta * m_s * s_lam, dim=1)
    dA_bar = 2.0 * A_bar - A_star_sum
    mean_dlam = (A_bar * d_lam).sum(dim=1, keepdim=True)
    dlam_sq = (d_lam - mean_dlam) ** 2

    mean_dA = (A_bar * dA_bar).sum(dim=1, keepdim=True)
    mean_sq = (A_bar * dlam_sq).sum(dim=1, keepdim=True)
    cov_gamma = (A_bar * (dA_bar - mean_dA) * (dlam_sq - mean_sq)).sum(dim=1)
    gamma = -0.5 * (beta ** 2) * cov_gamma.mean().item()
    return m_s, gamma


def _escape_worker(args: tuple[Any, ...]) -> np.ndarray:
    """Run a chunk of seeds for a single dimension d on one CPU core."""
    d, L, beta, eta, n_seeds_chunk, eps_thresh, T_max, check_dt, init_std, seed = args
    torch.set_num_threads(1)

    device = torch.device("cpu")
    dtype = torch.float32
    gen = torch.Generator(device=device).manual_seed(seed)
    W_star = _orthonormal_teacher(d, gen, device, dtype)  # (2, d)

    W_act = init_std * torch.randn((n_seeds_chunk, 2, d), generator=gen, device=device, dtype=dtype)
    orig_idx = torch.arange(n_seeds_chunk, device=device)
    tau_esc = torch.full((n_seeds_chunk,), float("nan"), device=device, dtype=dtype)

    n_steps = int(round(T_max * d))
    check_every = max(1, int(round(check_dt * d)))
    inv_sqrt_d = 1.0 / math.sqrt(d)
    step_scale = eta * inv_sqrt_d

    B = n_seeds_chunk
    step = 0
    with torch.no_grad():
        while step < n_steps and B > 0:
            n_inner = min(check_every, n_steps - step)
            for _ in range(n_inner):
                X = torch.randn((B, L, d), generator=gen, device=device, dtype=dtype)
                v = torch.randn((B, L), generator=gen, device=device, dtype=dtype)

                lam = torch.bmm(W_act, X.transpose(1, 2)) * inv_sqrt_d
                lam_star = torch.matmul(X, W_star.T).transpose(1, 2) * inv_sqrt_d

                A = torch.softmax(beta * lam, dim=-1)
                A_star = torch.softmax(beta * lam_star, dim=-1)

                z = (A * v.unsqueeze(1)).sum(dim=-1)
                Delta = z.sum(dim=-1) - (A_star * v.unsqueeze(1)).sum(dim=(-1, -2))

                g = beta * Delta[:, None, None] * A * (v.unsqueeze(1) - z.unsqueeze(-1))
                W_act.sub_(torch.bmm(g, X), alpha=step_scale)

            step += n_inner
            m = torch.matmul(W_act, W_star.T) / d
            eps = 0.25 * (m[:, 0, 0] + m[:, 1, 1] - m[:, 0, 1] - m[:, 1, 0]).abs()
            escaped = eps >= eps_thresh
            if escaped.any().item():
                tau_esc[orig_idx[escaped]] = eta * (step / d)
                keep = ~escaped
                W_act = W_act[keep]
                orig_idx = orig_idx[keep]
                B = int(orig_idx.numel())

    return tau_esc.numpy().astype(np.float64)


def run_escape_time_scaling(
    params: dict[str, Any] | None = None,
    save_name: str = "online_escape_scaling",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Verify the logarithmic escape-time scaling <tau_esc> ~ ln(d) / (2 * gamma)."""
    cfg = {
        "L": 3,
        "beta": 2.5,
        "eta": 0.10,
        "d_list": [100, 200, 400, 800, 1600, 3200],
        "n_seeds": 100,
        "eps_thresh": 0.20,
        "T_max": 200.0,
        "check_dt": 0.5,
        "init_std": 0.5,
        "n_workers": max(1, (os.cpu_count() or 4) - 4),
        "seed": 0,
    }
    if params:
        cfg.update(params)

    # Ensure spawned Windows worker processes can import `src` even when launched from `notebooks/`
    repo_root = str(Path(__file__).resolve().parent.parent)
    existing_pp = os.environ.get("PYTHONPATH", "")
    if repo_root not in existing_pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root

    t0 = time.perf_counter()
    L, beta, eta = int(cfg["L"]), float(cfg["beta"]), float(cfg["eta"])
    d_list = [int(d) for d in cfg["d_list"]]
    n_seeds = int(cfg["n_seeds"])
    n_workers = min(int(cfg["n_workers"]), n_seeds)

    m_s_th, gamma_th = compute_theoretical_gamma(L=L, beta=beta, seed=int(cfg["seed"]))
    slope_th = 1.0 / (2.0 * gamma_th)
    print(
        f"[escape scaling | {n_workers} CPU procs] Theory (L={L}, beta={beta}): "
        f"m_s={m_s_th:.4f}, gamma={gamma_th:.4f}, 1/(2*gamma)={slope_th:.3f}"
    )

    # Split seeds evenly across worker processes
    base_chunk = n_seeds // n_workers
    chunks = [base_chunk + (1 if w < n_seeds % n_workers else 0) for w in range(n_workers)]

    means, stderrs, escaped_counts = [], [], []
    all_taus = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for i, d in enumerate(d_list):
            t_d = time.perf_counter()
            tasks = [
                (
                    d, L, beta, eta, c_size,
                    float(cfg["eps_thresh"]), float(cfg["T_max"]), float(cfg["check_dt"]),
                    float(cfg["init_std"]), int(cfg["seed"]) + 10000 * (i + 1) + w,
                )
                for w, c_size in enumerate(chunks)
            ]
            taus = np.concatenate(list(pool.map(_escape_worker, tasks)))
            valid = taus[~np.isnan(taus)]
            mean_tau = float(valid.mean())
            sem_tau = float(valid.std(ddof=1) / math.sqrt(len(valid)))
            means.append(mean_tau)
            stderrs.append(sem_tau)
            escaped_counts.append(len(valid))
            all_taus[f"taus_d{d}"] = taus
            print(
                f"  d={d:4d} | escaped={len(valid)}/{n_seeds} | "
                f"<tau_esc>={mean_tau:.2f} +/- {sem_tau:.2f} ({time.perf_counter() - t_d:.1f}s)"
            )

    log_d = np.log(np.asarray(d_list, dtype=np.float64))
    means_arr = np.asarray(means, dtype=np.float64)
    sems_arr = np.asarray(stderrs, dtype=np.float64)

    w = 1.0 / (sems_arr ** 2)
    W_sum = float(np.sum(w))
    x_bar = float(np.sum(w * log_d) / W_sum)
    y_bar = float(np.sum(w * means_arr) / W_sum)
    S_xx = float(np.sum(w * (log_d - x_bar) ** 2))
    slope_emp = float(np.sum(w * (log_d - x_bar) * (means_arr - y_bar)) / S_xx)
    intercept_emp = float(y_bar - slope_emp * x_bar)
    slope_err = float(1.0 / math.sqrt(S_xx))

    cfg.update({
        "m_s_theory": m_s_th,
        "gamma_theory": gamma_th,
        "slope_theory": slope_th,
        "slope_empirical": float(slope_emp),
        "intercept_empirical": float(intercept_emp),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "slope_empirical_err": slope_err,
    })
    print(f"[escape scaling] Empirical slope={slope_emp:.3f} vs Theory={slope_th:.3f} ({cfg['runtime_sec']:.1f}s)")

    arrays = {
        "d_list": np.asarray(d_list, dtype=np.int64),
        "mean_tau": means_arr,
        "sem_tau": np.asarray(stderrs, dtype=np.float64),
        "escaped_counts": np.asarray(escaped_counts, dtype=np.int64),
        **all_taus,
    }
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays

def _online_traj_worker(args: tuple[Any, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one finite-d isotropic online SGD trajectory on a single CPU core."""
    d, L, beta, eta, T_max, dt_ode, init_std, N_test, seed = args
    torch.set_num_threads(1)

    device = torch.device("cpu")
    dtype = torch.float32
    gen = torch.Generator(device=device).manual_seed(seed)

    W_star = _orthonormal_teacher(d, gen, device, dtype)
    W = init_std * torch.randn((2, d), generator=gen, device=device, dtype=dtype)

    n_steps = int(round(T_max * d))
    log_every = max(1, int(round(dt_ode * d)))
    inv_sqrt_d = 1.0 / math.sqrt(d)
    step_scale = eta * inv_sqrt_d

    X_test = torch.randn((N_test, L, d), generator=gen, device=device, dtype=dtype)
    A_star_test = torch.softmax(beta * (X_test @ W_star.T) * inv_sqrt_d, dim=1).sum(dim=2)

    m_s_list, eps_list, eg_list = [], [], []
    buf_size = 2048
    X_buf, v_buf = None, None

    with torch.no_grad():
        for step in range(n_steps + 1):
            if step % log_every == 0:
                M = (W @ W_star.T) / d
                m_s_list.append(M.mean().item())
                eps_list.append(0.25 * abs((M[0, 0] + M[1, 1] - M[0, 1] - M[1, 0]).item()))
                A_test = torch.softmax(beta * (X_test @ W.T) * inv_sqrt_d, dim=1).sum(dim=2)
                eg_list.append(0.5 * ((A_test - A_star_test) ** 2).sum(dim=1).mean().item())
            if step == n_steps:
                break

            buf_idx = step % buf_size
            if buf_idx == 0:
                n_gen = min(buf_size, n_steps - step)
                X_buf = torch.randn((n_gen, L, d), generator=gen, device=device, dtype=dtype)
                v_buf = torch.randn((n_gen, L), generator=gen, device=device, dtype=dtype)

            X, v = X_buf[buf_idx], v_buf[buf_idx]
            y = (torch.softmax(beta * (W_star @ X.T) * inv_sqrt_d, dim=1) * v).sum()
            A = torch.softmax(beta * (W @ X.T) * inv_sqrt_d, dim=1)
            z = (A * v).sum(dim=1)
            Delta = z.sum() - y
            g = beta * Delta * A * (v.unsqueeze(0) - z.unsqueeze(1))
            W.sub_(g @ X, alpha=step_scale)

    return (
        np.asarray(m_s_list, dtype=np.float64),
        np.asarray(eps_list, dtype=np.float64),
        np.asarray(eg_list, dtype=np.float64),
    )


@torch.no_grad()
def run_online_ensemble(
    params: dict[str, Any] | None = None,
    save_name: str = "online_trajectory",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Run an ensemble of isotropic finite-d online SGD trajectories vs closed ODEs (Figure 1)."""
    cfg = {
        "d": 1000,
        "L": 3,
        "beta": 2.5,
        "eta": 0.25,
        "T_max": 130.0,
        "dt_ode": 0.2,
        "init_std": 0.2,
        "n_seeds": 20,
        "M_mc": 15000,
        "N_test": 1500,
        "n_workers": max(1, (os.cpu_count() or 4) - 4),
        "seed": 42,
    }
    if params:
        cfg.update(params)

    repo_root = str(Path(__file__).resolve().parent.parent)
    existing_pp = os.environ.get("PYTHONPATH", "")
    if repo_root not in existing_pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root

    t0 = time.perf_counter()
    d, L, beta, eta = int(cfg["d"]), int(cfg["L"]), float(cfg["beta"]), float(cfg["eta"])
    T_max, dt_ode = float(cfg["T_max"]), float(cfg["dt_ode"])
    init_std, n_seeds = float(cfg["init_std"]), int(cfg["n_seeds"])
    n_workers = min(int(cfg["n_workers"]), n_seeds)

    print(f"[online ensemble] d={d}, L={L}, eta={eta}, {n_seeds} seeds on {n_workers} CPU procs...", flush=True)
    tasks = [
        (d, L, beta, eta, T_max, dt_ode, init_std, int(cfg["N_test"]), int(cfg["seed"]) + s)
        for s in range(n_seeds)
    ]
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        res_list = list(pool.map(_online_traj_worker, tasks))

    m_s_all = np.stack([r[0] for r in res_list], axis=0)
    eps_all = np.stack([r[1] for r in res_list], axis=0)
    eg_all = np.stack([r[2] for r in res_list], axis=0)

    # Closed ODE initialization
    eps_rms = init_std / (2.0 * math.sqrt(d))
    eps_geom = eps_rms * math.exp(-0.5 * (0.5772156649 + math.log(2.0)))
    m_cur = torch.tensor([[eps_geom, -eps_geom], [-eps_geom, eps_geom]], dtype=torch.float32)
    C_cur = (init_std ** 2) * torch.eye(2, dtype=torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(int(cfg["seed"]))
    Z = torch.randn((int(cfg["M_mc"]), L, 4), generator=gen, dtype=torch.float32)
    n_ode = int(round(T_max / dt_ode))
    t_ode, m_s_ode, eps_ode, eg_ode = [], [], [], []
    for step in range(n_ode + 1):
        dm, dC, eg = _ode_rhs(m_cur, C_cur, Z, beta=beta, eta=eta)
        t_ode.append(step * dt_ode)
        m_s_ode.append(m_cur.mean().item())
        eps_ode.append(0.25 * abs((m_cur[0, 0] + m_cur[1, 1] - m_cur[0, 1] - m_cur[1, 0]).item()))
        eg_ode.append(eg)
        if step < n_ode:
            m_cur = m_cur + dt_ode * dm
            C_cur = C_cur + dt_ode * dC

    arrays = {
        "t": np.asarray(t_ode, dtype=np.float64),
        "m_s_all": m_s_all,
        "eps_all": eps_all,
        "E_g_all": eg_all,
        "m_s_ode": np.asarray(m_s_ode, dtype=np.float64),
        "eps_ode": np.asarray(eps_ode, dtype=np.float64),
        "E_g_ode": np.asarray(eg_ode, dtype=np.float64),
    }
    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    print(f"[online ensemble] finished in {cfg['runtime_sec']:.1f}s")
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays