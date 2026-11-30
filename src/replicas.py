"""Phase 2: Static replica-symmetric (RS) theory and finite-d ERM validation.

Implements:
- Z_2-antithetic Monte-Carlo disorder sampling (Common Random Numbers).
- Vectorized Moreau envelope solver with curvature-aware step size and warm-start.
- Stabilized Picard solver for symmetric and specialized RS branches.
- Multi-process finite-d ERM validation (L-BFGS), 2D (alpha, beta) diagram, and L study.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.utils import load_experiment, save_experiment

DTYPE = torch.float64
SQRT2 = math.sqrt(2.0)


def _ensure_pythonpath() -> None:
    """Ensure spawned Windows worker processes can import `src` from any working directory."""
    repo_root = str(Path(__file__).resolve().parent.parent)
    existing = os.environ.get("PYTHONPATH", "")
    if repo_root not in existing.split(os.pathsep):
        os.environ["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing}" if existing else repo_root


# ==============================================================================
# 1. Disorder sampling & Moreau envelope
# ==============================================================================

def sample_disorder(
    M: int,
    L: int,
    beta: float,
    seed: int = 42,
    antithetic: bool = True,
) -> dict[str, torch.Tensor]:
    """Sample fixed Monte-Carlo disorder (Common Random Numbers) with Z_2 antithetic pairing."""
    g = torch.Generator().manual_seed(seed)

    if antithetic:
        half = M // 2
        lp_h = torch.randn(half, L, generator=g, dtype=DTYPE)
        lm_h = torch.randn(half, L, generator=g, dtype=DTYPE)
        xp_h = torch.randn(half, L, generator=g, dtype=DTYPE)
        xm_h = torch.randn(half, L, generator=g, dtype=DTYPE)
        v_h = torch.randn(half, L, generator=g, dtype=DTYPE)

        lam_p = torch.cat([lp_h, lp_h], dim=0)
        lam_m = torch.cat([lm_h, lm_h], dim=0)
        xi_p = torch.cat([xp_h, xp_h], dim=0)
        xi_m = torch.cat([xm_h, -xm_h], dim=0)
        v = torch.cat([v_h, v_h], dim=0)
    else:
        lam_p = torch.randn(M, L, generator=g, dtype=DTYPE)
        lam_m = torch.randn(M, L, generator=g, dtype=DTYPE)
        xi_p = torch.randn(M, L, generator=g, dtype=DTYPE)
        xi_m = torch.randn(M, L, generator=g, dtype=DTYPE)
        v = torch.randn(M, L, generator=g, dtype=DTYPE)

    lam1_s = (lam_p + lam_m) / SQRT2
    lam2_s = (lam_p - lam_m) / SQRT2
    A_star_sum = torch.softmax(beta * lam1_s, dim=-1) + torch.softmax(beta * lam2_s, dim=-1)
    y = (A_star_sum * v).sum(dim=-1)

    return {
        "lam_p": lam_p, "lam_m": lam_m,
        "xi_p": xi_p, "xi_m": xi_m,
        "v": v, "y": y, "A_star_sum": A_star_sum,
    }


def _eval_moreau_and_grad(
    t_p: torch.Tensor,
    t_m: torch.Tensor | None,
    w_p: torch.Tensor,
    w_m: torch.Tensor | None,
    V_p: float,
    V_m: float,
    v: torch.Tensor,
    y: torch.Tensor,
    beta: float,
    symmetric: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Evaluate Moreau objective and analytical gradients w.r.t. (t_p, t_m)."""
    inv_Vp = 1.0 / V_p
    if symmetric:
        A = torch.softmax(beta * (t_p / SQRT2), dim=-1)
        z = (A * v).sum(dim=-1, keepdim=True)
        delta = 2.0 * z.squeeze(-1) - y
        diff_p = t_p - w_p
        obj = 0.5 * delta.square() + (0.5 * inv_Vp) * diff_p.square().sum(dim=-1)
        g_p = (SQRT2 * beta) * delta.unsqueeze(-1) * A * (v - z) + inv_Vp * diff_p
        return obj, g_p, None

    assert t_m is not None and w_m is not None
    inv_Vm = 1.0 / V_m
    A1 = torch.softmax(beta * ((t_p + t_m) / SQRT2), dim=-1)
    A2 = torch.softmax(beta * ((t_p - t_m) / SQRT2), dim=-1)
    z1 = (A1 * v).sum(dim=-1, keepdim=True)
    z2 = (A2 * v).sum(dim=-1, keepdim=True)
    delta = z1.squeeze(-1) + z2.squeeze(-1) - y

    diff_p = t_p - w_p
    diff_m = t_m - w_m
    obj = (
        0.5 * delta.square()
        + (0.5 * inv_Vp) * diff_p.square().sum(dim=-1)
        + (0.5 * inv_Vm) * diff_m.square().sum(dim=-1)
    )
    coef = beta * delta.unsqueeze(-1)
    g1 = coef * A1 * (v - z1)
    g2 = coef * A2 * (v - z2)
    g_p = (g1 + g2) / SQRT2 + inv_Vp * diff_p
    g_m = (g1 - g2) / SQRT2 + inv_Vm * diff_m
    return obj, g_p, g_m


@torch.no_grad()
def solve_moreau_batch(
    w_p: torch.Tensor,
    w_m: torch.Tensor | None,
    V_p: float,
    V_m: float,
    data: dict[str, torch.Tensor],
    beta: float,
    symmetric: bool = False,
    t_p_init: torch.Tensor | None = None,
    t_m_init: torch.Tensor | None = None,
    max_iter: int = 40,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Minimize the Moreau envelope across all M samples in parallel with warm-start."""
    v, y = data["v"], data["y"]
    M = w_p.shape[0]

    t_p = w_p.clone() if t_p_init is None else t_p_init.clone()
    t_m = None if symmetric else (w_m.clone() if t_m_init is None else t_m_init.clone())

    # Curvature-aware initial step size: accounts for both 1/V and softmax curvature ~ beta^2
    V_min = V_p if symmetric else min(V_p, V_m)
    lr_init = 1.0 / (1.0 / max(V_min, 1e-6) + 0.5 * beta * beta)
    lr = torch.full((M, 1), lr_init, dtype=DTYPE)
    obj, g_p, g_m = _eval_moreau_and_grad(t_p, t_m, w_p, w_m, V_p, V_m, v, y, beta, symmetric)

    tol_sq = tol * tol
    for step in range(max_iter):
        if step % 4 == 0:
            gn2 = g_p.square().sum(dim=-1)
            if not symmetric and g_m is not None:
                gn2 = gn2 + g_m.square().sum(dim=-1)
            if gn2.max().item() < tol_sq:
                break

        t_p_new = t_p - lr * g_p
        t_m_new = None if symmetric else (t_m - lr * g_m)
        obj_new, g_p_new, g_m_new = _eval_moreau_and_grad(
            t_p_new, t_m_new, w_p, w_m, V_p, V_m, v, y, beta, symmetric
        )

        accept = obj_new <= obj
        acc_col = accept.unsqueeze(-1)
        t_p = torch.where(acc_col, t_p_new, t_p)
        if not symmetric:
            t_m = torch.where(acc_col, t_m_new, t_m)
            g_m = torch.where(acc_col, g_m_new, g_m)
        obj = torch.where(accept, obj_new, obj)
        g_p = torch.where(acc_col, g_p_new, g_p)
        lr = torch.where(acc_col, lr * 1.25, lr * 0.5)

    return t_p, t_m, obj


@torch.no_grad()
def generalization_error(
    w_p: torch.Tensor,
    w_m: torch.Tensor | None,
    data: dict[str, torch.Tensor],
    beta: float,
    symmetric: bool = False,
) -> float:
    """Compute equilibrium generalization error E_g = 0.5 * E[sum_l (delta A_l)^2]."""
    if symmetric:
        A_sum = 2.0 * torch.softmax(beta * (w_p / SQRT2), dim=-1)
    else:
        assert w_m is not None
        A1 = torch.softmax(beta * (w_p + w_m) / SQRT2, dim=-1)
        A2 = torch.softmax(beta * (w_p - w_m) / SQRT2, dim=-1)
        A_sum = A1 + A2
    return 0.5 * (A_sum - data["A_star_sum"]).square().sum(dim=-1).mean().item()


# ==============================================================================
# 2. RS branch solver (continuation in decreasing alpha)
# ==============================================================================

@torch.no_grad()
def solve_rs_branch(
    alphas: np.ndarray,
    rho: float,
    beta: float,
    L: int,
    M: int = 4000,
    symmetric: bool = False,
    seed: int = 42,
    max_iter: int = 600,
    damping: float = 0.55,
    tol: float = 1e-5,
    verbose: bool = False,
) -> list[dict[str, float]]:
    """Solve the RS saddle-point equations along a sequence of alpha values by continuation."""
    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        data = sample_disorder(M=M, L=L, beta=beta, seed=seed, antithetic=True)
        lam_p, lam_m = data["lam_p"], data["lam_m"]
        xi_p, xi_m = data["xi_p"], data["xi_m"]

        results: list[dict[str, float]] = []
        state = None
        t_p_cache, t_m_cache = None, None
        tag = "SYM " if symmetric else "SPEC"

        for idx_a, alpha_raw in enumerate(alphas):
            alpha = float(alpha_raw)
            if state is None:
                m_p, S_p, V_p = 0.9, 0.02, 1.0 / (rho + 0.5 * alpha)
                if symmetric:
                    m_m, S_m, V_m = 0.0, 0.0, 1.0 / rho
                else:
                    m_m, S_m, V_m = 0.9, 0.02, 1.0 / (rho + 0.5 * alpha)
            else:
                m_p, m_m, S_p, S_m, V_p, V_m = state

            diff = 1.0
            it_budget = max_iter * 3 if idx_a == 0 else max_iter
            for it in range(it_budget):
                w_p = m_p * lam_p + math.sqrt(max(S_p, 1e-12)) * xi_p
                w_m = None if symmetric else (m_m * lam_m + math.sqrt(max(S_m, 1e-12)) * xi_m)

                t_p_cache, t_m_cache, moreau_vals = solve_moreau_batch(
                    w_p, w_m, V_p, V_m, data, beta, symmetric=symmetric,
                    t_p_init=t_p_cache, t_m_init=t_m_cache,
                )

                r_p = (t_p_cache - w_p) / V_p
                dot_p = (r_p * lam_p).sum(dim=-1).mean().item()
                m_p_new = (L * m_p + V_p * dot_p) / (rho * V_p / alpha + L)
                S_p_new = alpha * (V_p ** 2) * r_p.square().sum(dim=-1).mean().item()
                stein_p = (r_p * xi_p).sum(dim=-1).mean().item() / math.sqrt(max(S_p, 1e-12))
                V_p_new = 1.0 / max(rho - alpha * stein_p, 1e-4)

                if symmetric:
                    m_m_new, S_m_new, V_m_new = 0.0, 0.0, V_m
                else:
                    assert t_m_cache is not None and w_m is not None
                    r_m = (t_m_cache - w_m) / V_m
                    dot_m = (r_m * lam_m).sum(dim=-1).mean().item()
                    m_m_new = (L * m_m + V_m * dot_m) / (rho * V_m / alpha + L)
                    S_m_new = alpha * (V_m ** 2) * r_m.square().sum(dim=-1).mean().item()
                    if S_m > 1e-9:
                        stein_m = (r_m * xi_m).sum(dim=-1).mean().item() / math.sqrt(S_m)
                        V_m_new = 1.0 / max(rho - alpha * stein_m, 1e-4)
                    else:
                        V_m_new = V_m

                diff = max(
                    abs(m_p_new - m_p), abs(m_m_new - m_m),
                    abs(S_p_new - S_p), abs(S_m_new - S_m),
                    abs(V_p_new - V_p), abs(V_m_new - V_m),
                )

                m_p = damping * m_p_new + (1.0 - damping) * m_p
                m_m = damping * m_m_new + (1.0 - damping) * m_m
                S_p = max(damping * S_p_new + (1.0 - damping) * S_p, 1e-10)
                S_m = 0.0 if symmetric else max(damping * S_m_new + (1.0 - damping) * S_m, 1e-10)
                V_p = damping * V_p_new + (1.0 - damping) * V_p
                V_m = damping * V_m_new + (1.0 - damping) * V_m

                if diff < tol:
                    break
            if diff >= tol:
                print(f"Warning: solve_rs_branch did not converge for alpha={alpha:5.2f} (diff = {diff:.1e})", flush=True)

            state = (m_p, m_m, S_p, S_m, V_p, V_m)
            w_p = m_p * lam_p + math.sqrt(S_p) * xi_p
            w_m = None if symmetric else (m_m * lam_m + math.sqrt(S_m) * xi_m)
            t_p_cache, t_m_cache, moreau_vals = solve_moreau_batch(
                w_p, w_m, V_p, V_m, data, beta, symmetric=symmetric,
                t_p_init=t_p_cache, t_m_init=t_m_cache,
            )
            f_erm = (
                0.5 * rho * (S_p + m_p ** 2 + S_m + m_m ** 2)
                - 0.5 * (S_p / V_p + (0.0 if symmetric else S_m / V_m))
                + alpha * moreau_vals.mean().item()
            )
            E_g = generalization_error(w_p, w_m, data, beta, symmetric=symmetric)
            results.append({
                "alpha": alpha,
                "m_s": 0.5 * m_p,
                "eps": abs(0.5 * m_m),
                "S_p": S_p, "S_m": S_m, "V_p": V_p, "V_m": V_m,
                "f_erm": f_erm, "E_g": E_g, "iters": float(it + 1), "diff": diff,
            })
            if verbose and ((idx_a + 1) % 6 == 0 or idx_a == len(alphas) - 1):
                print(f"  [{tag}] {idx_a + 1:02d}/{len(alphas)} alpha={alpha:5.2f} | eps={abs(0.5 * m_m):.3f} | iters={it + 1} | diff={diff:.1e}", flush=True)
    finally:
        torch.set_num_threads(prev_threads)
    return results


def _rs_branch_worker(args: tuple[Any, ...]) -> list[dict[str, float]]:
    return solve_rs_branch(*args)


def _pack_branch(branch: list[dict[str, float]], prefix: str) -> dict[str, np.ndarray]:
    """Convert a list of RS result dicts (sorted ascending in alpha) to flat arrays."""
    keys = ("m_s", "eps", "S_p", "S_m", "V_p", "V_m", "f_erm", "E_g", "diff")
    return {f"{prefix}_{k}": np.asarray([r[k] for r in branch], dtype=np.float64) for k in keys}


# ==============================================================================
# 3. Finite-d ERM worker (L-BFGS with strong Wolfe line search)
# ==============================================================================

def _erm_worker(args: tuple[Any, ...]) -> tuple[float, bool, dict[str, float]]:
    """Run one finite-d ERM optimization (symmetric or free) on a single CPU core."""
    alpha, d, L, beta, rho, seed, symmetric, informed = args
    torch.set_num_threads(1)

    g = torch.Generator().manual_seed(seed)
    N = max(1, int(round(alpha * d)))

    raw = torch.randn(d, 2, generator=g, dtype=DTYPE)
    Q, _ = torch.linalg.qr(raw, mode="reduced")
    W_star = Q.T * math.sqrt(d)

    X = torch.randn(N, L, d, generator=g, dtype=DTYPE)
    v = torch.randn(N, L, generator=g, dtype=DTYPE)
    lam_s = torch.einsum("nld,kd->nkl", X, W_star) / math.sqrt(d)
    y = (torch.softmax(beta * lam_s, dim=-1).sum(dim=1) * v).sum(dim=-1)

    X_test = torch.randn(2500, L, d, generator=g, dtype=DTYPE)
    lam_st = torch.einsum("nld,kd->nkl", X_test, W_star) / math.sqrt(d)
    A_star_test = torch.softmax(beta * lam_st, dim=-1).sum(dim=1)

    n_heads = 1 if symmetric else 2
    reg_factor = 2.0 if symmetric else 1.0
    if informed and not symmetric:
        W = (0.8 * W_star + 0.05 * torch.randn(2, d, generator=g, dtype=DTYPE)).requires_grad_(True)
    else:
        W = (0.2 * torch.randn(n_heads, d, generator=g, dtype=DTYPE)).requires_grad_(True)

    opt = torch.optim.LBFGS(
        [W], lr=1.0, max_iter=500, tolerance_grad=1e-9,
        tolerance_change=1e-11, history_size=40, line_search_fn="strong_wolfe",
    )

    def eval_loss() -> torch.Tensor:
        lam = torch.einsum("nld,hd->nhl", X, W) / math.sqrt(d)
        A = torch.softmax(beta * lam, dim=-1)
        A_sum = 2.0 * A[:, 0, :] if symmetric else A.sum(dim=1)
        y_hat = (A_sum * v).sum(dim=-1)
        loss = 0.5 * (y_hat - y).square().sum() / d
        reg = 0.5 * rho * reg_factor * W.square().sum() / d
        return loss + reg

    def closure() -> torch.Tensor:
        opt.zero_grad()
        total = eval_loss()
        total.backward()
        return total

    opt.step(closure)

    with torch.no_grad():
        f_erm = eval_loss().item()
        W_full = torch.cat([W, W], dim=0) if symmetric else W
        M = (W_full @ W_star.T) / d
        C = (W_full @ W_full.T) / d
        S = C - M @ M.T

        m_s = M.mean().item()
        eps = 0.25 * abs((M[0, 0] + M[1, 1] - M[0, 1] - M[1, 0]).item())
        S_m = 0.5 * (S[0, 0] + S[1, 1] - 2.0 * S[0, 1]).item()

        lam_t = torch.einsum("nld,hd->nhl", X_test, W_full) / math.sqrt(d)
        A_t = torch.softmax(beta * lam_t, dim=-1).sum(dim=1)
        E_g = 0.5 * (A_t - A_star_test).square().sum(dim=-1).mean().item()

    return (alpha, symmetric, {"m_s": m_s, "eps": eps, "S_m": S_m, "f_erm": f_erm, "E_g": E_g})


# ==============================================================================
# 4. High-level experiments (Phase 2)
# ==============================================================================

def run_rs_phase_diagram_1d(
    params: dict[str, Any] | None = None,
    save_name: str = "rs_phase_diagram_1d",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Compute the 1D RS phase diagram (symmetric vs specialized branch) for Figure 3."""
    _ensure_pythonpath()
    default_alphas = np.unique(np.concatenate([
        np.linspace(0.2, 1.2, 11),    # step 0.1 near alpha_stat
        np.linspace(1.4, 3.0, 9),     # step 0.2 in the rise
        np.linspace(3.5, 6.0, 6),     # step 0.5
        np.linspace(7.0, 12.0, 6),    # step 1.0 on the asymptotic plateau
    ]))[::-1].tolist()
    
    cfg = {
        "L": 3,
        "beta": 2.5,
        "rho": 0.05,
        "M": 4000,
        "alphas": default_alphas,
        "seed": 42,
    }
    if params:
        cfg.update(params)

    t0 = time.perf_counter()
    alphas_desc = np.sort(np.asarray(cfg["alphas"], dtype=np.float64))[::-1]
    print(f"[RS 1D] Solving symmetric & specialized branches ({len(alphas_desc)} alphas)...", flush=True)

    with ProcessPoolExecutor(max_workers=2) as ex:
        fut_sym = ex.submit(_rs_branch_worker, (alphas_desc, cfg["rho"], cfg["beta"], cfg["L"], cfg["M"], True, cfg["seed"], 600, 0.55, 1e-5, True))
        fut_spec = ex.submit(_rs_branch_worker, (alphas_desc, cfg["rho"], cfg["beta"], cfg["L"], cfg["M"], False, cfg["seed"], 600, 0.55, 1e-5, True))
        res_sym = fut_sym.result()[::-1]
        res_spec = fut_spec.result()[::-1]

    arrays = {
        "alphas": alphas_desc[::-1].copy(),
        **_pack_branch(res_sym, "sym"),
        **_pack_branch(res_spec, "spec"),
    }
    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    print(f"[RS 1D] finished in {cfg['runtime_sec']:.1f}s | max_diff_spec={arrays['spec_diff'].max():.1e}")

    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


def run_erm_validation(
    informed: bool = False,
    params: dict[str, Any] | None = None,
    save_name: str | None = None,
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Cross-validate RS predictions against finite-d ERM (L-BFGS) for Figures 4 & 5."""
    _ensure_pythonpath()
    cfg = {
        "L": 3,
        "beta": 2.5,
        "rho": 0.05,
        "d": 500,
        "M_rs": 4000,
        "alphas_rs": np.unique(np.concatenate([
            np.linspace(0.5, 4.5, 41),
            np.linspace(5.0, 12.0, 15),
        ]))[::-1].tolist(),
        "alpha_spec_range": [0.5, 12.0],
        "n_spec_points": 1200,
        "alphas_sym": [0.5, 1.0, 1.5, 2.0, 2.5, 3.5, 4.5, 5.5, 7.0, 8.5, 10.0, 12.0],
        "n_seeds_sym": 10,
        "informed": informed,
        "n_workers": max(1, (os.cpu_count() or 4) - 4),
        "seed": 42,
    }
    if params:
        cfg.update(params)
    if save_name is None:
        save_name = "erm_validation_informed" if cfg["informed"] else "erm_validation_isotropic"

    t0 = time.perf_counter()
    alphas_rs_desc = np.sort(np.asarray(cfg["alphas_rs"], dtype=np.float64))[::-1]
    alphas_sym = np.asarray(cfg["alphas_sym"], dtype=np.float64)
    d, L, beta, rho = int(cfg["d"]), int(cfg["L"]), float(cfg["beta"]), float(cfg["rho"])
    base_seed = int(cfg["seed"])

    # Génération stratifiée des alpha de la branche libre
    a_min, a_max = map(float, cfg["alpha_spec_range"])
    n_spec = int(cfg["n_spec_points"])
    edges = np.linspace(a_min, a_max, n_spec + 1)
    rng_a = np.random.default_rng(base_seed)
    alphas_spec = rng_a.uniform(edges[:-1], edges[1:])

    n_seeds_sym = int(cfg["n_seeds_sym"])
    tasks = [
        (float(a), d, L, beta, rho, base_seed + 1_000 + i, False, bool(cfg["informed"]))
        for i, a in enumerate(alphas_spec)
    ] + [
        (float(a), d, L, beta, rho, base_seed + 100_000 + 100 * i + s, True, False)
        for i, a in enumerate(alphas_sym) for s in range(n_seeds_sym)
    ]

    raw_spec: list[tuple[float, dict[str, float]]] = []
    raw_sym: dict[float, list[dict[str, float]]] = {float(a): [] for a in alphas_sym}

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    n_workers = min(int(cfg.get("n_workers", 12)), 20)

    print(
        f"[ERM informed={cfg['informed']}] Running RS + {len(tasks)} ERM tasks "
        f"({n_spec} free, {len(alphas_sym) * n_seeds_sym} sym) on {n_workers} CPU procs...",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=n_workers)
    try:
        for done, (a, sym, metrics) in enumerate(pool.imap_unordered(_erm_worker, tasks), 1):
            if sym:
                raw_sym[a].append(metrics)
            else:
                raw_spec.append((a, metrics))
            if done % 25 == 0 or done == len(tasks):
                print(f"  ERM progress: {done}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    finally:
        pool.terminate()
        pool.join()

    # Tri par alpha croissant pour les résultats de la branche libre
    raw_spec.sort(key=lambda item: item[0])

    rs_keys = ("m_s", "eps", "S_p", "S_m", "V_p", "V_m", "f_erm", "E_g", "diff")
    rs_arrays: dict[str, np.ndarray] = {}

    # Réutilisation directe de rs_phase_diagram_1d si disponible et compatible
    rs_path = Path(raw_dir) / "rs_phase_diagram_1d.npz"
    reused_rs = False
    if rs_path.exists():
        rs_1d, rs_cfg = load_experiment("rs_phase_diagram_1d", raw_dir=raw_dir)
        same_params = (
            int(rs_cfg.get("L", -1)) == L
            and abs(float(rs_cfg.get("beta", -1.0)) - beta) < 1e-12
            and abs(float(rs_cfg.get("rho", -1.0)) - rho) < 1e-12
        )
        if same_params:
            mask = (rs_1d["alphas"] >= a_min - 1e-9) & (rs_1d["alphas"] <= a_max + 1e-9)
            rs_arrays["alphas_rs"] = rs_1d["alphas"][mask].copy()
            for prefix in ("sym", "spec"):
                for k in rs_keys:
                    rs_arrays[f"rs_{prefix}_{k}"] = rs_1d[f"{prefix}_{k}"][mask].copy()
            reused_rs = True
            print(f"  Reused RS branches from rs_phase_diagram_1d.npz ({mask.sum()} alphas)", flush=True)

    if not reused_rs:
        print(f"  Computing RS branches on 2 CPU procs ({time.perf_counter() - t0:.1f}s)...", flush=True)
        with ProcessPoolExecutor(max_workers=2) as ex:
            fut_sym = ex.submit(_rs_branch_worker, (alphas_rs_desc, rho, beta, L, int(cfg["M_rs"]), True, base_seed))
            fut_spec = ex.submit(_rs_branch_worker, (alphas_rs_desc, rho, beta, L, int(cfg["M_rs"]), False, base_seed))
            rs_sym = fut_sym.result()[::-1]
            rs_spec = fut_spec.result()[::-1]
        rs_arrays = {
            "alphas_rs": alphas_rs_desc[::-1].copy(),
            **_pack_branch(rs_sym, "rs_sym"),
            **_pack_branch(rs_spec, "rs_spec"),
        }
        print(f"  RS branches done ({time.perf_counter() - t0:.1f}s)", flush=True)

    arrays: dict[str, np.ndarray] = {
        **rs_arrays,
        "alphas_spec": np.asarray([a for a, _ in raw_spec], dtype=np.float64),
        "alphas_sym": alphas_sym,
    }

    for k in ("m_s", "eps", "S_m", "f_erm", "E_g"):
        arrays[f"emp_spec_{k}"] = np.asarray([m[k] for _, m in raw_spec], dtype=np.float64)

    for k in ("m_s", "f_erm", "E_g"):
        all_vals = np.asarray(
            [[r[k] for r in raw_sym[float(a)]] for a in alphas_sym],
            dtype=np.float64,
        )
        arrays[f"emp_sym_{k}_all"] = all_vals
        arrays[f"emp_sym_{k}_mean"] = all_vals.mean(axis=1)
        arrays[f"emp_sym_{k}_std"] = all_vals.std(axis=1)

    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    print(f"[ERM informed={cfg['informed']}] finished in {cfg['runtime_sec']:.1f}s")
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


def run_phase_diagram_2d(
    params: dict[str, Any] | None = None,
    save_name: str = "rs_phase_diagram_2d",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Compute the 2D static RS phase diagram in the (alpha, beta) plane (Figure 6)."""
    _ensure_pythonpath()
    default_alphas = np.concatenate([
        np.linspace(14.0, 5.0, 10),
        np.linspace(4.5, 0.5, 25),
    ]).tolist()
    cfg = {
        "rho": 0.05,
        "L": 3,
        "M": 3000,
        "alphas": default_alphas,
        "betas": [0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.2, 2.5, 3.0, 3.5, 4.0, 4.5],
        "n_workers": max(1, (os.cpu_count() or 4) - 4),
        "seed": 42,
    }
    if params:
        cfg.update(params)

    t0 = time.perf_counter()
    alphas_desc = np.sort(np.asarray(cfg["alphas"], dtype=np.float64))[::-1]
    betas = np.asarray(cfg["betas"], dtype=np.float64)
    tasks = [(float(b), sym) for b in betas for sym in (True, False)]
    n_w = min(int(cfg["n_workers"]), len(tasks))
    print(f"[RS 2D] {len(betas)} betas x {len(alphas_desc)} alphas on {n_w} CPU procs...", flush=True)

    raw = {}
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        futs = {
            ex.submit(_rs_branch_worker, (alphas_desc, cfg["rho"], b, cfg["L"], cfg["M"], sym, cfg["seed"])): (b, sym)
            for (b, sym) in tasks
        }
        for done, fut in enumerate(as_completed(futs), 1):
            b_val, sym_val = futs[fut]
            raw[(b_val, sym_val)] = fut.result()
            tag = "SYM " if sym_val else "SPEC"
            max_d = max(r["diff"] for r in raw[(b_val, sym_val)])
            print(f"  ({done:02d}/{len(tasks)}) beta={b_val:4.2f} [{tag}] max_diff={max_d:.1e} ({time.perf_counter() - t0:.1f}s)", flush=True)

    n_b, n_a = len(betas), len(alphas_desc)
    keys = ("m_s", "eps", "S_p", "S_m", "V_p", "V_m", "f_erm", "E_g", "diff")
    arrays: dict[str, np.ndarray] = {
        "alphas": alphas_desc[::-1].copy(),
        "betas": betas,
    }
    for prefix, sym_flag in (("sym", True), ("spec", False)):
        for k in keys:
            mat = np.zeros((n_b, n_a), dtype=np.float64)
            for i, b in enumerate(betas):
                branch_asc = raw[(float(b), sym_flag)][::-1]
                mat[i, :] = [r[k] for r in branch_asc]
            arrays[f"{prefix}_{k}"] = mat

    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


def run_L_study_rs(
    params: dict[str, Any] | None = None,
    save_name: str = "rs_L_study",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Study the effect of sequence length L on the RS phase transition (Figure 7)."""
    _ensure_pythonpath()
    default_alphas = np.concatenate([
        np.linspace(12.0, 5.0, 8),
        np.linspace(4.5, 0.5, 21),
    ]).tolist()
    cfg = {
        "Ls": [2, 3, 5, 10],
        "rho": 0.05,
        "beta": 2.5,
        "M": 4000,
        "alphas": default_alphas,
        "n_workers": 8,
        "seed": 42,
    }
    if params:
        cfg.update(params)

    t0 = time.perf_counter()
    alphas_desc = np.sort(np.asarray(cfg["alphas"], dtype=np.float64))[::-1]
    Ls = [int(L) for L in cfg["Ls"]]
    tasks = [(L_val, sym) for L_val in Ls for sym in (True, False)]
    n_w = min(int(cfg["n_workers"]), len(tasks), max(1, (os.cpu_count() or 4) - 4))
    print(f"[RS L-study] Ls={Ls} x {len(alphas_desc)} alphas on {n_w} CPU procs...", flush=True)

    raw = {}
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        futs = {
            ex.submit(_rs_branch_worker, (alphas_desc, cfg["rho"], cfg["beta"], L_val, cfg["M"], sym, cfg["seed"])): (L_val, sym)
            for (L_val, sym) in tasks
        }
        for fut in as_completed(futs):
            L_val, sym_val = futs[fut]
            raw[(L_val, sym_val)] = fut.result()
            tag = "SYM " if sym_val else "SPEC"
            max_d = max(r["diff"] for r in raw[(L_val, sym_val)])
            print(f"  L={L_val:2d} [{tag}] max_diff={max_d:.1e} ({time.perf_counter() - t0:.1f}s)", flush=True)

    arrays: dict[str, np.ndarray] = {
        "alphas": alphas_desc[::-1].copy(),
        "Ls": np.asarray(Ls, dtype=np.int64),
    }
    for L_val in Ls:
        arrays.update(_pack_branch(raw[(L_val, True)][::-1], f"L{L_val}_sym"))
        arrays.update(_pack_branch(raw[(L_val, False)][::-1], f"L{L_val}_spec"))

    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays