"""Phase 3 & 4: Exact discrete-time DMFT solver and finite-d GD/SGD validation.

Implements:
- Softmax attention local forces and exact analytical Jacobian J = dg/dlambda in the (+, -) basis.
- Mixed-precision discrete-time DMFT solver (Volterra + tangent propagation on GPU, float64 coordinate updates).
- Z_2-antithetic Monte-Carlo sampling (Common Random Numbers) and Picard warm-starting.
- Finite-d full-batch GD and mini-batch SGD / Langevin simulations.
- High-level experiment runners for Figures 8-15.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.utils import psd_sqrt, save_experiment

INV_SQRT2 = 1.0 / math.sqrt(2.0)


# ==============================================================================
# 1. Softmax attention forces and exact local Jacobian J = dg / dlambda
# ==============================================================================

def attention_forces_and_jacobian(
    lam_p: torch.Tensor,
    lam_m: torch.Tensor,
    y_star: torch.Tensor,
    v: torch.Tensor,
    beta: float,
    eye_L: torch.Tensor | None = None,
    need_jac: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute forces (g_+, g_-), training loss, and exact local Jacobian J (B, 2L, 2L).

    Parameters
    ----------
    lam_p, lam_m : Tensor (B, L) - local fields in the (+, -) eigenbasis
    y_star       : Tensor (B,)   - teacher target y(X, v)
    v            : Tensor (B, L) - scalar token values v_l
    beta         : float         - inverse softmax temperature
    eye_L        : Tensor (1, L, L), optional - preallocated identity matrix
    need_jac     : bool          - whether to compute J = d(g_+, g_-)/d(lam_+, lam_-)
    """
    lam1 = (lam_p + lam_m) * INV_SQRT2
    lam2 = (lam_p - lam_m) * INV_SQRT2

    A1 = torch.softmax(beta * lam1, dim=-1)
    A2 = torch.softmax(beta * lam2, dim=-1)

    z1 = (A1 * v).sum(dim=-1)
    z2 = (A2 * v).sum(dim=-1)
    Delta = (z1 + z2) - y_star

    dv1 = v - z1.unsqueeze(-1)
    dv2 = v - z2.unsqueeze(-1)

    phi1 = beta * A1 * dv1
    phi2 = beta * A2 * dv2

    D_col = Delta.unsqueeze(-1)
    g1 = D_col * phi1
    g2 = D_col * phi2

    g_p = (g1 + g2) * INV_SQRT2
    g_m = (g1 - g2) * INV_SQRT2
    train_loss = 0.5 * (Delta ** 2).mean()

    if not need_jac:
        return g_p, g_m, train_loss, None

    B, L = lam_p.shape
    if eye_L is None:
        eye_L = torch.eye(L, dtype=lam_p.dtype, device=lam_p.device).unsqueeze(0)
    D_exp = Delta.view(B, 1, 1)
    beta_sq = beta * beta

    dphi1 = beta_sq * (
        eye_L * (A1 * dv1).unsqueeze(-1)
        - (A1.unsqueeze(-1) * A1.unsqueeze(-2)) * (dv1.unsqueeze(-1) + dv1.unsqueeze(-2))
    )
    dphi2 = beta_sq * (
        eye_L * (A2 * dv2).unsqueeze(-1)
        - (A2.unsqueeze(-1) * A2.unsqueeze(-2)) * (dv2.unsqueeze(-1) + dv2.unsqueeze(-2))
    )

    J11 = phi1.unsqueeze(-1) * phi1.unsqueeze(-2) + D_exp * dphi1
    J22 = phi2.unsqueeze(-1) * phi2.unsqueeze(-2) + D_exp * dphi2
    J12 = phi1.unsqueeze(-1) * phi2.unsqueeze(-2)
    J21 = J12.transpose(-1, -2)

    # Orthogonal transform to the (+, -) eigenbasis (Appendix G.2)
    J_pp = 0.5 * (J11 + J22 + J12 + J21)
    J_mm = 0.5 * (J11 + J22 - J12 - J21)
    J_pm = 0.5 * (J11 - J22 - J12 + J21)
    J_mp = J_pm.transpose(-1, -2)

    J = torch.empty((B, 2 * L, 2 * L), dtype=lam_p.dtype, device=lam_p.device)
    J[:, :L, :L] = J_pp
    J[:, :L, L:] = J_pm
    J[:, L:, :L] = J_mp
    J[:, L:, L:] = J_mm

    return g_p, g_m, train_loss, J


def _compute_generalization_error(
    om_p: torch.Tensor,
    om_m: torch.Tensor,
    A_star_sum: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Instantaneous generalization error E_g(t) = 0.5 * E[sum_l (delta A_l(omega(t)))^2]."""
    lam1 = (om_p + om_m) * INV_SQRT2
    lam2 = (om_p - om_m) * INV_SQRT2
    dA = torch.softmax(beta * lam1, dim=-1) + torch.softmax(beta * lam2, dim=-1) - A_star_sum.unsqueeze(1)
    return 0.5 * (dA ** 2).sum(dim=-1).mean(dim=0)


# ==============================================================================
# 2. Exact discrete-time DMFT solver in the (+, -) eigenbasis
# ==============================================================================

def _update_coord_sector(
    M: torch.Tensor,
    B_hat: torch.Tensor,
    d_vec: torch.Tensor,
    m0: float,
    C0: float,
    rho: float,
    dt: float,
    T: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic exact update of (R, m, C) for one eigenmode a in {+, -} (Appendix G.1)."""
    K = d_vec.shape[0]
    dev, dtype = d_vec.device, d_vec.dtype
    fac = 1.0 - rho * dt
    dt_sq = dt * dt

    # 1. Response matrix R (strictly lower triangular)
    R = torch.zeros((K, K), device=dev, dtype=dtype)
    for n in range(K - 1):
        R[n + 1, n] = 1.0
        if n > 0:
            R[n + 1, :n] = fac * R[n, :n] + dt * (M[n, 1:n + 1] @ R[1:n + 1, :n])

    # 2. Signal overlap m and signal drift mu
    m = torch.zeros((K,), device=dev, dtype=dtype)
    m[0] = m0
    for n in range(K - 1):
        m[n + 1] = fac * m[n] + dt * d_vec[n]
    mu = d_vec - (M @ m)

    # 3. Two-time correlation matrix C
    C = torch.zeros((K, K), device=dev, dtype=dtype)
    C[0, 0] = C0
    for n in range(K - 1):
        mem_term = dt * (M[n, :n + 1] @ C[:n + 1, :n + 1])
        noise_term = dt_sq * (R[:n + 1, :n + 1] @ B_hat[n, :n + 1])
        c_row = fac * C[n, :n + 1] + dt * mu[n] * m[:n + 1] + mem_term + noise_term
        C[n + 1, :n + 1] = c_row
        C[:n + 1, n + 1] = c_row

        mem_diag = dt * torch.dot(M[n, :n + 1], C[:n + 1, n + 1])
        noise_diag = dt_sq * torch.dot(R[n + 1, :n + 1], B_hat[n, :n + 1])
        C[n + 1, n + 1] = fac * C[n, n + 1] + dt * mu[n] * m[n + 1] + mem_diag + noise_diag + 2.0 * T * dt

    return R, m, C


@torch.no_grad()
def solve_dmft(
    alpha: float,
    rho: float = 0.05,
    T: float = 0.0,
    beta: float = 2.5,
    L: int = 3,
    dt: float = 0.04,
    K: int = 100,
    sigma0: float = 0.5,
    eps0: float = 0.05,
    m_s0: float = 0.0,
    M_mc: int = 2000,
    chunk_size: int | None = None,
    max_iter: int = 60,
    damping: float = 0.35,
    tol: float = 1e-4,
    seed: int = 42,
    device: str = "cuda",
    init_state: dict[str, np.ndarray] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Solve the exact discrete-time DMFT equations via damped Picard iteration."""
    t_start = time.perf_counter()
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    mc_dtype = torch.float32 if dev.type == "cuda" else torch.float64
    coord_dtype = torch.float64

    if chunk_size is None:
        if dev.type == "cuda":
            # Cap (G_p_buf + G_m_buf) at ~4.0 GB to prevent Windows WDDM spilling to system RAM
            bytes_per_sample = 2 * K * K * L * (2 * L) * 4
            chunk_size = max(125, min(4000, int(4_000_000_000 // bytes_per_sample)))
        else:
            chunk_size = 250

    # Fixed Z_2-antithetic Monte-Carlo disorder (Common Random Numbers)
    gen = torch.Generator(device=dev).manual_seed(seed)
    half = M_mc // 2
    M_mc = 2 * half

    lp_h = torch.randn((half, L), generator=gen, device=dev, dtype=mc_dtype)
    lm_h = torch.randn((half, L), generator=gen, device=dev, dtype=mc_dtype)
    v_h = torch.randn((half, L), generator=gen, device=dev, dtype=mc_dtype)
    Zp_h = torch.randn((half, K, L), generator=gen, device=dev, dtype=mc_dtype)
    Zm_h = torch.randn((half, K, L), generator=gen, device=dev, dtype=mc_dtype)

    lam_star_p = torch.cat([lp_h, lp_h], dim=0)
    lam_star_m = torch.cat([lm_h, lm_h], dim=0)
    v = torch.cat([v_h, v_h], dim=0)
    Z_p = torch.cat([Zp_h, Zp_h], dim=0)
    Z_m = torch.cat([Zm_h, -Zm_h], dim=0)

    lam_star_1 = (lam_star_p + lam_star_m) * INV_SQRT2
    lam_star_2 = (lam_star_p - lam_star_m) * INV_SQRT2
    A_star_sum = torch.softmax(beta * lam_star_1, dim=-1) + torch.softmax(beta * lam_star_2, dim=-1)
    y_star = (A_star_sum * v).sum(dim=-1)

    eye_L = torch.eye(L, dtype=mc_dtype, device=dev).unsqueeze(0)

    # Initial macroscopic conditions (float64)
    m_p0 = 2.0 * m_s0
    m_m0 = 2.0 * eps0
    C_p0 = sigma0 ** 2 + m_p0 ** 2
    C_m0 = sigma0 ** 2 + m_m0 ** 2

    if init_state is not None and init_state["R_p"].shape == (K, K):
        R_p = torch.as_tensor(init_state["R_p"], device=dev, dtype=coord_dtype).clone()
        R_m = torch.as_tensor(init_state["R_m"], device=dev, dtype=coord_dtype).clone()
        m_p = torch.as_tensor(2.0 * init_state["m_s"], device=dev, dtype=coord_dtype).clone()
        m_m = torch.as_tensor(2.0 * init_state["eps"], device=dev, dtype=coord_dtype).clone()
        C_p = torch.as_tensor(init_state["C_p"], device=dev, dtype=coord_dtype).clone()
        C_m = torch.as_tensor(init_state["C_m"], device=dev, dtype=coord_dtype).clone()
    else:
        decay_init = max(0.0, 1.0 - (rho + 0.5 * alpha) * dt)
        idx = torch.arange(K, device=dev)
        diff_idx = idx.unsqueeze(1) - idx.unsqueeze(0) - 1  # n - m - 1
        mask_lt = diff_idx >= 0
        R_p = torch.zeros((K, K), device=dev, dtype=coord_dtype)
        R_p[mask_lt] = decay_init ** diff_idx[mask_lt].to(coord_dtype)
        R_m = R_p.clone()
        m_p = torch.full((K,), m_p0, device=dev, dtype=coord_dtype)
        m_m = torch.full((K,), m_m0, device=dev, dtype=coord_dtype)
        C_p = torch.full((K, K), C_p0, device=dev, dtype=coord_dtype)
        C_m = torch.full((K, K), C_m0, device=dev, dtype=coord_dtype)

    history_err: list[float] = []
    n_chunks = (M_mc + chunk_size - 1) // chunk_size

    M_p = torch.zeros((K, K), device=dev, dtype=coord_dtype)
    M_m = torch.zeros((K, K), device=dev, dtype=coord_dtype)
    B_p = torch.zeros((K, K), device=dev, dtype=coord_dtype)
    B_m = torch.zeros((K, K), device=dev, dtype=coord_dtype)
    E_train = torch.zeros((K,), device=dev, dtype=coord_dtype)

    max_B = min(chunk_size, M_mc)
    g_p_buf = torch.empty((max_B, K, L), device=dev, dtype=mc_dtype)
    g_m_buf = torch.empty((max_B, K, L), device=dev, dtype=mc_dtype)
    G_p_buf = torch.zeros((K, K, max_B, L, 2 * L), device=dev, dtype=mc_dtype)
    G_m_buf = torch.zeros((K, K, max_B, L, 2 * L), device=dev, dtype=mc_dtype)
    M_p_c = torch.zeros((K, K), device=dev, dtype=mc_dtype)
    M_m_c = torch.zeros((K, K), device=dev, dtype=mc_dtype)
    E_tr_c = torch.empty((K,), device=dev, dtype=mc_dtype)

    for it in range(1, max_iter + 1):
        S_p = C_p - torch.outer(m_p, m_p)
        S_m = C_m - torch.outer(m_m, m_m)
        L_Sp = psd_sqrt(S_p).to(mc_dtype)
        L_Sm = psd_sqrt(S_m).to(mc_dtype)

        R_p_mc = R_p.to(mc_dtype)
        R_m_mc = R_m.to(mc_dtype)
        m_p_mc = m_p.to(mc_dtype)
        m_m_mc = m_m.to(mc_dtype)

        B_p.zero_()
        B_m.zero_()
        M_p.zero_()
        M_m.zero_()
        d_p = torch.zeros((K,), device=dev, dtype=coord_dtype)
        d_m = torch.zeros((K,), device=dev, dtype=coord_dtype)
        E_train.zero_()

        for c_idx in range(n_chunks):
            i0 = c_idx * chunk_size
            i1 = min(M_mc, i0 + chunk_size)
            B = i1 - i0
            weight = B / float(M_mc)

            lp_s = lam_star_p[i0:i1]
            lm_s = lam_star_m[i0:i1]
            ys_c = y_star[i0:i1]
            v_c = v[i0:i1]

            om_p = m_p_mc.view(1, K, 1) * lp_s.unsqueeze(1) + torch.einsum("nk,bkl->bnl", L_Sp, Z_p[i0:i1])
            om_m = m_m_mc.view(1, K, 1) * lm_s.unsqueeze(1) + torch.einsum("nk,bkl->bnl", L_Sm, Z_m[i0:i1])

            g_p_all = g_p_buf[:B]
            g_m_all = g_m_buf[:B]
            G_p = G_p_buf[:, :, :B]
            G_m = G_m_buf[:, :, :B]

            for n in range(K):
                if n == 0:
                    lam_p_n = om_p[:, 0, :]
                    lam_m_n = om_m[:, 0, :]
                else:
                    mem_p = torch.einsum("k,bkl->bl", R_p_mc[n, :n], g_p_all[:, :n, :])
                    mem_m = torch.einsum("k,bkl->bl", R_m_mc[n, :n], g_m_all[:, :n, :])
                    lam_p_n = om_p[:, n, :] - dt * mem_p
                    lam_m_n = om_m[:, n, :] - dt * mem_m

                gp_n, gm_n, loss_n, J_n = attention_forces_and_jacobian(
                    lam_p_n, lam_m_n, ys_c, v_c, beta, eye_L=eye_L, need_jac=True
                )
                assert J_n is not None
                g_p_all[:, n, :] = gp_n
                g_m_all[:, n, :] = gm_n
                E_tr_c[n] = loss_n

                G_p[n, n] = J_n[:, :L, :]
                G_m[n, n] = J_n[:, L:, :]
                if n > 0:
                    S_p_n = (R_p_mc[n, :n] @ G_p_buf[:n].view(n, -1)).view(K, max_B, L, 2 * L)[:n, :B]
                    S_m_n = (R_m_mc[n, :n] @ G_m_buf[:n].view(n, -1)).view(K, max_B, L, 2 * L)[:n, :B]
                    S_nm = torch.cat([S_p_n, S_m_n], dim=2)
                    G_new = -dt * torch.matmul(J_n.unsqueeze(0), S_nm)
                    G_p[n, :n] = G_new[:, :, :L, :]
                    G_m[n, :n] = G_new[:, :, L:, :]

                diag_p = torch.diagonal(G_p[n, :n + 1, :, :, :L], dim1=-2, dim2=-1)
                diag_m = torch.diagonal(G_m[n, :n + 1, :, :, L:], dim1=-2, dim2=-1)
                M_p_c[n, :n + 1] = diag_p.sum(dim=-1).mean(dim=1)
                M_m_c[n, :n + 1] = diag_m.sum(dim=-1).mean(dim=1)

            M_p += (-alpha * weight) * M_p_c.to(coord_dtype)
            M_m += (-alpha * weight) * M_m_c.to(coord_dtype)
            E_train += weight * E_tr_c.to(coord_dtype)
            B_p += (alpha * weight / float(B)) * torch.einsum("bnl,bml->nm", g_p_all, g_p_all).to(coord_dtype)
            B_m += (alpha * weight / float(B)) * torch.einsum("bnl,bml->nm", g_m_all, g_m_all).to(coord_dtype)
            d_p += (-alpha * weight / float(B)) * torch.einsum("bnl,bl->n", g_p_all, lp_s).to(coord_dtype)
            d_m += (-alpha * weight / float(B)) * torch.einsum("bnl,bl->n", g_m_all, lm_s).to(coord_dtype)

            del om_p, om_m

        # Coordinate sector update (exact float64)
        R_p_new, m_p_new, C_p_new = _update_coord_sector(M_p, B_p, d_p, m_p0, C_p0, rho, dt, T=T)
        R_m_new, m_m_new, C_m_new = _update_coord_sector(M_m, B_m, d_m, m_m0, C_m0, rho, dt, T=T)

        err = max(
            (C_p_new - C_p).abs().max().item(),
            (C_m_new - C_m).abs().max().item(),
            (R_p_new - R_p).abs().max().item(),
            (R_m_new - R_m).abs().max().item(),
            (m_p_new - m_p).abs().max().item(),
            (m_m_new - m_m).abs().max().item(),
        )
        history_err.append(err)

        R_p = (1.0 - damping) * R_p + damping * R_p_new
        R_m = (1.0 - damping) * R_m + damping * R_m_new
        m_p = (1.0 - damping) * m_p + damping * m_p_new
        m_m = (1.0 - damping) * m_m + damping * m_m_new
        C_p = (1.0 - damping) * C_p + damping * C_p_new
        C_m = (1.0 - damping) * C_m + damping * C_m_new

        if verbose and (it == 1 or it % 10 == 0 or err < tol):
            elapsed = time.perf_counter() - t_start
            print(
                f"[DMFT alpha={alpha:.2f}] iter {it:02d} | err={err:.2e} | "
                f"m_s(T)={0.5 * m_p[-1].item():.4f} | eps(T)={0.5 * m_m[-1].item():.4f} | {elapsed:.1f}s"
            )

        if err < tol:
            break

    del G_p_buf, G_m_buf, g_p_buf, g_m_buf

    # Compute exact generalization error once at convergence
    L_Sp = psd_sqrt(C_p - torch.outer(m_p, m_p)).to(mc_dtype)
    L_Sm = psd_sqrt(C_m - torch.outer(m_m, m_m)).to(mc_dtype)
    m_p_mc, m_m_mc = m_p.to(mc_dtype), m_m.to(mc_dtype)
    E_gen = torch.zeros((K,), device=dev, dtype=coord_dtype)
    for c_idx in range(n_chunks):
        i0 = c_idx * chunk_size
        i1 = min(M_mc, i0 + chunk_size)
        weight = (i1 - i0) / float(M_mc)
        om_p = m_p_mc.view(1, K, 1) * lam_star_p[i0:i1].unsqueeze(1) + torch.einsum("nk,bkl->bnl", L_Sp, Z_p[i0:i1])
        om_m = m_m_mc.view(1, K, 1) * lam_star_m[i0:i1].unsqueeze(1) + torch.einsum("nk,bkl->bnl", L_Sm, Z_m[i0:i1])
        E_gen += weight * _compute_generalization_error(om_p, om_m, A_star_sum[i0:i1], beta).to(coord_dtype)

    res = {
        "params": dict(
            alpha=alpha, rho=rho, T=T, beta=beta, L=L, dt=dt, K=K,
            sigma0=sigma0, eps0=eps0, m_s0=m_s0, M_mc=M_mc,
        ),
        "t": np.arange(K, dtype=np.float64) * dt,
        "m_s": (0.5 * m_p).cpu().numpy(),
        "eps": (0.5 * m_m).cpu().numpy(),
        "C_p": C_p.cpu().numpy(),
        "C_m": C_m.cpu().numpy(),
        "R_p": R_p.cpu().numpy(),
        "R_m": R_m.cpu().numpy(),
        "M_p": M_p.cpu().numpy(),
        "M_m": M_m.cpu().numpy(),
        "B_p": B_p.cpu().numpy(),
        "B_m": B_m.cpu().numpy(),
        "E_train": E_train.cpu().numpy(),
        "E_gen": E_gen.cpu().numpy(),
        "history_err": np.asarray(history_err, dtype=np.float64),
        "runtime_sec": round(time.perf_counter() - t_start, 2),
    }
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res


# ==============================================================================
# 3. Finite-d microscopic simulations: full-batch GD and mini-batch SGD
# ==============================================================================

@torch.no_grad()
def run_finite_d_gd(
    alpha: float,
    d: int = 500,
    rho: float = 0.05,
    beta: float = 2.5,
    L: int = 3,
    dt: float = 0.04,
    K: int = 100,
    sigma0: float = 0.5,
    eps0: float = 0.05,
    m_s0: float = 0.0,
    n_seeds: int = 5,
    N_test: int = 4000,
    seed_offset: int = 100,
    device: str = "cuda",
    force_fp64: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run full-batch explicit Euler GD on a quenched dataset of size N = round(alpha * d)."""
    t_start = time.perf_counter()
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    dtype = torch.float64 if (dev.type == "cpu" or force_fp64) else torch.float32
    N = int(round(alpha * d))
    inv_sqrt_d = 1.0 / math.sqrt(d)

    all_ms = np.zeros((n_seeds, K), dtype=np.float64)
    all_eps = np.zeros((n_seeds, K), dtype=np.float64)
    all_Cp_diag = np.zeros((n_seeds, K), dtype=np.float64)
    all_Cm_diag = np.zeros((n_seeds, K), dtype=np.float64)
    all_Etrain = np.zeros((n_seeds, K), dtype=np.float64)
    all_Egen = np.zeros((n_seeds, K), dtype=np.float64)

    for s in range(n_seeds):
        gen = torch.Generator(device=dev).manual_seed(seed_offset + s)

        W_star = torch.randn((d, 2), generator=gen, device=dev, dtype=dtype)
        Q_orth, _ = torch.linalg.qr(W_star)
        W_star = Q_orth * math.sqrt(d)
        w1_s, w2_s = W_star[:, 0], W_star[:, 1]

        X = torch.randn((N, L, d), generator=gen, device=dev, dtype=dtype)
        v = torch.randn((N, L), generator=gen, device=dev, dtype=dtype)
        lam_star = torch.einsum("nld,dk->nlk", X, W_star) * inv_sqrt_d
        y_star = (torch.softmax(beta * lam_star, dim=1).sum(dim=-1) * v).sum(dim=-1)

        X_te = torch.randn((N_test, L, d), generator=gen, device=dev, dtype=dtype)
        lam_star_te = torch.einsum("nld,dk->nlk", X_te, W_star) * inv_sqrt_d
        A_star_sum_te = torch.softmax(beta * lam_star_te, dim=1).sum(dim=-1)

        Z = torch.randn((d, 2), generator=gen, device=dev, dtype=dtype)
        Z = Z - (W_star @ (W_star.T @ Z)) / float(d)
        Z = Z / torch.sqrt((Z ** 2).mean(dim=0, keepdim=True))

        w1 = m_s0 * (w1_s + w2_s) + eps0 * (w1_s - w2_s) + sigma0 * Z[:, 0]
        w2 = m_s0 * (w1_s + w2_s) - eps0 * (w1_s - w2_s) + sigma0 * Z[:, 1]
        W = torch.stack([w1, w2], dim=1)

        for n in range(K):
            M_ov = (W.T @ W_star) / float(d)
            C_mat = (W.T @ W) / float(d)
            all_ms[s, n] = 0.25 * (M_ov[0, 0] + M_ov[1, 1] + M_ov[0, 1] + M_ov[1, 0]).item()
            all_eps[s, n] = 0.25 * abs((M_ov[0, 0] + M_ov[1, 1] - M_ov[0, 1] - M_ov[1, 0]).item())
            all_Cp_diag[s, n] = (0.5 * (C_mat[0, 0] + C_mat[1, 1]) + C_mat[0, 1]).item()
            all_Cm_diag[s, n] = (0.5 * (C_mat[0, 0] + C_mat[1, 1]) - C_mat[0, 1]).item()

            lam_te = torch.einsum("nld,dh->nlh", X_te, W) * inv_sqrt_d
            A_sum_te = torch.softmax(beta * lam_te, dim=1).sum(dim=-1)
            all_Egen[s, n] = 0.5 * ((A_sum_te - A_star_sum_te) ** 2).sum(dim=-1).mean().item()

            lam = torch.einsum("nld,dh->nlh", X, W) * inv_sqrt_d
            A = torch.softmax(beta * lam, dim=1)
            z = (A * v.unsqueeze(-1)).sum(dim=1)
            Delta = z.sum(dim=-1) - y_star
            all_Etrain[s, n] = 0.5 * (Delta ** 2).mean().item()

            if n < K - 1:
                g = beta * Delta.view(N, 1, 1) * A * (v.unsqueeze(-1) - z.unsqueeze(1))
                grad_data = torch.einsum("nlh,nld->dh", g, X) * inv_sqrt_d
                W = (1.0 - rho * dt) * W - dt * grad_data

        if verbose:
            print(
                f"[GD d={d}, alpha={alpha:.2f}] seed {s + 1}/{n_seeds} | "
                f"m_s(T)={all_ms[s, -1]:.4f} | eps(T)={all_eps[s, -1]:.4f} | E_g(T)={all_Egen[s, -1]:.4f}"
            )

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "params": dict(
            alpha=alpha, d=d, rho=rho, beta=beta, L=L, dt=dt, K=K,
            sigma0=sigma0, eps0=eps0, m_s0=m_s0, n_seeds=n_seeds,
        ),
        "t": np.arange(K, dtype=np.float64) * dt,
        "m_s": all_ms,
        "eps": all_eps,
        "C_p_diag": all_Cp_diag,
        "C_m_diag": all_Cm_diag,
        "E_train": all_Etrain,
        "E_gen": all_Egen,
        "runtime_sec": round(time.perf_counter() - t_start, 2),
    }


@torch.no_grad()
def run_finite_d_sgd(
    alpha: float,
    batch_frac: float = 0.2,
    T: float = 0.0,
    d: int = 500,
    rho: float = 0.05,
    beta: float = 2.5,
    L: int = 3,
    dt: float = 0.02,
    K: int = 200,
    sigma0: float = 0.5,
    eps0: float = 0.05,
    m_s0: float = 0.0,
    n_seeds: int = 8,
    N_test: int = 4000,
    seed_offset: int = 300,
    device: str = "cuda",
    force_fp64: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run mini-batch SGD (and/or Langevin noise T >= 0) at finite d with matched physical time t = n * dt."""
    t_start = time.perf_counter()
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    dtype = torch.float64 if (dev.type == "cpu" or force_fp64) else torch.float32
    N = int(round(alpha * d))
    B_mb = N if batch_frac >= 1.0 else max(1, int(round(batch_frac * N)))
    mb_scale = float(N) / float(B_mb)
    inv_sqrt_d = 1.0 / math.sqrt(d)
    noise_std = math.sqrt(2.0 * T * dt) if T > 0.0 else 0.0

    all_ms = np.zeros((n_seeds, K), dtype=np.float64)
    all_eps = np.zeros((n_seeds, K), dtype=np.float64)
    all_Etrain = np.zeros((n_seeds, K), dtype=np.float64)
    all_Egen = np.zeros((n_seeds, K), dtype=np.float64)

    for s in range(n_seeds):
        gen = torch.Generator(device=dev).manual_seed(seed_offset + s)

        W_star = torch.randn((d, 2), generator=gen, device=dev, dtype=dtype)
        Q_orth, _ = torch.linalg.qr(W_star)
        W_star = Q_orth * math.sqrt(d)
        w1_s, w2_s = W_star[:, 0], W_star[:, 1]

        X = torch.randn((N, L, d), generator=gen, device=dev, dtype=dtype)
        v = torch.randn((N, L), generator=gen, device=dev, dtype=dtype)
        lam_star = torch.einsum("nld,dk->nlk", X, W_star) * inv_sqrt_d
        y_star = (torch.softmax(beta * lam_star, dim=1).sum(dim=-1) * v).sum(dim=-1)

        X_te = torch.randn((N_test, L, d), generator=gen, device=dev, dtype=dtype)
        lam_star_te = torch.einsum("nld,dk->nlk", X_te, W_star) * inv_sqrt_d
        A_star_sum_te = torch.softmax(beta * lam_star_te, dim=1).sum(dim=-1)

        Z = torch.randn((d, 2), generator=gen, device=dev, dtype=dtype)
        Z = Z - (W_star @ (W_star.T @ Z)) / float(d)
        Z = Z / torch.sqrt((Z ** 2).mean(dim=0, keepdim=True))

        w1 = m_s0 * (w1_s + w2_s) + eps0 * (w1_s - w2_s) + sigma0 * Z[:, 0]
        w2 = m_s0 * (w1_s + w2_s) - eps0 * (w1_s - w2_s) + sigma0 * Z[:, 1]
        W = torch.stack([w1, w2], dim=1)

        for n in range(K):
            M_ov = (W.T @ W_star) / float(d)
            all_ms[s, n] = 0.25 * (M_ov[0, 0] + M_ov[1, 1] + M_ov[0, 1] + M_ov[1, 0]).item()
            all_eps[s, n] = 0.25 * abs((M_ov[0, 0] + M_ov[1, 1] - M_ov[0, 1] - M_ov[1, 0]).item())

            lam_te = torch.einsum("nld,dh->nlh", X_te, W) * inv_sqrt_d
            A_sum_te = torch.softmax(beta * lam_te, dim=1).sum(dim=-1)
            all_Egen[s, n] = 0.5 * ((A_sum_te - A_star_sum_te) ** 2).sum(dim=-1).mean().item()

            lam_full = torch.einsum("nld,dh->nlh", X, W) * inv_sqrt_d
            A_full = torch.softmax(beta * lam_full, dim=1)
            z_full = (A_full * v.unsqueeze(-1)).sum(dim=1)
            Delta_full = z_full.sum(dim=-1) - y_star
            all_Etrain[s, n] = 0.5 * (Delta_full ** 2).mean().item()

            if n < K - 1:
                if B_mb < N:
                    idx = torch.randint(0, N, (B_mb,), generator=gen, device=dev)
                    X_b, v_b, y_b = X[idx], v[idx], y_star[idx]
                    lam_b = torch.einsum("nld,dh->nlh", X_b, W) * inv_sqrt_d
                    A_b = torch.softmax(beta * lam_b, dim=1)
                    z_b = (A_b * v_b.unsqueeze(-1)).sum(dim=1)
                    Delta_b = z_b.sum(dim=-1) - y_b
                    g_b = beta * Delta_b.view(B_mb, 1, 1) * A_b * (v_b.unsqueeze(-1) - z_b.unsqueeze(1))
                    grad_data = mb_scale * torch.einsum("nlh,nld->dh", g_b, X_b) * inv_sqrt_d
                else:
                    g_full = beta * Delta_full.view(N, 1, 1) * A_full * (v.unsqueeze(-1) - z_full.unsqueeze(1))
                    grad_data = torch.einsum("nlh,nld->dh", g_full, X) * inv_sqrt_d

                W = (1.0 - rho * dt) * W - dt * grad_data
                if noise_std > 0.0:
                    W = W + noise_std * torch.randn(W.shape, generator=gen, device=dev, dtype=dtype)

    elapsed = round(time.perf_counter() - t_start, 2)
    if verbose:
        print(
            f"[SGD d={d}, alpha={alpha:.1f}, frac={batch_frac:.2f}, T={T:.3f}] "
            f"eps(T)={all_eps[:, -1].mean():.4f}+/-{all_eps[:, -1].std():.4f} | "
            f"E_g(T)={all_Egen[:, -1].mean():.4f}+/-{all_Egen[:, -1].std():.4f} | {elapsed:.1f}s"
        )

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "params": dict(
            alpha=alpha, batch_frac=batch_frac, T=T, d=d, rho=rho, beta=beta,
            L=L, dt=dt, K=K, eps0=eps0, n_seeds=n_seeds,
        ),
        "t": np.arange(K, dtype=np.float64) * dt,
        "m_s": all_ms,
        "eps": all_eps,
        "E_train": all_Etrain,
        "E_gen": all_Egen,
        "runtime_sec": elapsed,
    }


# ==============================================================================
# 4. High-level experiment runners (Figures 8-15)
# ==============================================================================

def run_dmft_vs_gd_experiment(
    params: dict[str, Any] | None = None,
    save_name: str | None = None,
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Run DMFT and finite-d GD for a single alpha and save all observables + kernels (Figs. 8-11)."""
    cfg = {
        "alpha": 4.0,
        "rho": 0.05,
        "beta": 2.5,
        "L": 3,
        "dt": 0.04,
        "K": 120,
        "sigma0": 0.5,
        "eps0": 0.05,
        "m_s0": 0.0,
        "M_mc": 8000,
        "d": 2000,
        "n_seeds": 16,
        "max_iter": 60,
        "damping": 0.35,
        "tol": 1e-4,
        "device": "cuda",
        "seed": 42,
    }
    if params:
        cfg.update(params)
    if save_name is None:
        save_name = f"dmft_vs_gd_alpha_{float(cfg['alpha']):.1f}"

    dmft_res = solve_dmft(
        alpha=float(cfg["alpha"]), rho=float(cfg["rho"]), beta=float(cfg["beta"]), L=int(cfg["L"]),
        dt=float(cfg["dt"]), K=int(cfg["K"]), sigma0=float(cfg["sigma0"]), eps0=float(cfg["eps0"]),
        m_s0=float(cfg["m_s0"]), M_mc=int(cfg["M_mc"]), max_iter=int(cfg["max_iter"]),
        damping=float(cfg["damping"]), tol=float(cfg["tol"]), seed=int(cfg["seed"]),
        device=str(cfg["device"]), verbose=True,
    )
    gd_res = run_finite_d_gd(
        alpha=float(cfg["alpha"]), d=int(cfg["d"]), rho=float(cfg["rho"]), beta=float(cfg["beta"]),
        L=int(cfg["L"]), dt=float(cfg["dt"]), K=int(cfg["K"]), sigma0=float(cfg["sigma0"]),
        eps0=float(cfg["eps0"]), m_s0=float(cfg["m_s0"]), n_seeds=int(cfg["n_seeds"]),
        device=str(cfg["device"]), verbose=True,
    )

    arrays = {
        "t": dmft_res["t"],
        "dmft_m_s": dmft_res["m_s"],
        "dmft_eps": dmft_res["eps"],
        "dmft_C_p": dmft_res["C_p"],
        "dmft_C_m": dmft_res["C_m"],
        "dmft_R_p": dmft_res["R_p"],
        "dmft_R_m": dmft_res["R_m"],
        "dmft_M_p": dmft_res["M_p"],
        "dmft_M_m": dmft_res["M_m"],
        "dmft_E_train": dmft_res["E_train"],
        "dmft_E_gen": dmft_res["E_gen"],
        "dmft_history_err": dmft_res["history_err"],
        "gd_m_s": gd_res["m_s"],
        "gd_eps": gd_res["eps"],
        "gd_C_p_diag": gd_res["C_p_diag"],
        "gd_C_m_diag": gd_res["C_m_diag"],
        "gd_E_train": gd_res["E_train"],
        "gd_E_gen": gd_res["E_gen"],
    }
    cfg["dmft_runtime_sec"] = dmft_res["runtime_sec"]
    cfg["gd_runtime_sec"] = gd_res["runtime_sec"]
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


def run_alpha_sweep_dmft(
    params: dict[str, Any] | None = None,
    save_name: str = "dmft_alpha_sweep",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Sweep alpha from quasi-isotropic init (eps0=1e-3) averaged over MC seeds (Figure 12)."""
    cfg = {
        "alphas": [0.6, 0.8, 1.0, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0],
        "seeds": [42, 43, 44],
        "rho": 0.05,
        "beta": 2.5,
        "L": 3,
        "K": 100,
        "sigma0": 0.5,
        "eps0": 1e-3,
        "M_mc": 4000,
        "max_iter": 250,
        "damping": 0.35,
        "tol": 1e-4,
        "device": "cuda",
    }
    if params:
        cfg.update(params)

    t0 = time.perf_counter()
    alphas = [float(a) for a in cfg["alphas"]]
    seeds = [int(s) for s in cfg["seeds"]]
    K = int(cfg["K"])
    arrays: dict[str, np.ndarray] = {
        "alphas": np.asarray(alphas, dtype=np.float64),
        "seeds": np.asarray(seeds, dtype=np.int64),
    }

    # Keep one warm-start state per MC seed
    prev_res_by_seed: dict[int, Any] = {s: None for s in seeds}
    prev_dt_by_seed: dict[int, float | None] = {s: None for s in seeds}

    for i, alpha in enumerate(alphas):
        dt = min(0.035, 0.20 / max(alpha, 1.0))
        if alpha >= 8.0:
            damp = 0.18
        elif alpha >= 5.0:
            damp = 0.25
        else:
            damp = float(cfg["damping"])

        runs = []
        for s in seeds:
            same_dt = prev_dt_by_seed[s] is not None and abs(prev_dt_by_seed[s] - dt) < 1e-9
            init_st = prev_res_by_seed[s] if same_dt else None
            res = solve_dmft(
                alpha=alpha, rho=float(cfg["rho"]), beta=float(cfg["beta"]), L=int(cfg["L"]),
                dt=dt, K=K, sigma0=float(cfg["sigma0"]), eps0=float(cfg["eps0"]), m_s0=0.0,
                M_mc=int(cfg["M_mc"]), max_iter=int(cfg["max_iter"]), damping=damp,
                tol=float(cfg["tol"]), seed=s, device=str(cfg["device"]),
                init_state=init_st, verbose=False,
            )
            prev_res_by_seed[s] = res
            prev_dt_by_seed[s] = dt
            runs.append(res)

        errs = [float(r["history_err"][-1]) for r in runs]
        eps_end = [float(r["eps"][-1]) for r in runs]
        print(
            f"[DMFT sweep] alpha={alpha:4.1f} (dt={dt:.4f}, K={K}) | "
            f"max_err={max(errs):.1e} | eps(T)={np.mean(eps_end):.4f}+/-{np.std(eps_end, ddof=1):.4f}",
            flush=True,
        )

        arrays[f"a{i}_t"] = runs[0]["t"]
        for k in ("m_s", "eps", "E_gen", "E_train"):
            stacked = np.stack([r[k] for r in runs], axis=0)
            arrays[f"a{i}_{k}"] = stacked.mean(axis=0)
            arrays[f"a{i}_{k}_seeds"] = stacked
        arrays[f"a{i}_final_errs"] = np.asarray(errs, dtype=np.float64)

    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    print(f"[DMFT sweep] finished {len(alphas)} alphas x {len(seeds)} seeds in {cfg['runtime_sec']:.1f}s")
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


def run_hyperparam_study_dmft(
    params: dict[str, Any] | None = None,
    save_name: str = "dmft_hyperparam_alpha4",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Measure sensitivity of DMFT trajectories to weight decay rho and softmax beta (Figure 13)."""
    cfg = {
        "alpha": 4.0,
        "rhos": [0.005, 0.01, 0.025, 0.05, 0.10, 0.15, 0.25, 0.40, 0.60, 1.0, 1.5],
        "betas": [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 4.0, 4.5],
        "L": 3,
        "dt": 0.04,
        "K": 120,
        "sigma0": 0.5,
        "eps0": 0.05,
        "M_mc": 3000,
        "max_iter": 70,
        "device": "cuda",
        "seed": 42,
    }
    if params:
        cfg.update(params)

    t0 = time.perf_counter()
    alpha = float(cfg["alpha"])
    rhos = [float(r) for r in cfg["rhos"]]
    betas = [float(b) for b in cfg["betas"]]
    arrays: dict[str, np.ndarray] = {
        "rhos": np.asarray(rhos, dtype=np.float64),
        "betas": np.asarray(betas, dtype=np.float64),
    }

    prev_state = None
    for i, r in enumerate(rhos):
        print(f"\n--- Hyperparam study: rho={r} (beta=2.5, alpha={alpha}) ---")
        res = solve_dmft(
            alpha=alpha, rho=r, beta=2.5, L=int(cfg["L"]), dt=float(cfg["dt"]), K=int(cfg["K"]),
            sigma0=float(cfg["sigma0"]), eps0=float(cfg["eps0"]), m_s0=0.0, M_mc=int(cfg["M_mc"]),
            max_iter=int(cfg["max_iter"]), damping=0.35, tol=1e-4, seed=int(cfg["seed"]),
            device=str(cfg["device"]), init_state=prev_state, verbose=True,
        )
        prev_state = res
        for k in ("t", "m_s", "eps", "E_gen", "E_train"):
            arrays[f"rho{i}_{k}"] = res[k]

    T_total = int(cfg["K"]) * float(cfg["dt"])
    for j, b in enumerate(betas):
        dt_b = float(cfg["dt"]) if b <= 2.5 else 0.025
        K_b = int(round(T_total / dt_b))
        print(f"\n--- Hyperparam study: beta={b} (rho=0.05, alpha={alpha}, dt={dt_b}) ---")
        res = solve_dmft(
            alpha=alpha, rho=0.05, beta=b, L=int(cfg["L"]), dt=dt_b, K=K_b,
            sigma0=float(cfg["sigma0"]), eps0=float(cfg["eps0"]), m_s0=0.0, M_mc=int(cfg["M_mc"]),
            max_iter=int(cfg["max_iter"]), damping=0.30, tol=1e-4, seed=int(cfg["seed"]),
            device=str(cfg["device"]), verbose=True,
        )
        for k in ("t", "m_s", "eps", "E_gen", "E_train"):
            arrays[f"beta{j}_{k}"] = res[k]

    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


def run_noise_study(
    params: dict[str, Any] | None = None,
    save_name: str | None = None,
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Compare isotropic Langevin noise (DMFT, T >= 0) vs anisotropic mini-batch SGD (Figs. 14 & 15)."""
    cfg = {
        "alpha": 2.5,
        "temps": [0.0, 0.005, 0.02, 0.05],
        "batch_fracs": [1.0, 0.25, 0.1, 0.05],
        "rho": 0.05,
        "beta": 2.5,
        "L": 3,
        "T_max": 4.0,
        "dt_dmft": 0.04,
        "dt_sgd": 0.02,
        "sigma0": 0.5,
        "eps0": 0.05,
        "d": 500,
        "n_seeds": 60,
        "M_mc": 6000,
        "device": "cuda",
        "seed": 42,
    }
    if params:
        cfg.update(params)
    alpha = float(cfg["alpha"])
    if save_name is None:
        save_name = f"noise_study_alpha_{alpha:.1f}"

    t0 = time.perf_counter()
    temps = [float(t) for t in cfg["temps"]]
    batch_fracs = [float(f) for f in cfg["batch_fracs"]]
    K_dmft = int(round(float(cfg["T_max"]) / float(cfg["dt_dmft"])))
    K_sgd = int(round(float(cfg["T_max"]) / float(cfg["dt_sgd"])))

    arrays: dict[str, np.ndarray] = {
        "temps": np.asarray(temps, dtype=np.float64),
        "batch_fracs": np.asarray(batch_fracs, dtype=np.float64),
    }

    prev_state = None
    for i, T_val in enumerate(temps):
        print(f"\n--- DMFT Langevin: alpha={alpha}, T={T_val} ---")
        res = solve_dmft(
            alpha=alpha, rho=float(cfg["rho"]), T=T_val, beta=float(cfg["beta"]), L=int(cfg["L"]),
            dt=float(cfg["dt_dmft"]), K=K_dmft, sigma0=float(cfg["sigma0"]), eps0=float(cfg["eps0"]),
            m_s0=0.0, M_mc=int(cfg["M_mc"]), max_iter=60, damping=0.35, tol=1e-4,
            seed=int(cfg["seed"]), device=str(cfg["device"]), init_state=prev_state, verbose=True,
        )
        prev_state = res
        for k in ("t", "m_s", "eps", "E_gen", "E_train"):
            arrays[f"T{i}_{k}"] = res[k]

    for j, frac in enumerate(batch_fracs):
        res_sgd = run_finite_d_sgd(
            alpha=alpha, batch_frac=frac, T=0.0, d=int(cfg["d"]), rho=float(cfg["rho"]),
            beta=float(cfg["beta"]), L=int(cfg["L"]), dt=float(cfg["dt_sgd"]), K=K_sgd,
            sigma0=float(cfg["sigma0"]), eps0=float(cfg["eps0"]), m_s0=0.0,
            n_seeds=int(cfg["n_seeds"]), device=str(cfg["device"]), verbose=True,
        )
        for k in ("t", "m_s", "eps", "E_gen", "E_train"):
            arrays[f"frac{j}_{k}"] = res_sgd[k]

    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays