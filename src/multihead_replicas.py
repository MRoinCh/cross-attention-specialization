"""Multi-head static RS solvers and finite-d ERM validation for Sections 5-7:
  - Fixed-a S_K (m = 1) and S_K wr S_m (H = mK) RS solvers, including tricritical scans
  - Partial-symmetry RS solver S_1 x S_2 for K = 3
  - Trainable-a RS solver (pruning-splitting phase diagram in (alpha, lambda))
  - Parallel finite-d L-BFGS ERM validator (fixed-a and trainable-a)
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.multihead_basis import build_partial_basis, build_wreath_basis, cyclic_antithetic_noise
from src.replicas import _ensure_pythonpath
from src.utils import psd_sqrt, save_experiment

DTYPE = torch.float64


# ---------------------------------------------------------------------------
# Disorder sampling (Common Random Numbers with exact antithetic symmetries)
# ---------------------------------------------------------------------------

def _stratified_alphas(a_min: float, a_max: float, n_runs: int, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    edges = np.linspace(a_min, a_max, n_runs + 1)
    return rng.uniform(edges[:-1], edges[1:]).tolist()

def sample_disorder_multihead(
    M: int,
    K: int,
    m: int,
    L: int,
    beta: float,
    seed: int = 42,
    antithetic: bool = True,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """Sample fixed CRN disorder with exact Z_K cyclic antithetic symmetry on cluster noise."""
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    U_H, U_K = build_wreath_basis(K, m, dtype=DTYPE, device=dev)
    g = torch.Generator(device=dev).manual_seed(seed)

    if antithetic:
        M_base = max(1, M // K)
        lam_star_b = torch.randn((M_base, K, L), generator=g, dtype=DTYPE, device=dev)
        v_b = torch.randn((M_base, L), generator=g, dtype=DTYPE, device=dev)
        lam_star = lam_star_b.repeat(K, 1, 1)
        v = v_b.repeat(K, 1)
        xi_head = cyclic_antithetic_noise((M_base, L), K, m, g, dtype=DTYPE, device=dev)
    else:
        lam_star = torch.randn((M, K, L), generator=g, dtype=DTYPE, device=dev)
        v = torch.randn((M, L), generator=g, dtype=DTYPE, device=dev)
        xi_head = torch.randn((M, K * m, L), generator=g, dtype=DTYPE, device=dev)

    lam_star_hat = torch.einsum("ak,bkl->bal", U_K.T, lam_star)
    xi_hat = torch.einsum("ah,bhl->bal", U_H.T, xi_head)

    A_star_sum = torch.softmax(beta * lam_star, dim=-1).sum(dim=1)
    y = (A_star_sum * v).sum(dim=-1)

    return {
        "lam_star_hat": lam_star_hat,
        "xi_hat": xi_hat,
        "v": v,
        "y": y,
        "A_star_sum": A_star_sum,
        "U_H": U_H,
        "U_K": U_K,
    }


def sample_disorder_partial_k3(
    M: int,
    L: int,
    beta: float,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """Sample CRN disorder for K = 3 in the S_1 x S_2 basis with exact Z_2 antithetic pairing
    on the hybridized antisymmetric noise mode xi_2 -> -xi_2.
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    U_part = build_partial_basis(3, n_spec=1, dtype=DTYPE, device=dev)
    g = torch.Generator(device=dev).manual_seed(seed)

    M_half = max(1, M // 2)
    lam_star_b = torch.randn((M_half, 3, L), generator=g, dtype=DTYPE, device=dev)
    v_b = torch.randn((M_half, L), generator=g, dtype=DTYPE, device=dev)
    xi_hat_b = torch.randn((M_half, 3, L), generator=g, dtype=DTYPE, device=dev)

    # Mirror copy flips only mode 2 (antisymmetric under S_2) while keeping lam_star, v, xi_0, xi_1 fixed
    xi_hat_m = xi_hat_b.clone()
    xi_hat_m[:, 2, :] = -xi_hat_m[:, 2, :]

    lam_star = torch.cat([lam_star_b, lam_star_b], dim=0)
    v = torch.cat([v_b, v_b], dim=0)
    xi_hat = torch.cat([xi_hat_b, xi_hat_m], dim=0)
    lam_star_hat = torch.einsum("ak,bkl->bal", U_part.T, lam_star)

    A_star_sum = torch.softmax(beta * lam_star, dim=-1).sum(dim=1)
    y = (A_star_sum * v).sum(dim=-1)

    return {
        "lam_star_hat": lam_star_hat,
        "xi_hat": xi_hat,
        "v": v,
        "y": y,
        "A_star_sum": A_star_sum,
        "U_part": U_part,
    }


# ---------------------------------------------------------------------------
# Moreau envelope solvers and exact implicit Jacobian fallbacks
# ---------------------------------------------------------------------------

def _eval_moreau_and_grad_mh(
    t_hat: torch.Tensor,
    w_hat: torch.Tensor,
    V_tilde_vec: torch.Tensor,
    U_H: torch.Tensor,
    v: torch.Tensor,
    y: torch.Tensor,
    beta: float,
    K: int,
    m: int,
    symmetric: bool = False,
    a_weight: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate Moreau objective and gradient w.r.t. t_hat.

    - If a_weight is None (fixed-a S_K wr S_m scaling, a_h = 1/m, V = m * V_tilde):
      returns rescaled objective m * M_V and its gradient.
    - If a_weight is a float (trainable-a physical scaling, a_h = a_weight, V = V_tilde):
      returns unrescaled objective M_V and its gradient.
    """
    if symmetric:
        H = K * m
        inv_sqrt_H = 1.0 / math.sqrt(H)
        inv_Vp = 1.0 / V_tilde_vec[0]
        A = torch.softmax(beta * (t_hat * inv_sqrt_H), dim=-1)
        z = (A * v).sum(dim=-1, keepdim=True)
        diff = t_hat - w_hat
        if a_weight is None:
            delta = float(K) * z.squeeze(-1) - y
            obj = 0.5 * float(m) * delta.square() + (0.5 * inv_Vp) * diff.square().sum(dim=-1)
            grad = (math.sqrt(H) * beta) * delta.unsqueeze(-1) * A * (v - z) + inv_Vp * diff
        else:
            delta = (float(H) * a_weight) * z.squeeze(-1) - y
            obj = 0.5 * delta.square() + (0.5 * inv_Vp) * diff.square().sum(dim=-1)
            grad = (math.sqrt(H) * a_weight * beta) * delta.unsqueeze(-1) * A * (v - z) + inv_Vp * diff
        return obj, grad

    inv_V = (1.0 / V_tilde_vec).view(1, -1, 1)
    lam = torch.matmul(U_H, t_hat)
    A = torch.softmax(beta * lam, dim=-1)
    z = (A * v.unsqueeze(1)).sum(dim=-1)  # (M, H)
    diff = t_hat - w_hat

    if a_weight is None:
        delta = z.sum(dim=-1) / float(m) - y
        obj = 0.5 * float(m) * delta.square() + 0.5 * (inv_V * diff.square()).sum(dim=(-1, -2))
        g_head = (beta * delta.view(-1, 1, 1)) * A * (v.unsqueeze(1) - z.unsqueeze(-1))
    else:
        delta = a_weight * z.sum(dim=-1) - y
        obj = 0.5 * delta.square() + 0.5 * (inv_V * diff.square()).sum(dim=(-1, -2))
        g_head = (a_weight * beta * delta.view(-1, 1, 1)) * A * (v.unsqueeze(1) - z.unsqueeze(-1))

    g_hat = torch.matmul(U_H.T, g_head)
    grad = g_hat + inv_V * diff
    return obj, grad


@torch.no_grad()
def solve_moreau_batch_mh(
    w_hat: torch.Tensor,
    V_tilde_vec: torch.Tensor,
    data: dict[str, torch.Tensor],
    beta: float,
    K: int,
    m: int,
    symmetric: bool = False,
    a_weight: float | None = None,
    t_init: torch.Tensor | None = None,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized Moreau envelope solver with curvature-aware per-mode preconditioning."""
    v, y, U_H = data["v"], data["y"], data["U_H"]
    M = w_hat.shape[0]
    t_hat = w_hat.clone() if t_init is None else t_init.clone()

    curv_scale = 0.5 * beta * beta if a_weight is None else 0.5 * (a_weight * beta) ** 2 + 1e-4
    if symmetric:
        precond = 1.0 / (1.0 / max(float(V_tilde_vec[0].item()), 1e-6) + curv_scale)
        lr_shape = (M, 1)
    else:
        precond = (1.0 / (1.0 / torch.clamp(V_tilde_vec, min=1e-6) + curv_scale)).view(1, -1, 1)
        lr_shape = (M, 1, 1)
    lr = torch.ones(lr_shape, dtype=DTYPE, device=w_hat.device)

    obj, grad = _eval_moreau_and_grad_mh(
        t_hat, w_hat, V_tilde_vec, U_H, v, y, beta, K, m, symmetric, a_weight
    )
    tol_sq = tol * tol
    sum_dims = (-1,) if symmetric else (-1, -2)

    for step in range(max_iter):
        if step % 4 == 0 and grad.square().sum(dim=sum_dims).max().item() < tol_sq:
            break
        t_new = t_hat - (lr * precond) * grad
        obj_new, grad_new = _eval_moreau_and_grad_mh(
            t_new, w_hat, V_tilde_vec, U_H, v, y, beta, K, m, symmetric, a_weight
        )
        accept = obj_new <= obj
        acc_mask = accept.view(lr_shape)
        t_hat = torch.where(acc_mask, t_new, t_hat)
        grad = torch.where(acc_mask, grad_new, grad)
        obj = torch.where(accept, obj_new, obj)
        lr = torch.where(acc_mask, lr * 1.25, lr * 0.5)

    moreau_vals = (obj / float(m)) if a_weight is None else obj
    return t_hat, moreau_vals


@torch.no_grad()
def _exact_dr_domega_traces(
    t_hat: torch.Tensor,
    V_tilde_vec: torch.Tensor,
    data: dict[str, torch.Tensor],
    beta: float,
    K: int,
    m: int,
    a_weight: float | None = None,
) -> tuple[float, float, float]:
    """Exact analytical fallback for (1/d_a) E[Tr(d r_a / d omega_a)] when S_a -> 0.

    Uses the exact identity dr/domega = -J_hat (I + V J_hat)^{-1} = -(I + J_hat V)^{-1} J_hat.
    """
    U_H, v, y = data["U_H"], data["v"], data["y"]
    M, H, L = t_hat.shape
    HL = H * L
    dev = t_hat.device

    lam = torch.einsum("hk,bkl->bhl", U_H, t_hat)
    A = torch.softmax(beta * lam, dim=-1)
    z = (A * v.unsqueeze(1)).sum(dim=-1)
    dv = v.unsqueeze(1) - z.unsqueeze(-1)
    phi = beta * A * dv

    eye_L = torch.eye(L, dtype=DTYPE, device=dev).view(1, 1, L, L)
    dphi = (beta * beta) * (
        eye_L * (A * dv).unsqueeze(-1)
        - (A.unsqueeze(-1) * A.unsqueeze(-2)) * (dv.unsqueeze(-1) + dv.unsqueeze(-2))
    )

    idx_h = torch.arange(H, device=dev)
    if a_weight is None:
        delta = z.sum(dim=-1) / float(m) - y
        J_head = (1.0 / float(m)) * torch.einsum("bhl,bkp->bhklp", phi, phi)
        J_head[:, idx_h, idx_h, :, :] += delta.view(M, 1, 1, 1) * dphi
    else:
        delta = a_weight * z.sum(dim=-1) - y
        J_head = (a_weight * a_weight) * torch.einsum("bhl,bkp->bhklp", phi, phi)
        J_head[:, idx_h, idx_h, :, :] += (a_weight * delta).view(M, 1, 1, 1) * dphi

    J_hat = torch.einsum("ah,bhklp,ck->balcp", U_H.T, J_head, U_H.T).reshape(M, HL, HL)

    V_rep = torch.clamp(V_tilde_vec.repeat_interleave(L), min=1e-10)  # (HL,)
    sqrt_V = torch.sqrt(V_rep)
    inv_sqrt_V = 1.0 / sqrt_V
    # Symmetrized operator A_sym = V^{1/2} J_hat V^{1/2}; dr/dw = -V^{-1/2} A_sym (I + A_sym)^{-1} V^{-1/2}
    A_sym = J_hat * sqrt_V.view(1, HL, 1) * sqrt_V.view(1, 1, HL)
    A_sym = 0.5 * (A_sym + A_sym.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(A_sym)
    ratio = evals / torch.clamp(1.0 + evals, min=1e-2)
    diag_sym = (evecs.square() * ratio.unsqueeze(-2)).sum(dim=-1)  # (M, HL)
    diag_dr = -(diag_sym * (inv_sqrt_V.square()).view(1, HL))
    diag = diag_dr.reshape(M, H, L).sum(dim=-1).mean(dim=0)
    
    tr_p = diag[0].item()
    tr_spec = diag[1:K].mean().item()
    tr_intra = diag[K:].mean().item() if m > 1 else 0.0
    return tr_p, tr_spec, tr_intra


# ---------------------------------------------------------------------------
# Fixed-a RS solver (S_K and S_K wr S_m)
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_rs_multihead_branch(
    alphas: np.ndarray,
    K: int,
    m: int = 1,
    rho0: float = 0.05,
    beta: float = 2.5,
    L: int = 3,
    M: int = 3000,
    symmetric: bool = False,
    seed: int = 42,
    max_iter: int = 600,
    damping: float = 0.50,
    tol: float = 1e-5,
    init_state: tuple[float, ...] | None = None,
    warm_start_moreau: bool = True,
    data_override: dict[str, torch.Tensor] | None = None,
    verbose: bool = False,
    nudge_m_spec: float = 0.0,
    device: str = "cpu",
) -> list[dict[str, float]]:
    """Solve the S_K wr S_m RS saddle-point equations along a sequence of alphas (fixed a_h = 1/m)."""
    prev_threads = torch.get_num_threads()
    try:
        if device == "cpu":
            torch.set_num_threads(1)
        H = K * m
        sqrt_m = math.sqrt(m)
        d_spec = float(K - 1)
        d_intra = float(K * (m - 1))

        data = data_override if data_override is not None else sample_disorder_multihead(
            M=M, K=K, m=m, L=L, beta=beta, seed=seed, antithetic=True, device=device
        )
        dev = data["lam_star_hat"].device
        lam_star_hat = data["lam_star_hat"]
        xi_hat = data["xi_hat"]
        U_H = data["U_H"]

        results: list[dict[str, float]] = []
        state = init_state
        t_cache: torch.Tensor | None = None

        for idx_a, alpha_raw in enumerate(alphas):
            alpha = float(alpha_raw)
            if state is None:
                v_init = 1.0 / (rho0 + 0.5 * alpha)
                V_p = v_init
                if symmetric:
                    m_p, m_spec, S_p, S_spec, V_spec = 0.9, 0.0, 0.02, 0.0, 1.0 / rho0
                    S_intra, V_intra = 0.0, 1.0 / rho0
                else:
                    m_p, m_spec, S_p, S_spec, V_spec = 0.92, 0.92, 2e-3, 2e-3, v_init
                    S_intra, V_intra = (1e-3, v_init) if m > 1 else (0.0, 1.0 / rho0)
            else:
                m_p, m_spec, S_p, S_spec, S_intra, V_p, V_spec, V_intra = state
                if not symmetric and nudge_m_spec > 0.0 and m_spec < nudge_m_spec:
                    m_spec = nudge_m_spec
                    S_spec = max(S_spec, 1e-3)

            diff = 1.0
            it_budget = max_iter * 3 if idx_a == 0 else max_iter
            for it in range(it_budget):
                V_vec = torch.empty((H,), dtype=DTYPE, device=dev)
                V_vec[0] = V_p
                V_vec[1:K] = V_spec
                if m > 1:
                    V_vec[K:] = V_intra

                if symmetric:
                    w_hat = sqrt_m * m_p * lam_star_hat[:, 0, :] + math.sqrt(max(S_p, 1e-12)) * xi_hat[:, 0, :]
                else:
                    w_hat = torch.empty_like(xi_hat)
                    w_hat[:, 0, :] = sqrt_m * m_p * lam_star_hat[:, 0, :] + math.sqrt(max(S_p, 1e-12)) * xi_hat[:, 0, :]
                    w_hat[:, 1:K, :] = sqrt_m * m_spec * lam_star_hat[:, 1:K, :] + math.sqrt(max(S_spec, 1e-12)) * xi_hat[:, 1:K, :]
                    if m > 1:
                        w_hat[:, K:, :] = math.sqrt(max(S_intra, 1e-12)) * xi_hat[:, K:, :]

                t_init = t_cache if warm_start_moreau else None
                t_cache, moreau_vals = solve_moreau_batch_mh(
                    w_hat, V_vec, data, beta, K, m, symmetric=symmetric, t_init=t_init
                )

                if symmetric:
                    r_p = (t_cache - w_hat) / V_p
                    dot_p = (r_p * lam_star_hat[:, 0, :]).sum(dim=-1).mean().item()
                    m_p_new = (L * m_p + (V_p / sqrt_m) * dot_p) / (rho0 * V_p / alpha + L)
                    S_p_new = alpha * (V_p ** 2) * r_p.square().sum(dim=-1).mean().item()
                    stein_p = (r_p * xi_hat[:, 0, :]).sum(dim=-1).mean().item() / math.sqrt(max(S_p, 1e-12))
                    V_p_new = 1.0 / max(rho0 - alpha * stein_p, 1e-4)
                    m_spec_new, S_spec_new, V_spec_new = 0.0, 0.0, V_spec
                    S_intra_new, V_intra_new = 0.0, V_intra
                else:
                    r_hat = (t_cache - w_hat) / V_vec.view(1, H, 1)
                    r_p, r_spec = r_hat[:, 0, :], r_hat[:, 1:K, :]

                    dot_p = (r_p * lam_star_hat[:, 0, :]).sum(dim=-1).mean().item()
                    dot_spec = (r_spec * lam_star_hat[:, 1:K, :]).sum(dim=(-1, -2)).mean().item() / d_spec

                    m_p_new = (L * m_p + (V_p / sqrt_m) * dot_p) / (rho0 * V_p / alpha + L)
                    m_spec_new = (L * m_spec + (V_spec / sqrt_m) * dot_spec) / (rho0 * V_spec / alpha + L)

                    S_p_new = alpha * (V_p ** 2) * r_p.square().sum(dim=-1).mean().item()
                    S_spec_new = (alpha / d_spec) * (V_spec ** 2) * r_spec.square().sum(dim=(-1, -2)).mean().item()
                    S_intra_new = (
                        (alpha / d_intra) * (V_intra ** 2) * r_hat[:, K:, :].square().sum(dim=(-1, -2)).mean().item()
                        if m > 1 else 0.0
                    )

                    need_exact = (S_p < 1e-7) or (S_spec < 1e-7) or (m > 1 and S_intra < 1e-7)
                    exact_tr = _exact_dr_domega_traces(t_cache, V_vec, data, beta, K, m) if need_exact else None

                    stein_p = exact_tr[0] if (S_p < 1e-7 and exact_tr is not None) else (
                        (r_p * xi_hat[:, 0, :]).sum(dim=-1).mean().item() / math.sqrt(S_p)
                    )
                    stein_spec = exact_tr[1] if (S_spec < 1e-7 and exact_tr is not None) else (
                        (r_spec * xi_hat[:, 1:K, :]).sum(dim=(-1, -2)).mean().item() / (d_spec * math.sqrt(S_spec))
                    )
                    V_p_new = 1.0 / max(rho0 - alpha * stein_p, 1e-4)
                    V_spec_new = 1.0 / max(rho0 - alpha * stein_spec, 1e-4)

                    if m > 1:
                        stein_intra = exact_tr[2] if (S_intra < 1e-7 and exact_tr is not None) else (
                            (r_hat[:, K:, :] * xi_hat[:, K:, :]).sum(dim=(-1, -2)).mean().item()
                            / (d_intra * math.sqrt(S_intra))
                        )
                        V_intra_new = min(1.0 / max(rho0 - alpha * stein_intra, 1e-4), 1.0 / rho0)
                    else:
                        V_intra_new = V_intra

                rel_mspec = abs(m_spec_new - m_spec) / max(abs(m_spec), 1e-2) if not symmetric else 0.0
                diff = max(
                    abs(m_p_new - m_p), abs(m_spec_new - m_spec), 0.1 * rel_mspec,
                    abs(S_p_new - S_p), abs(S_spec_new - S_spec), abs(S_intra_new - S_intra),
                    abs(V_p_new - V_p), abs(V_spec_new - V_spec), abs(V_intra_new - V_intra),
                )

                m_p = damping * m_p_new + (1.0 - damping) * m_p
                m_spec = damping * m_spec_new + (1.0 - damping) * m_spec
                S_p = max(damping * S_p_new + (1.0 - damping) * S_p, 1e-10)
                S_spec = 0.0 if symmetric else max(damping * S_spec_new + (1.0 - damping) * S_spec, 1e-10)
                V_p = damping * V_p_new + (1.0 - damping) * V_p
                V_spec = damping * V_spec_new + (1.0 - damping) * V_spec

                if idx_a == 0 and it < 25 and not symmetric and m > 1:
                    S_intra = 1e-5
                    V_intra = min(0.2 * V_intra_new + 0.8 * V_intra, 1.0 / rho0)
                    diff = 1.0
                else:
                    S_intra = 0.0 if (symmetric or m == 1) else max(damping * S_intra_new + (1.0 - damping) * S_intra, 1e-10)
                    V_intra = damping * V_intra_new + (1.0 - damping) * V_intra

                if diff < tol:
                    break

            state = (m_p, m_spec, S_p, S_spec, S_intra, V_p, V_spec, V_intra)

            V_vec = torch.empty((H,), dtype=DTYPE, device=dev)
            V_vec[0], V_vec[1:K] = V_p, V_spec
            if m > 1:
                V_vec[K:] = V_intra

            if symmetric:
                w_hat = sqrt_m * m_p * lam_star_hat[:, 0, :] + math.sqrt(S_p) * xi_hat[:, 0, :]
                t_cache, moreau_vals = solve_moreau_batch_mh(w_hat, V_vec, data, beta, K, m, symmetric=True, t_init=t_cache)
                A_sum = float(K) * torch.softmax(beta * (w_hat / math.sqrt(H)), dim=-1)
                f_erm = (0.5 * rho0 / m) * (S_p + m * m_p ** 2) - (0.5 / m) * (S_p / V_p) + alpha * moreau_vals.mean().item()
            else:
                w_hat = torch.empty_like(xi_hat)
                w_hat[:, 0, :] = sqrt_m * m_p * lam_star_hat[:, 0, :] + math.sqrt(S_p) * xi_hat[:, 0, :]
                w_hat[:, 1:K, :] = sqrt_m * m_spec * lam_star_hat[:, 1:K, :] + math.sqrt(S_spec) * xi_hat[:, 1:K, :]
                if m > 1:
                    w_hat[:, K:, :] = math.sqrt(S_intra) * xi_hat[:, K:, :]
                t_cache, moreau_vals = solve_moreau_batch_mh(w_hat, V_vec, data, beta, K, m, symmetric=False, t_init=t_cache)
                lam_test = torch.einsum("hk,bkl->bhl", U_H, w_hat)
                A_sum = torch.softmax(beta * lam_test, dim=-1).sum(dim=1) / float(m)
                f_erm = (
                    (0.5 * rho0 / m) * ((S_p + m * m_p ** 2) + d_spec * (S_spec + m * m_spec ** 2) + d_intra * S_intra)
                    - (0.5 / m) * (S_p / V_p + d_spec * S_spec / V_spec + (d_intra * S_intra / V_intra if m > 1 else 0.0))
                    + alpha * moreau_vals.mean().item()
                )

            E_g = 0.5 * (A_sum - data["A_star_sum"]).square().sum(dim=-1).mean().item()
            results.append({
                "alpha": alpha, "m_p": m_p, "m_spec": m_spec,
                "m_s": m_p / float(K), "eps": m_spec / float(K),
                "S_p": S_p, "S_spec": S_spec, "S_intra": S_intra,
                "V_p": V_p, "V_spec": V_spec, "V_intra": V_intra,
                "f_erm": f_erm, "E_g": E_g, "iters": float(it + 1), "diff": diff,
            })
            if verbose:
                print(f"[RS K={K}, m={m}] alpha={alpha:5.2f} | m_spec={m_spec:+.4f} | S_intra={S_intra:.4f} | diff={diff:.1e}")
    finally:
        if device == "cpu":
            torch.set_num_threads(prev_threads)
    return results


def _rs_mh_worker(args: tuple[Any, ...]) -> list[dict[str, float]]:
    return solve_rs_multihead_branch(*args)


def _pack_mh_branch(branch: list[dict[str, float]], prefix: str) -> dict[str, np.ndarray]:
    keys = ("m_p", "m_spec", "m_s", "eps", "S_p", "S_spec", "S_intra", "V_p", "V_spec", "V_intra", "f_erm", "E_g", "diff")
    return {f"{prefix}_{k}": np.asarray([r[k] for r in branch], dtype=np.float64) for k in keys}


def run_rs_sk_comparison(
    params: dict[str, Any] | None = None,
    save_name: str = "rs_multihead_SK",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Compare RS phase transitions (sym, down, up) for H = K in {2, 3, 4} and beta in {2.5, 4.0}."""
    _ensure_pythonpath()
    default_alphas = np.unique(np.concatenate([
        np.linspace(0.4, 2.0, 17),
        np.linspace(2.2, 6.4, 22),
        np.linspace(7.0, 12.0, 6),
    ])).tolist()

    cfg = {
        "Ks": [2, 3, 4],
        "betas": [2.5, 4.0],
        "rho0": 0.05,
        "L": 3,
        "M": 5000,
        "alphas": default_alphas,
        "max_iter": 900,
        "damping": 0.45,
        "tol": 1e-5,
        "nudge_m_spec": 5e-3,
        "n_workers": min(12, max(1, (os.cpu_count() or 4) - 4)),
        "seed": 42,
    }
    if params:
        cfg.update(params)

    t0 = time.perf_counter()
    alphas_asc = np.sort(np.asarray(cfg["alphas"], dtype=np.float64))
    alphas_desc = alphas_asc[::-1].copy()
    Ks = [int(k) for k in cfg["Ks"]]
    betas = [float(b) for b in cfg["betas"]]
    rho0 = float(cfg["rho0"])

    tasks: list[tuple[tuple[int, float, str], tuple[Any, ...]]] = []
    for beta in betas:
        for K in Ks:
            v0_up = 1.0 / (rho0 + 0.5 * float(alphas_asc[0]))
            init_up = (0.20, float(cfg["nudge_m_spec"]), 0.05, 1e-3, 0.0, v0_up, v0_up, 1.0 / rho0)
            tasks.append(((K, beta, "sym"), (
                alphas_desc, K, 1, rho0, beta, int(cfg["L"]), int(cfg["M"]), True,
                int(cfg["seed"]), int(cfg["max_iter"]), float(cfg["damping"]), float(cfg["tol"]),
                None, True, None, False, 0.0, "cpu",
            )))
            tasks.append(((K, beta, "down"), (
                alphas_desc, K, 1, rho0, beta, int(cfg["L"]), int(cfg["M"]), False,
                int(cfg["seed"]), int(cfg["max_iter"]), float(cfg["damping"]), float(cfg["tol"]),
                None, True, None, False, 0.0, "cpu",
            )))
            tasks.append(((K, beta, "up"), (
                alphas_asc, K, 1, rho0, beta, int(cfg["L"]), int(cfg["M"]), False,
                int(cfg["seed"]), int(cfg["max_iter"]), float(cfg["damping"]), float(cfg["tol"]),
                init_up, True, None, False, float(cfg["nudge_m_spec"]), "cpu",
            )))

    n_w = min(int(cfg["n_workers"]), len(tasks))
    print(f"[RS S_K] Running {len(tasks)} branches (Ks={Ks}, betas={betas}) on {n_w} CPU procs...", flush=True)

    raw: dict[tuple[int, float, str], list[dict[str, float]]] = {}
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        futs = {ex.submit(_rs_mh_worker, args): key for key, args in tasks}
        for done, fut in enumerate(as_completed(futs), 1):
            key = futs[fut]
            res = fut.result()
            if key[2] in ("sym", "down"):
                res = res[::-1]
            raw[key] = res
            max_d = max(r["diff"] for r in res)
            print(f"  ({done:02d}/{len(tasks)}) K={key[0]}, beta={key[1]:g} [{key[2]:4s}] max_diff={max_d:.1e} ({time.perf_counter() - t0:.1f}s)", flush=True)

    arrays: dict[str, np.ndarray] = {
        "alphas": alphas_asc,
        "Ks": np.asarray(Ks, dtype=np.int64),
        "betas": np.asarray(betas, dtype=np.float64),
    }
    for beta in betas:
        b_tag = f"b{str(beta).replace('.', 'p')}"
        for K in Ks:
            for br in ("sym", "down", "up"):
                arrays.update(_pack_mh_branch(raw[(K, beta, br)], f"K{K}_{b_tag}_{br}"))

    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


def run_rs_tricritical_scan(
    params: dict[str, Any] | None = None,
    save_name: str = "rs_tricritical_hysteresis_K4",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Probe the cubic-Landau first-order hysteresis loop (down vs up) for K = 4
    as regularization rho0 increases to suppress pre-specialization decorrelation S_spec (Section 5).
    """
    _ensure_pythonpath()
    cfg = {
        "Ks": [4],
        "rho0s": [1.0, 1.5, 3.0],
        "beta": 3.5,
        "L": 3,
        "M": 2000,
        "alphas": np.arange(2.0, 29.0, 1.0).tolist(),
        "max_iter": 900,
        "damping": 0.40,
        "tol": 1e-5,
        "nudge_m_spec": 3e-3,
        "n_workers": 6,
        "seed": 42,
    }
    if params:
        cfg.update(params)

    t0 = time.perf_counter()
    alphas_asc = np.sort(np.asarray(cfg["alphas"], dtype=np.float64))
    alphas_desc = alphas_asc[::-1].copy()
    Ks = [int(k) for k in cfg["Ks"]]
    rho0s = [float(r) for r in cfg["rho0s"]]
    beta = float(cfg["beta"])

    tasks: list[tuple[tuple[int, float, str], tuple[Any, ...]]] = []
    for K in Ks:
        for rho0 in rho0s:
            v0_up = 1.0 / (rho0 + 0.5 * float(alphas_asc[0]))
            init_up = (0.15, float(cfg["nudge_m_spec"]), 0.02, 5e-4, 0.0, v0_up, v0_up, 1.0 / rho0)
            tasks.append(((K, rho0, "down"), (
                alphas_desc, K, 1, rho0, beta, int(cfg["L"]), int(cfg["M"]), False,
                int(cfg["seed"]), int(cfg["max_iter"]), float(cfg["damping"]), float(cfg["tol"]),
                None, True, None, False, 0.0, "cpu",
            )))
            tasks.append(((K, rho0, "up"), (
                alphas_asc, K, 1, rho0, beta, int(cfg["L"]), int(cfg["M"]), False,
                int(cfg["seed"]), int(cfg["max_iter"]), float(cfg["damping"]), float(cfg["tol"]),
                init_up, True, None, False, float(cfg["nudge_m_spec"]), "cpu",
            )))

    n_w = min(int(cfg["n_workers"]), len(tasks))
    print(f"[RS Tricritical] Running {len(tasks)} branches (Ks={Ks}, rho0s={rho0s}, beta={beta}) on {n_w} procs...", flush=True)

    raw: dict[tuple[int, float, str], list[dict[str, float]]] = {}
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        futs = {ex.submit(_rs_mh_worker, args): key for key, args in tasks}
        for done, fut in enumerate(as_completed(futs), 1):
            key = futs[fut]
            res = fut.result()
            if key[2] == "down":
                res = res[::-1]
            raw[key] = res
            print(f"  ({done:02d}/{len(tasks)}) K={key[0]}, rho0={key[1]:g} [{key[2]:4s}] ({time.perf_counter()-t0:.1f}s)", flush=True)

    arrays: dict[str, np.ndarray] = {
        "alphas": alphas_asc,
        "Ks": np.asarray(Ks, dtype=np.int64),
        "rho0s": np.asarray(rho0s, dtype=np.float64),
    }
    for K in Ks:
        for rho0 in rho0s:
            r_tag = f"r{str(rho0).replace('.', 'p')}"
            for br in ("down", "up"):
                arrays.update(_pack_mh_branch(raw[(K, rho0, br)], f"K{K}_{r_tag}_{br}"))
            gap = np.max(np.abs(arrays[f"K{K}_{r_tag}_down_m_spec"] - arrays[f"K{K}_{r_tag}_up_m_spec"]))
            print(f"  [Hysteresis] K={K}, rho0={rho0:g} -> max |m_spec^down - m_spec^up| = {gap:.4f}")

    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


def run_rs_overparam_study(
    params: dict[str, Any] | None = None,
    save_name: str = "rs_multihead_overparam",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Solve 3-mode RS equations (S_K wr S_m) for overparameterized configs (K, m),
    including large-m mean-field convergence (Section 6).
    """
    _ensure_pythonpath()
    default_alphas = np.unique(np.concatenate([
        np.linspace(0.5, 2.5, 11),
        np.linspace(3.0, 6.0, 7),
        np.linspace(7.0, 12.0, 6),
    ])).tolist()

    cfg = {
        "configs": [[2, 2], [2, 3], [2, 4], [2, 8], [3, 2], [3, 3], [3, 4]],
        "rho0": 0.05,
        "beta": 2.5,
        "L": 3,
        "M": 2400,
        "alphas": default_alphas,
        "max_iter": 700,
        "damping": 0.45,
        "tol": 1e-5,
        "n_workers": 6,
        "seed": 42,
    }
    if params:
        cfg.update(params)

    t0 = time.perf_counter()
    alphas_asc = np.sort(np.asarray(cfg["alphas"], dtype=np.float64))
    alphas_desc = alphas_asc[::-1].copy()
    configs = [(int(c[0]), int(c[1])) for c in cfg["configs"]]

    tasks = []
    for K, m in configs:
        args = (
            alphas_desc, K, m, float(cfg["rho0"]), float(cfg["beta"]), int(cfg["L"]), int(cfg["M"]),
            False, int(cfg["seed"]), int(cfg["max_iter"]), float(cfg["damping"]), float(cfg["tol"]),
            None, True, None, False, 0.0, "cpu",
        )
        tasks.append(((K, m), args))

    n_w = min(int(cfg["n_workers"]), len(tasks))
    print(f"[RS overparam] Running {len(tasks)} branches {configs} on {n_w} procs...", flush=True)

    raw: dict[tuple[int, int], list[dict[str, float]]] = {}
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        futs = {ex.submit(_rs_mh_worker, args): key for key, args in tasks}
        for done, fut in enumerate(as_completed(futs), 1):
            key = futs[fut]
            raw[key] = fut.result()[::-1]
            max_d = max(r["diff"] for r in raw[key])
            print(f"  ({done}/{len(tasks)}) K={key[0]}, H={key[0]*key[1]} (m={key[1]}) max_diff={max_d:.1e} ({time.perf_counter()-t0:.1f}s)", flush=True)

    arrays: dict[str, np.ndarray] = {"alphas": alphas_asc}
    for K, m in configs:
        arrays.update(_pack_mh_branch(raw[(K, m)], f"K{K}_H{K*m}"))

    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


# ---------------------------------------------------------------------------
# Partial-symmetry RS solver S_1 x S_2 for K = 3 (Section 5)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _solve_moreau_partial_k3(
    w_hat: torch.Tensor,
    V_A_inv: torch.Tensor,
    V_B_inv: float,
    data: dict[str, torch.Tensor],
    beta: float,
    t_init: torch.Tensor | None = None,
    max_iter: int = 60,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized Moreau solver for K = 3 in the S_1 x S_2 basis (2x2 block V_A, scalar V_B)."""
    U_part, v, y = data["U_part"], data["v"], data["y"]
    M = w_hat.shape[0]
    dev = w_hat.device
    t_hat = w_hat.clone() if t_init is None else t_init.clone()

    # Build full 3x3 precision matrix V_inv
    V_inv = torch.zeros((3, 3), dtype=DTYPE, device=dev)
    V_inv[:2, :2] = V_A_inv
    V_inv[2, 2] = V_B_inv

    diag_prec = torch.diagonal(V_inv)
    precond = (1.0 / (torch.clamp(diag_prec, min=1e-6) + 0.5 * beta * beta)).view(1, 3, 1)
    lr = torch.ones((M, 1, 1), dtype=DTYPE, device=dev)

    def _eval(t_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lam = torch.matmul(U_part, t_cur)
        A = torch.softmax(beta * lam, dim=-1)
        z = (A * v.unsqueeze(1)).sum(dim=-1)  # (M, 3)
        delta = z.sum(dim=-1) - y
        diff = t_cur - w_hat
        Vinv_diff = torch.einsum("ij,bjl->bil", V_inv, diff)
        obj = 0.5 * delta.square() + 0.5 * (diff * Vinv_diff).sum(dim=(-1, -2))
        g_head = (beta * delta.view(M, 1, 1)) * A * (v.unsqueeze(1) - z.unsqueeze(-1))
        grad = torch.matmul(U_part.T, g_head) + Vinv_diff
        return obj, grad

    obj, grad = _eval(t_hat)
    tol_sq = tol * tol
    for step in range(max_iter):
        if step % 4 == 0 and grad.square().sum(dim=(-1, -2)).max().item() < tol_sq:
            break
        t_new = t_hat - (lr * precond) * grad
        obj_new, grad_new = _eval(t_new)
        accept = obj_new <= obj
        acc_mask = accept.view(M, 1, 1)
        t_hat = torch.where(acc_mask, t_new, t_hat)
        grad = torch.where(acc_mask, grad_new, grad)
        obj = torch.where(accept, obj_new, obj)
        lr = torch.where(acc_mask, lr * 1.25, lr * 0.5)

    return t_hat, obj


@torch.no_grad()
def solve_rs_partial_k3(
    alphas: np.ndarray,
    rho0: float = 0.05,
    beta: float = 2.5,
    L: int = 3,
    M: int = 3000,
    seed: int = 42,
    max_iter: int = 700,
    damping: float = 0.40,
    tol: float = 1e-5,
    device: str = "cuda",
    verbose: bool = False,
) -> list[dict[str, float]]:
    """Solve the RS saddle-point equations on the partial-symmetry branch S_1 x S_2 (K = 3):
    head 1 specialized onto w_1*, heads (2, 3) hybridized with m_{23,-} = 0.
    """
    data = sample_disorder_partial_k3(M=M, L=L, beta=beta, seed=seed, device=device)
    dev = data["lam_star_hat"].device
    U_part = data["U_part"]
    ls_hat = data["lam_star_hat"]  # (M, 3, L)
    xi_hat = data["xi_hat"]        # (M, 3, L)
    I2 = torch.eye(2, dtype=DTYPE, device=dev)

    # Initial state at high alpha: head 1 ~ w_1*, heads 2,3 ~ 0.29*(w_2*+w_3*) => in U_part: m_A = diag(0.9, 0.58)
    m_A = torch.tensor([[0.90, 0.0], [0.0, 0.58]], dtype=DTYPE, device=dev)
    S_A = torch.tensor([[2e-3, 0.0], [0.0, 2e-2]], dtype=DTYPE, device=dev)
    V_A = torch.tensor([[0.2, 0.0], [0.0, 0.2]], dtype=DTYPE, device=dev)
    S_B = 1e-3
    V_B = 0.2

    results: list[dict[str, float]] = []
    t_cache: torch.Tensor | None = None

    for idx_a, alpha_raw in enumerate(alphas):
        alpha = float(alpha_raw)
        diff = 1.0
        it_budget = max_iter * 2 if idx_a == 0 else max_iter

        for it in range(it_budget):
            V_A_inv = torch.linalg.inv(V_A)
            V_B_inv = 1.0 / max(V_B, 1e-8)
            L_SA = psd_sqrt(S_A, eps=1e-12)

            w_hat = torch.empty_like(xi_hat)
            w_hat[:, :2, :] = (
                torch.einsum("ij,bjl->bil", m_A, ls_hat[:, :2, :])
                + torch.einsum("ij,bjl->bil", L_SA, xi_hat[:, :2, :])
            )
            w_hat[:, 2, :] = math.sqrt(max(S_B, 1e-12)) * xi_hat[:, 2, :]

            t_cache, moreau_vals = _solve_moreau_partial_k3(
                w_hat, V_A_inv, V_B_inv, data, beta, t_init=t_cache
            )

            diff_t = t_cache - w_hat
            r_A = torch.einsum("ij,bjl->bil", V_A_inv, diff_t[:, :2, :])  # (M, 2, L)
            r_B = V_B_inv * diff_t[:, 2, :]                                # (M, L)

            # Implicitly stabilized 2x2 Picard update for m_A
            E_rA_ls = torch.einsum("bil,bjl->ij", r_A, ls_hat[:, :2, :]) / float(M)
            lhs_m = (rho0 / alpha) * V_A + float(L) * I2
            rhs_m = float(L) * m_A + V_A @ E_rA_ls
            m_A_new = torch.linalg.solve(lhs_m, rhs_m)

            # S_A and S_B updates
            E_rA_rA = torch.einsum("bil,bjl->ij", r_A, r_A) / float(M)
            S_A_new = alpha * (V_A @ E_rA_rA @ V_A)
            S_A_new = 0.5 * (S_A_new + S_A_new.T)
            S_B_new = alpha * (V_B ** 2) * r_B.square().sum(dim=-1).mean().item()

            # V_A and V_B via Stein's lemma (with exact Jacobian fallback if near-singular)
            min_eig_SA = torch.linalg.eigvalsh(S_A).min().item()
            if min_eig_SA > 1e-7 and S_B > 1e-7:
                L_SA_inv = torch.linalg.inv(L_SA)
                E_rA_xi = torch.einsum("bil,bjl->ij", r_A, xi_hat[:, :2, :]) / float(M)
                drA_dwA = E_rA_xi @ L_SA_inv
                drA_dwA = 0.5 * (drA_dwA + drA_dwA.T)
                drB_dwB = (r_B * xi_hat[:, 2, :]).sum(dim=-1).mean().item() / math.sqrt(S_B)
            else:
                # Exact 3L x 3L implicit Jacobian fallback
                v, y = data["v"], data["y"]
                HL = 3 * L
                lam = torch.matmul(U_part, t_cache)
                A = torch.softmax(beta * lam, dim=-1)
                z = (A * v.unsqueeze(1)).sum(dim=-1)
                delta = z.sum(dim=-1) - y
                dv = v.unsqueeze(1) - z.unsqueeze(-1)
                phi = beta * A * dv
                eye_L = torch.eye(L, dtype=DTYPE, device=dev).view(1, 1, L, L)
                dphi = (beta * beta) * (
                    eye_L * (A * dv).unsqueeze(-1)
                    - (A.unsqueeze(-1) * A.unsqueeze(-2)) * (dv.unsqueeze(-1) + dv.unsqueeze(-2))
                )
                J_head = torch.einsum("bhl,bkp->bhklp", phi, phi)
                idx_h = torch.arange(3, device=dev)
                J_head[:, idx_h, idx_h, :, :] += delta.view(M, 1, 1, 1) * dphi
                J_hat = torch.einsum("ah,bhklp,ck->balcp", U_part.T, J_head, U_part.T).reshape(M, HL, HL)
                V_full = torch.zeros((3, 3), dtype=DTYPE, device=dev)
                V_full[:2, :2] = V_A
                V_full[2, 2] = V_B
                V_kron = torch.kron(V_full, torch.eye(L, dtype=DTYPE, device=dev))
                lhs_J = torch.eye(HL, dtype=DTYPE, device=dev).unsqueeze(0) + torch.matmul(J_hat, V_kron)
                dr_dw = -torch.linalg.solve(lhs_J, J_hat).reshape(M, 3, L, 3, L)
                # Trace over token index l for each 3x3 head block
                block_tr = torch.einsum("biljl->ij", dr_dw) / float(M)
                drA_dwA = 0.5 * (block_tr[:2, :2] + block_tr[:2, :2].T)
                drB_dwB = block_tr[2, 2].item()

            V_A_inv_new = rho0 * I2 - alpha * drA_dwA
            evals_V, evecs_V = torch.linalg.eigh(V_A_inv_new)
            V_A_new = (evecs_V / torch.clamp(evals_V, min=1e-4).unsqueeze(0)) @ evecs_V.T
            V_B_new = 1.0 / max(rho0 - alpha * drB_dwB, 1e-4)

            diff = max(
                (m_A_new - m_A).abs().max().item(),
                (S_A_new - S_A).abs().max().item(),
                abs(S_B_new - S_B),
                (V_A_new - V_A).abs().max().item(),
                abs(V_B_new - V_B),
            )

            m_A = damping * m_A_new + (1.0 - damping) * m_A
            S_A = damping * S_A_new + (1.0 - damping) * S_A
            S_B = max(damping * S_B_new + (1.0 - damping) * S_B, 1e-10)
            V_A = damping * V_A_new + (1.0 - damping) * V_A
            V_B = damping * V_B_new + (1.0 - damping) * V_B

            if diff < tol:
                break

        # Final evaluation of f_ERM and E_g
        V_A_inv = torch.linalg.inv(V_A)
        V_B_inv = 1.0 / max(V_B, 1e-8)
        L_SA = psd_sqrt(S_A, eps=1e-12)
        w_hat = torch.empty_like(xi_hat)
        w_hat[:, :2, :] = (
            torch.einsum("ij,bjl->bil", m_A, ls_hat[:, :2, :])
            + torch.einsum("ij,bjl->bil", L_SA, xi_hat[:, :2, :])
        )
        w_hat[:, 2, :] = math.sqrt(S_B) * xi_hat[:, 2, :]
        t_cache, moreau_vals = _solve_moreau_partial_k3(w_hat, V_A_inv, V_B_inv, data, beta, t_init=t_cache)

        f_erm = (
            0.5 * rho0 * (torch.trace(S_A + m_A @ m_A.T).item() + S_B)
            - 0.5 * (torch.trace(V_A_inv @ S_A).item() + S_B * V_B_inv)
            + alpha * moreau_vals.mean().item()
        )
        lam_te = torch.matmul(U_part, w_hat)
        A_sum = torch.softmax(beta * lam_te, dim=-1).sum(dim=1)
        E_g = 0.5 * (A_sum - data["A_star_sum"]).square().sum(dim=-1).mean().item()

        # Recover canonical 3x3 overlap matrix M = U_part @ m_hat @ U_part.T
        m_hat_full = torch.zeros((3, 3), dtype=DTYPE, device=dev)
        m_hat_full[:2, :2] = m_A
        M_canon = (U_part @ m_hat_full @ U_part.T).cpu().numpy()
        m_spec_eff = float(np.diag(M_canon).mean() - (M_canon.sum() - np.trace(M_canon)) / 6.0)

        results.append({
            "alpha": alpha,
            "m11": float(M_canon[0, 0]),
            "m22": float(M_canon[1, 1]),
            "m_spec_eff": m_spec_eff,
            "S_B": S_B,
            "V_B": V_B,
            "f_erm": f_erm,
            "E_g": E_g,
            "diff": diff,
        })
        if verbose:
            print(f"[RS S1xS2] alpha={alpha:5.2f} | m11={M_canon[0,0]:.3f} | m22={M_canon[1,1]:.3f} | E_g={E_g:.4f} | f={f_erm:.4f}")

    return results


@torch.no_grad()
def solve_rs_partial_k4(
    alphas: np.ndarray,
    rho0: float = 0.05,
    beta: float = 2.5,
    L: int = 3,
    M: int = 3000,
    seed: int = 42,
    max_iter: int = 700,
    damping: float = 0.40,
    tol: float = 1e-5,
    device: str = "cuda",
    verbose: bool = False,
) -> list[dict[str, float]]:
    """Solve the RS saddle-point equations on the partial-symmetry branch S_1 x S_3 (K = 4):
    head 1 specialized onto w_1*, heads (2, 3, 4) hybridized with m_B = 0 (multiplicity d_B = 2).
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    K, d_B = 4, 2
    # Explicit orthonormal S_1 x S_3 basis: [e_1, (e_2+e_3+e_4)/sqrt(3), Helmert_-(3)]
    U_part = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(6.0)],
        [0.0, 1.0 / math.sqrt(3.0), -1.0 / math.sqrt(2.0), 1.0 / math.sqrt(6.0)],
        [0.0, 1.0 / math.sqrt(3.0), 0.0, -2.0 / math.sqrt(6.0)],
    ], dtype=DTYPE, device=dev)

    # Exact Z_3 cyclic antithetic pairing on the 3 hybridized heads (1, 2, 3)
    g = torch.Generator(device=dev).manual_seed(seed)
    M_base = max(1, M // 3)
    M_eff = 3 * M_base
    lam_star_b = torch.randn((M_base, K, L), generator=g, dtype=DTYPE, device=dev)
    v_b = torch.randn((M_base, L), generator=g, dtype=DTYPE, device=dev)
    xi_head_b = torch.randn((M_base, K, L), generator=g, dtype=DTYPE, device=dev)

    xi_copies = [xi_head_b]
    for shift in (1, 2):
        xc = xi_head_b.clone()
        xc[:, 1:, :] = torch.roll(xi_head_b[:, 1:, :], shifts=shift, dims=1)
        xi_copies.append(xc)

    lam_star = lam_star_b.repeat(3, 1, 1)
    v = v_b.repeat(3, 1)
    xi_head = torch.cat(xi_copies, dim=0)
    ls_hat = torch.einsum("ak,bkl->bal", U_part.T, lam_star)
    xi_hat = torch.einsum("ah,bhl->bal", U_part.T, xi_head)
    A_star_sum = torch.softmax(beta * lam_star, dim=-1).sum(dim=1)
    y = (A_star_sum * v).sum(dim=-1)
    I2 = torch.eye(2, dtype=DTYPE, device=dev)

    def _solve_moreau_k4(
        w_hat: torch.Tensor,
        V_A_inv: torch.Tensor,
        V_B_inv: float,
        t_init: torch.Tensor | None = None,
        max_it_m: int = 60,
        tol_m: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_hat = w_hat.clone() if t_init is None else t_init.clone()
        V_inv = torch.zeros((K, K), dtype=DTYPE, device=dev)
        V_inv[:2, :2] = V_A_inv
        V_inv[2, 2] = V_B_inv
        V_inv[3, 3] = V_B_inv
        diag_prec = torch.diagonal(V_inv)
        precond = (1.0 / (torch.clamp(diag_prec, min=1e-6) + 0.5 * beta * beta)).view(1, K, 1)
        lr = torch.ones((M_eff, 1, 1), dtype=DTYPE, device=dev)

        def _eval(t_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            lam = torch.matmul(U_part, t_cur)
            A = torch.softmax(beta * lam, dim=-1)
            z = (A * v.unsqueeze(1)).sum(dim=-1)
            delta = z.sum(dim=-1) - y
            diff = t_cur - w_hat
            Vinv_diff = torch.einsum("ij,bjl->bil", V_inv, diff)
            obj = 0.5 * delta.square() + 0.5 * (diff * Vinv_diff).sum(dim=(-1, -2))
            g_head = (beta * delta.view(M_eff, 1, 1)) * A * (v.unsqueeze(1) - z.unsqueeze(-1))
            grad = torch.matmul(U_part.T, g_head) + Vinv_diff
            return obj, grad

        obj, grad = _eval(t_hat)
        tol_sq = tol_m * tol_m
        for step in range(max_it_m):
            if step % 4 == 0 and grad.square().sum(dim=(-1, -2)).max().item() < tol_sq:
                break
            t_new = t_hat - (lr * precond) * grad
            obj_new, grad_new = _eval(t_new)
            accept = obj_new <= obj
            acc_mask = accept.view(M_eff, 1, 1)
            t_hat = torch.where(acc_mask, t_new, t_hat)
            grad = torch.where(acc_mask, grad_new, grad)
            obj = torch.where(accept, obj_new, obj)
            lr = torch.where(acc_mask, lr * 1.25, lr * 0.5)
        return t_hat, obj

    # High-alpha initial guess: head 1 ~ w_1*, heads (2,3,4) on K=3 symmetric plateau
    m_A = torch.tensor([[0.90, 0.0], [0.0, 0.52]], dtype=DTYPE, device=dev)
    S_A = torch.tensor([[2e-3, 0.0], [0.0, 2e-2]], dtype=DTYPE, device=dev)
    V_A = torch.tensor([[0.2, 0.0], [0.0, 0.2]], dtype=DTYPE, device=dev)
    S_B = 1e-3
    V_B = 0.2

    results: list[dict[str, float]] = []
    t_cache: torch.Tensor | None = None

    for idx_a, alpha_raw in enumerate(alphas):
        alpha = float(alpha_raw)
        diff = 1.0
        it_budget = max_iter * 2 if idx_a == 0 else max_iter

        for it in range(it_budget):
            V_A_inv = torch.linalg.inv(V_A)
            V_B_inv = 1.0 / max(V_B, 1e-8)
            L_SA = psd_sqrt(S_A, eps=1e-12)

            w_hat = torch.empty_like(xi_hat)
            w_hat[:, :2, :] = (
                torch.einsum("ij,bjl->bil", m_A, ls_hat[:, :2, :])
                + torch.einsum("ij,bjl->bil", L_SA, xi_hat[:, :2, :])
            )
            w_hat[:, 2:, :] = math.sqrt(max(S_B, 1e-12)) * xi_hat[:, 2:, :]

            t_cache, moreau_vals = _solve_moreau_k4(w_hat, V_A_inv, V_B_inv, t_init=t_cache)
            diff_t = t_cache - w_hat
            r_A = torch.einsum("ij,bjl->bil", V_A_inv, diff_t[:, :2, :])
            r_B = V_B_inv * diff_t[:, 2:, :]  # (M_eff, 2, L)

            E_rA_ls = torch.einsum("bil,bjl->ij", r_A, ls_hat[:, :2, :]) / float(M_eff)
            lhs_m = (rho0 / alpha) * V_A + float(L) * I2
            rhs_m = float(L) * m_A + V_A @ E_rA_ls
            m_A_new = torch.linalg.solve(lhs_m, rhs_m)

            E_rA_rA = torch.einsum("bil,bjl->ij", r_A, r_A) / float(M_eff)
            S_A_new = alpha * (V_A @ E_rA_rA @ V_A)
            S_A_new = 0.5 * (S_A_new + S_A_new.T)
            S_B_new = (alpha / float(d_B)) * (V_B ** 2) * r_B.square().sum(dim=(-1, -2)).mean().item()

            min_eig_SA = torch.linalg.eigvalsh(S_A).min().item()
            if min_eig_SA > 1e-7 and S_B > 1e-7:
                L_SA_inv = torch.linalg.inv(L_SA)
                E_rA_xi = torch.einsum("bil,bjl->ij", r_A, xi_hat[:, :2, :]) / float(M_eff)
                drA_dwA = E_rA_xi @ L_SA_inv
                drA_dwA = 0.5 * (drA_dwA + drA_dwA.T)
                drB_dwB = (r_B * xi_hat[:, 2:, :]).sum(dim=(-1, -2)).mean().item() / (float(d_B) * math.sqrt(S_B))
            else:
                HL = K * L
                lam = torch.matmul(U_part, t_cache)
                A = torch.softmax(beta * lam, dim=-1)
                z = (A * v.unsqueeze(1)).sum(dim=-1)
                delta = z.sum(dim=-1) - y
                dv = v.unsqueeze(1) - z.unsqueeze(-1)
                phi = beta * A * dv
                eye_L = torch.eye(L, dtype=DTYPE, device=dev).view(1, 1, L, L)
                dphi = (beta * beta) * (
                    eye_L * (A * dv).unsqueeze(-1)
                    - (A.unsqueeze(-1) * A.unsqueeze(-2)) * (dv.unsqueeze(-1) + dv.unsqueeze(-2))
                )
                J_head = torch.einsum("bhl,bkp->bhklp", phi, phi)
                idx_h = torch.arange(K, device=dev)
                J_head[:, idx_h, idx_h, :, :] += delta.view(M_eff, 1, 1, 1) * dphi
                J_hat = torch.einsum("ah,bhklp,ck->balcp", U_part.T, J_head, U_part.T).reshape(M_eff, HL, HL)
                V_full = torch.zeros((K, K), dtype=DTYPE, device=dev)
                V_full[:2, :2] = V_A
                V_full[2, 2] = V_B
                V_full[3, 3] = V_B
                V_kron = torch.kron(V_full, torch.eye(L, dtype=DTYPE, device=dev))
                lhs_J = torch.eye(HL, dtype=DTYPE, device=dev).unsqueeze(0) + torch.matmul(J_hat, V_kron)
                dr_dw = -torch.linalg.solve(lhs_J, J_hat).reshape(M_eff, K, L, K, L)
                block_tr = torch.einsum("biljl->ij", dr_dw) / float(M_eff)
                drA_dwA = 0.5 * (block_tr[:2, :2] + block_tr[:2, :2].T)
                drB_dwB = 0.5 * (block_tr[2, 2].item() + block_tr[3, 3].item())

            V_A_inv_new = rho0 * I2 - alpha * drA_dwA
            evals_V, evecs_V = torch.linalg.eigh(V_A_inv_new)
            V_A_new = (evecs_V / torch.clamp(evals_V, min=1e-4).unsqueeze(0)) @ evecs_V.T
            V_B_new = 1.0 / max(rho0 - alpha * drB_dwB, 1e-4)

            diff = max(
                (m_A_new - m_A).abs().max().item(),
                (S_A_new - S_A).abs().max().item(),
                abs(S_B_new - S_B),
                (V_A_new - V_A).abs().max().item(),
                abs(V_B_new - V_B),
            )
            m_A = damping * m_A_new + (1.0 - damping) * m_A
            S_A = damping * S_A_new + (1.0 - damping) * S_A
            S_B = max(damping * S_B_new + (1.0 - damping) * S_B, 1e-10)
            V_A = damping * V_A_new + (1.0 - damping) * V_A
            V_B = damping * V_B_new + (1.0 - damping) * V_B
            if diff < tol:
                break

        V_A_inv = torch.linalg.inv(V_A)
        V_B_inv = 1.0 / max(V_B, 1e-8)
        L_SA = psd_sqrt(S_A, eps=1e-12)
        w_hat = torch.empty_like(xi_hat)
        w_hat[:, :2, :] = (
            torch.einsum("ij,bjl->bil", m_A, ls_hat[:, :2, :])
            + torch.einsum("ij,bjl->bil", L_SA, xi_hat[:, :2, :])
        )
        w_hat[:, 2:, :] = math.sqrt(S_B) * xi_hat[:, 2:, :]
        t_cache, moreau_vals = _solve_moreau_k4(w_hat, V_A_inv, V_B_inv, t_init=t_cache)

        f_erm = (
            0.5 * rho0 * (torch.trace(S_A + m_A @ m_A.T).item() + float(d_B) * S_B)
            - 0.5 * (torch.trace(V_A_inv @ S_A).item() + float(d_B) * S_B * V_B_inv)
            + alpha * moreau_vals.mean().item()
        )
        lam_te = torch.matmul(U_part, w_hat)
        A_sum = torch.softmax(beta * lam_te, dim=-1).sum(dim=1)
        E_g = 0.5 * (A_sum - A_star_sum).square().sum(dim=-1).mean().item()

        m_hat_full = torch.zeros((K, K), dtype=DTYPE, device=dev)
        m_hat_full[:2, :2] = m_A
        M_canon = (U_part @ m_hat_full @ U_part.T).cpu().numpy()
        results.append({
            "alpha": alpha, "m11": float(M_canon[0, 0]), "m22": float(M_canon[1, 1]),
            "S_B": S_B, "V_B": V_B, "f_erm": f_erm, "E_g": E_g, "diff": diff,
        })
        if verbose:
            print(f"[RS S1xS3] alpha={alpha:5.2f} | m11={M_canon[0,0]:.3f} | m22={M_canon[1,1]:.3f} | E_g={E_g:.4f}")

    return results


# ---------------------------------------------------------------------------
# Trainable-a RS solver and (alpha, lambda) pruning phase diagram (Section 7.3)
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_rs_trainable_a_branch(
    alphas: np.ndarray,
    K: int,
    m_act: int = 1,
    rho0: float = 0.05,
    rho_a: float = 0.05,
    beta: float = 2.5,
    L: int = 3,
    M: int = 2400,
    seed: int = 42,
    max_iter: int = 700,
    damping: float = 0.45,
    tol: float = 1e-5,
    device: str = "cpu",
    verbose: bool = False,
) -> list[dict[str, float]]:
    """Solve the S_K wr S_{m_act} RS equations with deterministic trainable output weight a_h = a
    under physical penalties (rho0 / 2) sum ||w_h||^2 / d + (rho_a / 2) sum a_h^2 (Section 7.3).
    """
    prev_threads = torch.get_num_threads()
    try:
        if device == "cpu":
            torch.set_num_threads(1)
        H = K * m_act
        sqrt_m = math.sqrt(m_act)
        d_spec = float(K - 1)
        d_intra = float(K * (m_act - 1))

        data = sample_disorder_multihead(M=M, K=K, m=m_act, L=L, beta=beta, seed=seed, antithetic=True, device=device)
        dev = data["lam_star_hat"].device
        lam_star_hat, xi_hat, U_H, v, y = data["lam_star_hat"], data["xi_hat"], data["U_H"], data["v"], data["y"]

        # Start from high-alpha specialized guess
        a_val = 1.0 / float(m_act)
        m_p, m_spec = 0.90, 0.90
        S_p, S_spec, S_intra = 2e-3, 2e-3, (1e-3 if m_act > 1 else 0.0)
        V_p = V_spec = V_intra = 1.0 / (rho0 + 0.5 * float(alphas[0]))
        t_cache: torch.Tensor | None = None
        results: list[dict[str, float]] = []

        for idx_a, alpha_raw in enumerate(alphas):
            alpha = float(alpha_raw)
            diff = 1.0
            it_budget = max_iter * 2 if idx_a == 0 else max_iter

            for it in range(it_budget):
                V_vec = torch.empty((H,), dtype=DTYPE, device=dev)
                V_vec[0], V_vec[1:K] = V_p, V_spec
                if m_act > 1:
                    V_vec[K:] = V_intra

                w_hat = torch.empty_like(xi_hat)
                w_hat[:, 0, :] = sqrt_m * m_p * lam_star_hat[:, 0, :] + math.sqrt(max(S_p, 1e-12)) * xi_hat[:, 0, :]
                w_hat[:, 1:K, :] = sqrt_m * m_spec * lam_star_hat[:, 1:K, :] + math.sqrt(max(S_spec, 1e-12)) * xi_hat[:, 1:K, :]
                if m_act > 1:
                    w_hat[:, K:, :] = math.sqrt(max(S_intra, 1e-12)) * xi_hat[:, K:, :]

                t_cache, moreau_vals = solve_moreau_batch_mh(
                    w_hat, V_vec, data, beta, K, m_act, symmetric=False, a_weight=a_val, t_init=t_cache
                )

                # Closed-form linear saddle-point update for scalar a
                lam_prox = torch.matmul(U_H, t_cache)
                A_prox = torch.softmax(beta * lam_prox, dim=-1)
                Z_sum = (A_prox * v.unsqueeze(1)).sum(dim=(-1, -2))  # (M,)
                a_new = (alpha * (y * Z_sum).mean().item()) / (rho_a * float(H) + alpha * Z_sum.square().mean().item())

                r_hat = (t_cache - w_hat) / V_vec.view(1, H, 1)
                r_p, r_spec = r_hat[:, 0, :], r_hat[:, 1:K, :]

                dot_p = (r_p * lam_star_hat[:, 0, :]).sum(dim=-1).mean().item()
                dot_spec = (r_spec * lam_star_hat[:, 1:K, :]).sum(dim=(-1, -2)).mean().item() / d_spec

                m_p_new = (L * m_p + (V_p / sqrt_m) * dot_p) / (rho0 * V_p / alpha + L)
                m_spec_new = (L * m_spec + (V_spec / sqrt_m) * dot_spec) / (rho0 * V_spec / alpha + L)

                S_p_new = alpha * (V_p ** 2) * r_p.square().sum(dim=-1).mean().item()
                S_spec_new = (alpha / d_spec) * (V_spec ** 2) * r_spec.square().sum(dim=(-1, -2)).mean().item()
                S_intra_new = (
                    (alpha / d_intra) * (V_intra ** 2) * r_hat[:, K:, :].square().sum(dim=(-1, -2)).mean().item()
                    if m_act > 1 else 0.0
                )

                need_exact = (S_p < 1e-7) or (S_spec < 1e-7) or (m_act > 1 and S_intra < 1e-7)
                exact_tr = _exact_dr_domega_traces(t_cache, V_vec, data, beta, K, m_act, a_weight=a_val) if need_exact else None

                stein_p = exact_tr[0] if (S_p < 1e-7 and exact_tr is not None) else (
                    (r_p * xi_hat[:, 0, :]).sum(dim=-1).mean().item() / math.sqrt(S_p)
                )
                stein_spec = exact_tr[1] if (S_spec < 1e-7 and exact_tr is not None) else (
                    (r_spec * xi_hat[:, 1:K, :]).sum(dim=(-1, -2)).mean().item() / (d_spec * math.sqrt(S_spec))
                )
                V_p_new = 1.0 / max(rho0 - alpha * stein_p, 1e-4)
                V_spec_new = 1.0 / max(rho0 - alpha * stein_spec, 1e-4)

                if m_act > 1:
                    stein_intra = exact_tr[2] if (S_intra < 1e-7 and exact_tr is not None) else (
                        (r_hat[:, K:, :] * xi_hat[:, K:, :]).sum(dim=(-1, -2)).mean().item()
                        / (d_intra * math.sqrt(S_intra))
                    )
                    V_intra_new = 1.0 / max(rho0 - alpha * stein_intra, 1e-4)
                else:
                    V_intra_new = V_intra

                diff = max(
                    abs(a_new - a_val), abs(m_p_new - m_p), abs(m_spec_new - m_spec),
                    abs(S_p_new - S_p), abs(S_spec_new - S_spec), abs(S_intra_new - S_intra),
                    abs(V_p_new - V_p), abs(V_spec_new - V_spec), abs(V_intra_new - V_intra),
                )

                a_val = damping * a_new + (1.0 - damping) * a_val
                m_p = damping * m_p_new + (1.0 - damping) * m_p
                m_spec = damping * m_spec_new + (1.0 - damping) * m_spec
                S_p = max(damping * S_p_new + (1.0 - damping) * S_p, 1e-10)
                S_spec = max(damping * S_spec_new + (1.0 - damping) * S_spec, 1e-10)
                V_p = damping * V_p_new + (1.0 - damping) * V_p
                V_spec = damping * V_spec_new + (1.0 - damping) * V_spec

                if idx_a == 0 and it < 20 and m_act > 1:
                    S_intra = 1e-5
                    V_intra = min(0.2 * V_intra_new + 0.8 * V_intra, 1.0 / rho0)
                    diff = 1.0
                else:
                    S_intra = 0.0 if m_act == 1 else max(damping * S_intra_new + (1.0 - damping) * S_intra, 1e-10)
                    V_intra = damping * V_intra_new + (1.0 - damping) * V_intra

                if diff < tol:
                    break

            # Final free energy and generalization error
            V_vec = torch.empty((H,), dtype=DTYPE, device=dev)
            V_vec[0], V_vec[1:K] = V_p, V_spec
            if m_act > 1:
                V_vec[K:] = V_intra
            w_hat = torch.empty_like(xi_hat)
            w_hat[:, 0, :] = sqrt_m * m_p * lam_star_hat[:, 0, :] + math.sqrt(S_p) * xi_hat[:, 0, :]
            w_hat[:, 1:K, :] = sqrt_m * m_spec * lam_star_hat[:, 1:K, :] + math.sqrt(S_spec) * xi_hat[:, 1:K, :]
            if m_act > 1:
                w_hat[:, K:, :] = math.sqrt(S_intra) * xi_hat[:, K:, :]
            t_cache, moreau_vals = solve_moreau_batch_mh(
                w_hat, V_vec, data, beta, K, m_act, symmetric=False, a_weight=a_val, t_init=t_cache
            )

            tr_S_mm = (S_p + m_act * m_p ** 2) + d_spec * (S_spec + m_act * m_spec ** 2) + d_intra * S_intra
            tr_Vinv_S = S_p / V_p + d_spec * S_spec / V_spec + (d_intra * S_intra / V_intra if m_act > 1 else 0.0)
            f_erm = (
                0.5 * rho0 * tr_S_mm - 0.5 * tr_Vinv_S
                + 0.5 * rho_a * float(H) * (a_val ** 2)
                + alpha * moreau_vals.mean().item()
            )
            lam_te = torch.matmul(U_H, w_hat)
            A_sum = a_val * torch.softmax(beta * lam_te, dim=-1).sum(dim=1)
            E_g = 0.5 * (A_sum - data["A_star_sum"]).square().sum(dim=-1).mean().item()

            results.append({
                "alpha": alpha, "a": a_val, "m_p": m_p, "m_spec": m_spec,
                "S_p": S_p, "S_spec": S_spec, "S_intra": S_intra,
                "V_p": V_p, "V_spec": V_spec, "V_intra": V_intra,
                "f_erm": f_erm, "E_g": E_g, "diff": diff,
            })
            if verbose:
                print(f"[RS train-a m={m_act}, lam={rho_a/rho0:.2f}] alpha={alpha:5.2f} | a={a_val:.4f} | f={f_erm:.5f}")
    finally:
        if device == "cpu":
            torch.set_num_threads(prev_threads)
    return results


def _rs_train_a_worker(args: tuple[Any, ...]) -> list[dict[str, float]]:
    return solve_rs_trainable_a_branch(*args)


def run_rs_pruning_phase_diagram(
    params: dict[str, Any] | None = None,
    save_name: str = "rs_pruning_phase_diagram",
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Compute the RS (alpha, lambda = rho_a / rho0) phase diagram comparing pruned (m_act=1)
    vs split (m_act=2) branches for K = 2, H = 4 (Section 7.3).
    """
    _ensure_pythonpath()
    cfg = {
        "K": 2,
        "rho0": 0.05,
        "lambdas": [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5],
        "alphas": np.unique(np.concatenate([
            np.linspace(0.5, 3.0, 11),
            np.linspace(3.5, 8.0, 10),
            np.linspace(9.0, 14.0, 6),
        ])).tolist(),
        "beta": 2.5,
        "L": 3,
        "M": 2400,
        "max_iter": 700,
        "damping": 0.45,
        "tol": 1e-5,
        "n_workers": min(12, max(1, (os.cpu_count() or 4) - 4)),
        "seed": 42,
    }
    if params:
        cfg.update(params)

    t0 = time.perf_counter()
    alphas_asc = np.sort(np.asarray(cfg["alphas"], dtype=np.float64))
    alphas_desc = alphas_asc[::-1].copy()
    lambdas = [float(l) for l in cfg["lambdas"]]
    rho0 = float(cfg["rho0"])
    K = int(cfg["K"])

    tasks = []
    for lam in lambdas:
        rho_a = lam * rho0
        for m_act in (1, 2):
            args = (
                alphas_desc, K, m_act, rho0, rho_a, float(cfg["beta"]), int(cfg["L"]), int(cfg["M"]),
                int(cfg["seed"]), int(cfg["max_iter"]), float(cfg["damping"]), float(cfg["tol"]), "cpu", False,
            )
            tasks.append(((lam, m_act), args))

    n_w = min(int(cfg["n_workers"]), len(tasks))
    print(f"[RS Pruning] Running {len(tasks)} branches across {len(lambdas)} lambdas on {n_w} procs...", flush=True)

    raw: dict[tuple[float, int], list[dict[str, float]]] = {}
    with ProcessPoolExecutor(max_workers=n_w) as ex:
        futs = {ex.submit(_rs_train_a_worker, args): key for key, args in tasks}
        for done, fut in enumerate(as_completed(futs), 1):
            key = futs[fut]
            raw[key] = fut.result()[::-1]
            print(f"  ({done:02d}/{len(tasks)}) lambda={key[0]:4.2f}, m_act={key[1]} ({time.perf_counter()-t0:.1f}s)", flush=True)

    f_m1 = np.asarray([[r["f_erm"] for r in raw[(l, 1)]] for l in lambdas], dtype=np.float64)
    f_m2 = np.asarray([[r["f_erm"] for r in raw[(l, 2)]] for l in lambdas], dtype=np.float64)
    a_m1 = np.asarray([[r["a"] for r in raw[(l, 1)]] for l in lambdas], dtype=np.float64)
    a_m2 = np.asarray([[r["a"] for r in raw[(l, 2)]] for l in lambdas], dtype=np.float64)
    eg_m1 = np.asarray([[r["E_g"] for r in raw[(l, 1)]] for l in lambdas], dtype=np.float64)
    eg_m2 = np.asarray([[r["E_g"] for r in raw[(l, 2)]] for l in lambdas], dtype=np.float64)

    arrays = {
        "alphas": alphas_asc,
        "lambdas": np.asarray(lambdas, dtype=np.float64),
        "f_m1": f_m1,
        "f_m2": f_m2,
        "df_prune_minus_split": f_m1 - f_m2,
        "a_m1": a_m1,
        "a_m2": a_m2,
        "E_g_m1": eg_m1,
        "E_g_m2": eg_m2,
    }
    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


# ---------------------------------------------------------------------------
# Parallel finite-d ERM validator (fixed-a and trainable-a)
# ---------------------------------------------------------------------------

def _erm_multihead_worker(args: tuple[Any, ...]) -> tuple[float, dict[str, Any]]:
    """Run one finite-d ERM optimization (L-BFGS) for H = m * K heads."""
    alpha, K, m, d, L, beta, rho0, seed, informed, trainable_a, rho_a = args
    torch.set_num_threads(1)

    H = K * m
    g = torch.Generator().manual_seed(seed)
    N = max(1, int(round(alpha * d)))

    raw = torch.randn(d, K, generator=g, dtype=DTYPE)
    Q, _ = torch.linalg.qr(raw, mode="reduced")
    W_star = Q.T * math.sqrt(d)  # (K, d)

    X = torch.randn(N, L, d, generator=g, dtype=DTYPE)
    v = torch.randn(N, L, generator=g, dtype=DTYPE)
    lam_s = torch.einsum("nld,kd->nkl", X, W_star) / math.sqrt(d)
    y = (torch.softmax(beta * lam_s, dim=-1).sum(dim=1) * v).sum(dim=-1)

    X_test = torch.randn(2000, L, d, generator=g, dtype=DTYPE)
    lam_st = torch.einsum("nld,kd->nkl", X_test, W_star) / math.sqrt(d)
    A_star_test = torch.softmax(beta * lam_st, dim=-1).sum(dim=1)

    if informed:
        W_init = W_star.repeat_interleave(m, dim=0) * 0.8 + 0.05 * torch.randn(H, d, generator=g, dtype=DTYPE)
    else:
        W_init = 0.2 * torch.randn(H, d, generator=g, dtype=DTYPE)
    W = W_init.clone().requires_grad_(True)

    if trainable_a:
        a_vec = torch.full((H,), 1.0 / float(m), dtype=DTYPE, requires_grad=True)
        opt_params = [W, a_vec]
    else:
        a_vec = torch.full((H,), 1.0 / float(m), dtype=DTYPE, requires_grad=False)
        opt_params = [W]

    opt = torch.optim.LBFGS(
        opt_params, lr=1.0, max_iter=600, tolerance_grad=1e-9,
        tolerance_change=1e-11, history_size=40, line_search_fn="strong_wolfe",
    )

    def eval_loss() -> torch.Tensor:
        lam = torch.matmul(X, W.T) / math.sqrt(d)  # (N, L, H)
        A = torch.softmax(beta * lam, dim=1)       # (N, L, H)
        A_sum = (A * a_vec.view(1, 1, H)).sum(dim=-1)
        y_hat = (A_sum * v).sum(dim=-1)
        loss = 0.5 * (y_hat - y).square().sum() / d
        if trainable_a:
            reg = (0.5 * rho0) * W.square().sum() / d + (0.5 * rho_a) * a_vec.square().sum()
        else:
            reg = (0.5 * rho0 / float(m)) * W.square().sum() / d
        return loss + reg

    def closure() -> torch.Tensor:
        opt.zero_grad()
        total = eval_loss()
        total.backward()
        return total

    opt.step(closure)

    with torch.no_grad():
        f_erm = eval_loss().item()
        M = ((W @ W_star.T) / d).numpy()
        C = ((W @ W.T) / d).numpy()
        S = C - M @ M.T

        lam_t = torch.einsum("nld,hd->nhl", X_test, W) / math.sqrt(d)
        A_t = (torch.softmax(beta * lam_t, dim=-1) * a_vec.view(1, H, 1)).sum(dim=1)
        E_g = 0.5 * (A_t - A_star_test).square().sum(dim=-1).mean().item()

        m_p = float(M.sum() / H)
        S_perp = float((np.trace(S) - S.sum() / H) / (H - 1))
        S_intra = 0.0

        if m == 1:
            best_perm = max(permutations(range(K)), key=lambda p: sum(M[p[k], k] for k in range(K)))
            M_perm = M[list(best_perm), :]
            diag = np.diag(M_perm)
            m_spec = float(diag.mean() - (M_perm.sum() - diag.sum()) / (K * (K - 1)))
            S_spec = S_perp
            M_no_diag = M_perm.copy()
            np.fill_diagonal(M_no_diag, -np.inf)
            n_rec = int(((diag - M_no_diag.max(axis=1)) > 0.25).sum())
        else:
            M_perm = M.copy()
            best_k = np.argmax(M, axis=1)
            max_ov = np.max(M, axis=1)
            M_sorted = np.sort(M, axis=1)
            margins = M_sorted[:, -1] - M_sorted[:, -2]
            spec_heads = margins > 0.25
            counts = np.bincount(best_k[spec_heads], minlength=K)
            n_rec = int((counts > 0).sum())
            m_spec = float(max_ov.mean() - (M.sum() - max_ov.sum()) / (H * (K - 1)))

            # Exact S_spec and S_intra projection when clusters are balanced (m heads per teacher)
            all_counts = np.bincount(best_k, minlength=K)
            if np.all(all_counts == m):
                order = np.concatenate([np.where(best_k == k)[0] for k in range(K)])
                S_ord = S[np.ix_(order, order)]
                U_H_np = build_wreath_basis(K, m, dtype=DTYPE)[0].numpy()
                S_eig = np.diag(U_H_np.T @ S_ord @ U_H_np)
                S_spec = float(S_eig[1:K].mean())
                S_intra = float(S_eig[K:].mean())
            else:
                S_spec = S_perp
                S_intra = S_perp

    return (alpha, {
        "m_p": m_p, "m_spec": m_spec, "S_spec": S_spec, "S_intra": S_intra, "S_perp": S_perp,
        "f_erm": f_erm, "E_g": E_g, "n_rec": n_rec, "M_perm": M_perm,
        "a_sorted": np.sort(np.abs(a_vec.detach().cpu().numpy())),
    })


def run_erm_multihead(
    K: int,
    m: int = 1,
    informed: bool = False,
    trainable_a: bool = False,
    params: dict[str, Any] | None = None,
    save_name: str | None = None,
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Run parallel finite-d ERM (L-BFGS) across alpha for H = m * K."""
    _ensure_pythonpath()
    cfg = {
        "K": K, "m": m, "H": K * m, "L": 3, "beta": 2.5,
        "rho0": 0.05, "rho_a": 0.05, "d": 350,
        "alphas": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0],
        "n_seeds": 15, "informed": informed, "trainable_a": trainable_a,
        "n_workers": min(20, max(1, (os.cpu_count() or 4) - 4)), "seed": 42,
    }
    if params:
        cfg.update(params)
    if save_name is None:
        tag = "informed" if cfg["informed"] else "isotropic"
        a_tag = "_trainA" if cfg["trainable_a"] else ""
        save_name = f"erm_K{K}_H{K * m}_{tag}{a_tag}"

    t0 = time.perf_counter()
    alphas = [float(a) for a in cfg["alphas"]]
    n_seeds = int(cfg["n_seeds"])
    d, L, beta = int(cfg["d"]), int(cfg["L"]), float(cfg["beta"])
    rho0, rho_a = float(cfg["rho0"]), float(cfg["rho_a"])
    base_seed = int(cfg["seed"])

    tasks = [
        (a, K, m, d, L, beta, rho0, base_seed + 1000 * i + s, bool(cfg["informed"]), bool(cfg["trainable_a"]), rho_a)
        for i, a in enumerate(alphas) for s in range(n_seeds)
    ]

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    n_workers = min(int(cfg["n_workers"]), len(tasks), 20)
    print(f"[ERM K={K}, H={K*m}, inf={cfg['informed']}, trainA={cfg['trainable_a']}] {len(tasks)} runs on {n_workers} procs...", flush=True)

    by_alpha: dict[float, list[dict[str, Any]]] = {a: [] for a in alphas}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_erm_multihead_worker, task) for task in tasks]
        for done, fut in enumerate(as_completed(futs), 1):
            a, res = fut.result()
            by_alpha[a].append(res)
            if done % 15 == 0 or done == len(tasks):
                print(f"  progress: {done}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    arrays: dict[str, np.ndarray] = {"alphas": np.asarray(alphas, dtype=np.float64)}
    for k in ("m_p", "m_spec", "S_spec", "S_intra", "S_perp", "f_erm", "E_g", "n_rec"):
        arrays[k] = np.asarray([[r[k] for r in by_alpha[a]] for a in alphas], dtype=np.float64)
    arrays["M_perm"] = np.asarray([[r["M_perm"] for r in by_alpha[a]] for a in alphas], dtype=np.float64)
    arrays["a_sorted"] = np.asarray([[r["a_sorted"] for r in by_alpha[a]] for a in alphas], dtype=np.float64)

    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays