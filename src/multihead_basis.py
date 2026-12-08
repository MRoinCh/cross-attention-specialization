"""Group-theoretic bases (S_K wr S_m, S_p x S_{K-p}), cyclic Z_K antithetic sampling,
and analytical/semi-analytical spectral & fixed-point calculators for Sections 5-7.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


def _resolve_device(device: torch.device | str) -> torch.device:
    """Resolve requested device with automatic fallback to CPU if CUDA is unavailable."""
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def helmert_matrix(
    n: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return an n x n orthonormal Helmert matrix with first column (1/sqrt(n)) * 1_n.

    For n = 2, this reproduces e_+ = (1, 1)/sqrt(2), e_- = (1, -1)/sqrt(2).
    """
    U = torch.zeros((n, n), dtype=dtype, device=device)
    U[:, 0] = 1.0 / math.sqrt(n)
    for j in range(1, n):
        norm = math.sqrt(j * (j + 1))
        U[:j, j] = 1.0 / norm
        U[j, j] = -float(j) / norm
    return U


def build_wreath_basis(
    K: int,
    m: int = 1,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct orthonormal eigenbases U_H (H x H) for S_K wr S_m and U_K (K x K) for S_K.

    Head index convention: h = c * m + r, with cluster c in {0..K-1} and twin r in {0..m-1}.
    Columns of U_H are ordered by irreducible sector:
      - [0]     : global mode (+)          , multiplicity d_+     = 1
      - [1:K]   : specialization (spec)    , multiplicity d_spec  = K - 1
      - [K:m*K] : intra-cluster (intra)    , multiplicity d_intra = K * (m - 1)
    """
    U_K = helmert_matrix(K, dtype=dtype, device=device)
    U_m = helmert_matrix(m, dtype=dtype, device=device)
    u_plus_m = U_m[:, :1]  # (m, 1)

    cols = [
        torch.kron(U_K[:, :1], u_plus_m),  # (+)    : (H, 1)
        torch.kron(U_K[:, 1:], u_plus_m),  # (spec) : (H, K - 1)
    ]
    if m > 1:
        I_K = torch.eye(K, dtype=dtype, device=device)
        cols.append(torch.kron(I_K, U_m[:, 1:]))  # (intra): (H, K*(m-1))

    U_H = torch.cat(cols, dim=1)
    return U_H, U_K


def build_partial_basis(
    K: int,
    n_spec: int = 1,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Construct orthonormal basis U in O(K) adapted to partial symmetry S_{K - n_spec}.

    The first `n_spec` heads are individually specialized (canonical basis vectors), while
    the remaining `K - n_spec` heads are hybridized and rotated by a Helmert block:
      - [0 : n_spec]          : specialized heads
      - [n_spec]              : symmetric barycenter of the hybridized block
      - [n_spec + 1 : K]      : antisymmetric modes of the hybridized block (zero overlap)

    For K = 3, n_spec = 1 (S_1 x S_2), columns are [e_1, (e_2 + e_3)/sqrt(2), (e_2 - e_3)/sqrt(2)].
    """
    if not (1 <= n_spec < K):
        raise ValueError(f"Expected 1 <= n_spec < K, got n_spec={n_spec}, K={K}.")
    I_spec = torch.eye(n_spec, dtype=dtype, device=device)
    U_hyb = helmert_matrix(K - n_spec, dtype=dtype, device=device)
    return torch.block_diag(I_spec, U_hyb)


def cyclic_antithetic_noise(
    shape_base: tuple[int, ...],
    K: int,
    m: int,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Generate Z_K-antithetic Gaussian noise in the head basis by cyclically shifting clusters.

    Parameters
    ----------
    shape_base : tuple
        (M_base, *trailing_dims), where trailing_dims is e.g. (L,) for RS or (K_steps, L) for DMFT.

    Returns
    -------
    xi_head : Tensor of shape (K * M_base, K * m, *trailing_dims)
    """
    M_base = shape_base[0]
    trailing = shape_base[1:]
    xi_base = torch.randn((M_base, K, m, *trailing), generator=generator, dtype=dtype, device=device)
    copies = [torch.roll(xi_base, shifts=j, dims=1) for j in range(K)]
    return torch.cat(copies, dim=0).reshape(K * M_base, K * m, *trailing)


@torch.no_grad()
def compute_theoretical_gamma_K(
    K: int,
    L: int = 3,
    beta: float = 2.5,
    M_mc: int = 200_000,
    seed: int = 0,
    device: torch.device | str = "cuda",
) -> dict[str, float]:
    """Compute online symmetric plateau m_s(K), Lyapunov exponent gamma(K),
    exact cubic-Landau coefficient kappa(K), and plateau error E_g^sym(K) (alpha -> inf).

    Expansion around the symmetric plateau:
        dm_spec / dtau_tilde = gamma(K) * m_spec + kappa(K) * m_spec^2 + O(m_spec^3).
    """
    dev = _resolve_device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    lam_star = torch.randn((M_mc, L, K), generator=gen, dtype=torch.float64, device=dev)
    s_lam = lam_star.sum(dim=-1)  # (M_mc, L)
    A_star_sum = torch.softmax(beta * lam_star, dim=1).sum(dim=-1)  # (M_mc, L)

    def dm_s_dtau(ms: float) -> float:
        A_bar = torch.softmax(beta * ms * s_lam, dim=1)
        dA_bar = float(K) * A_bar - A_star_sum
        dA_c = dA_bar - (A_bar * dA_bar).sum(dim=1, keepdim=True)
        cov = (A_bar * dA_c * s_lam).sum(dim=1)
        return -(beta / float(K)) * cov.mean().item()

    lo, hi = 0.005, 1.2
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if dm_s_dtau(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    m_s = 0.5 * (lo + hi)

    A_bar = torch.softmax(beta * m_s * s_lam, dim=1)
    dA_bar = float(K) * A_bar - A_star_sum
    dA_c = dA_bar - (A_bar * dA_bar).sum(dim=1, keepdim=True)  # (M_mc, L)

    # Centered teacher fields tilde_lam_k = lam_k* - (1/K) sum_j lam_j*, and u_k = tilde_lam_k - <tilde_lam_k>_{A_bar}
    tilde_lam = lam_star - s_lam.unsqueeze(-1) / float(K)  # (M_mc, L, K)
    mean_tl = (A_bar.unsqueeze(-1) * tilde_lam).sum(dim=1, keepdim=True)
    u = tilde_lam - mean_tl  # (M_mc, L, K)

    w = (A_bar * dA_c).unsqueeze(-1)  # (M_mc, L, 1)
    cov_u2 = (w * (u ** 2)).sum(dim=1)  # (M_mc, K)
    cov_u3 = (w * (u ** 3)).sum(dim=1)  # (M_mc, K)
    cov_u1 = (w * u).sum(dim=1)         # (M_mc, K)
    var_u = (A_bar.unsqueeze(-1) * (u ** 2)).sum(dim=1)  # (M_mc, K)

    pref = float(K) / float(K - 1)
    gamma = -pref * (beta ** 2) * cov_u2.mean().item()
    kappa = -0.5 * pref * (beta ** 3) * (cov_u3 - 3.0 * cov_u1 * var_u).mean().item()
    E_g_sym = 0.5 * (dA_bar ** 2).sum(dim=1).mean().item()

    return {
        "K": float(K),
        "m_s": m_s,
        "m_plus": float(K) * m_s,
        "gamma": gamma,
        "kappa": kappa,
        "slope_1_over_2gamma": 1.0 / (2.0 * gamma),
        "E_g_sym": E_g_sym,
    }


@torch.no_grad()
def compute_trainable_a_plateau(
    K: int,
    L: int = 3,
    beta: float = 2.5,
    M_mc: int = 200_000,
    seed: int = 0,
    device: torch.device | str = "cuda",
) -> dict[str, float]:
    """Compute renormalized symmetric plateau (m_s*, A_tot*) and Lyapunov rate gamma_sym
    for trainable output weights a_h in the online limit (Section 7.2).
    """
    dev = _resolve_device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    lam_star = torch.randn((M_mc, L, K), generator=gen, dtype=torch.float64, device=dev)
    s_lam = lam_star.sum(dim=-1)
    A_star_sum = torch.softmax(beta * lam_star, dim=1).sum(dim=-1)

    def A_tot_opt(A_bar: torch.Tensor) -> float:
        num = (A_bar * A_star_sum).sum(dim=1).mean().item()
        den = (A_bar ** 2).sum(dim=1).mean().item()
        return num / den

    def dm_s_dtau(ms: float) -> float:
        A_bar = torch.softmax(beta * ms * s_lam, dim=1)
        A_tot = A_tot_opt(A_bar)
        dA_bar = A_tot * A_bar - A_star_sum
        dA_c = dA_bar - (A_bar * dA_bar).sum(dim=1, keepdim=True)
        cov = (A_bar * dA_c * s_lam).sum(dim=1)
        return -(beta / float(K)) * cov.mean().item()

    lo, hi = 0.005, 1.2
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if dm_s_dtau(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    m_s = 0.5 * (lo + hi)

    A_bar = torch.softmax(beta * m_s * s_lam, dim=1)
    A_tot = A_tot_opt(A_bar)
    dA_bar = A_tot * A_bar - A_star_sum
    dA_c = dA_bar - (A_bar * dA_bar).sum(dim=1, keepdim=True)

    tilde_lam = lam_star - s_lam.unsqueeze(-1) / float(K)
    u = tilde_lam - (A_bar.unsqueeze(-1) * tilde_lam).sum(dim=1, keepdim=True)
    cov_u2 = ((A_bar * dA_c).unsqueeze(-1) * (u ** 2)).sum(dim=1)

    gamma_sym = -(float(K) / float(K - 1)) * (beta ** 2) * cov_u2.mean().item()
    E_g_sym = 0.5 * (dA_bar ** 2).sum(dim=1).mean().item()

    return {
        "K": float(K),
        "m_s": m_s,
        "A_tot": A_tot,
        "a_bar_per_teacher": A_tot / float(K),
        "gamma_sym": gamma_sym,
        "E_g_sym": E_g_sym,
    }


@torch.no_grad()
def compute_rs_linear_stability(
    alpha: float,
    K: int,
    m_p: float,
    S_p_bar: float,
    V_p: float,
    rho0: float = 0.05,
    beta: float = 2.5,
    L: int = 3,
    M_mc: int = 20_000,
    seed: int = 42,
    reg_eig: float = 1e-3,
    max_iter_V: int = 200,
    device: torch.device | str = "cuda",
) -> dict[str, float]:
    """Compute exact RS linear stability indicators around the symmetric branch for general (K, m).

    Because the symmetric branch and orthogonal Hessian H_perp are strictly independent of m
    under S_K wr S_m scaling (S_p_bar = S_+ / m), this yields:
      - V_perp        : orthogonal susceptibility solving V_perp^{-1} = rho0 + alpha E[Tr(K_perp)]
      - gamma_eff     : specialization linear growth rate (instability when alpha * gamma_eff > rho0)
      - spec_ratio    : alpha * gamma_eff / rho0  (> 1 => linearly unstable to specialization)
      - decorr_index  : alpha * V_perp^2 * E[Tr(K_perp^2)] (> 1 => S_spec, S_intra > 0 instability)
      - frac_nonconvex: fraction of MC samples where min eig(I_L + V_perp H_perp) <= 0
    """
    dev = _resolve_device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)

    lam_star = torch.randn((M_mc, L, K), generator=gen, dtype=torch.float64, device=dev)
    v = torch.randn((M_mc, L), generator=gen, dtype=torch.float64, device=dev)
    xi_p = torch.randn((M_mc, L), generator=gen, dtype=torch.float64, device=dev)

    s_lam = lam_star.sum(dim=-1)  # (M_mc, L)
    A_star_sum = torch.softmax(beta * lam_star, dim=1).sum(dim=-1)
    y = (A_star_sum * v).sum(dim=-1)  # (M_mc,)

    # Symmetric cavity field bar_omega = (m_p / K) * sum_k lam_k* + sqrt(S_p_bar / K) * xi_p
    w_bar = (m_p / float(K)) * s_lam + math.sqrt(max(S_p_bar, 1e-14) / float(K)) * xi_p
    inv_V_bar = float(K) / max(V_p, 1e-8)

    # Solve 1-mode symmetric Moreau problem: min_{t} 0.5*(K*z(t) - y)^2 + 0.5*inv_V_bar*||t - w_bar||^2
    t = w_bar.clone()
    precond = 1.0 / (inv_V_bar + 0.5 * (K * beta) ** 2)
    lr = torch.ones((M_mc, 1), dtype=torch.float64, device=dev)

    def _eval_sym(t_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        A = torch.softmax(beta * t_cur, dim=-1)
        z = (A * v).sum(dim=-1, keepdim=True)
        delta = float(K) * z.squeeze(-1) - y
        diff = t_cur - w_bar
        obj = 0.5 * delta.square() + 0.5 * inv_V_bar * diff.square().sum(dim=-1)
        grad = (float(K) * beta) * delta.unsqueeze(-1) * A * (v - z) + inv_V_bar * diff
        return obj, grad

    obj, grad = _eval_sym(t)
    for step in range(80):
        if step % 4 == 0 and grad.square().sum(dim=-1).max().item() < 1e-14:
            break
        t_new = t - (lr * precond) * grad
        obj_new, grad_new = _eval_sym(t_new)
        accept = obj_new <= obj
        t = torch.where(accept.unsqueeze(-1), t_new, t)
        grad = torch.where(accept.unsqueeze(-1), grad_new, grad)
        obj = torch.where(accept, obj_new, obj)
        lr = torch.where(accept.unsqueeze(-1), lr * 1.25, lr * 0.5)

    # Exact L x L orthogonal Hessian H_perp = diag(q) - q A_bar^T - A_bar q^T
    A_bar = torch.softmax(beta * t, dim=-1)
    z_bar = (A_bar * v).sum(dim=-1, keepdim=True)
    delta_bar = float(K) * z_bar.squeeze(-1) - y  # (M_mc,)
    q = (beta ** 2) * delta_bar.unsqueeze(-1) * A_bar * (v - z_bar)  # (M_mc, L)

    H_perp = torch.diag_embed(q) - q.unsqueeze(-1) * A_bar.unsqueeze(-2) - A_bar.unsqueeze(-1) * q.unsqueeze(-2)
    evals, evecs = torch.linalg.eigh(H_perp)  # (M_mc, L), (M_mc, L, L)

    # Project centered teacher fields tilde_lam onto eigenbasis of H_perp
    tilde_lam = lam_star - s_lam.unsqueeze(-1) / float(K)  # (M_mc, L, K)
    proj = torch.einsum("mlj,mlk->mjk", evecs, tilde_lam)  # (M_mc, L, K)
    proj_sq_mean = proj.square().mean(dim=-1)  # (M_mc, L)

    # Solve scalar fixed point: V_perp^{-1} = rho0 + alpha * E[Tr(K_perp(V_perp))]
    V_perp = V_p
    for _ in range(max_iter_V):
        denom = torch.clamp(1.0 + V_perp * evals, min=reg_eig)
        tr_K = (evals / denom).sum(dim=-1).mean().item()
        V_new = 1.0 / max(rho0 + alpha * tr_K, 1e-4)
        if abs(V_new - V_perp) < 1e-8:
            V_perp = V_new
            break
        V_perp = 0.5 * V_perp + 0.5 * V_new

    denom_raw = 1.0 + V_perp * evals
    frac_nonconvex = (denom_raw.min(dim=-1).values <= 0.0).to(torch.float64).mean().item()
    denom_safe = torch.clamp(denom_raw, min=reg_eig)
    kappa_eigs = evals / denom_safe  # eigenvalues of K_perp

    gamma_eff = (float(K) / float(K - 1)) * ((-kappa_eigs) * proj_sq_mean).sum(dim=-1).mean().item()
    tr_K2 = kappa_eigs.square().sum(dim=-1).mean().item()
    decorr_index = alpha * (V_perp ** 2) * tr_K2

    return {
        "alpha": float(alpha),
        "K": float(K),
        "V_perp": V_perp,
        "gamma_eff": gamma_eff,
        "spec_ratio": alpha * gamma_eff / rho0,
        "decorr_index": decorr_index,
        "frac_nonconvex": frac_nonconvex,
    }


def solve_frustrated_fixed_point(
    beta: float = 2.5,
    L: int = 3,
    reg_eff: float = 0.0,
    M_mc: int = 200_000,
    seed: int = 0,
    device: torch.device | str = "cuda",
) -> dict[str, float]:
    """Compute the exact variational fixed point (mu_par, mu_perp, mu_s) for frustrated H=3, K=2
    with fixed output weights a_h = 2/3 in the large-alpha limit (Section 6).

    Minimizes E_g(mu_par, mu_perp, mu_s) + reg_eff * (mu_par^2 + mu_perp^2 + mu_s^2),
    initialized at the exact small-beta analytical solution ((2+sqrt(6))/4, (2-sqrt(6))/4, 1/2).
    """
    dev = _resolve_device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    with torch.no_grad():
        lam_star = torch.randn((M_mc, L, 2), generator=gen, dtype=torch.float64, device=dev)
        l1, l2 = lam_star[:, :, 0], lam_star[:, :, 1]
        A_star_sum = torch.softmax(beta * l1, dim=-1) + torch.softmax(beta * l2, dim=-1)

    init_vals = [(2.0 + math.sqrt(6.0)) / 4.0, (2.0 - math.sqrt(6.0)) / 4.0, 0.5]
    theta = torch.tensor(init_vals, dtype=torch.float64, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS(
        [theta], lr=1.0, max_iter=120, tolerance_grad=1e-12,
        tolerance_change=1e-14, line_search_fn="strong_wolfe",
    )

    def _eg_only(th: torch.Tensor) -> torch.Tensor:
        mp, mq, ms = th[0], th[1], th[2]
        A1 = torch.softmax(beta * (mp * l1 + mq * l2), dim=-1)
        A2 = torch.softmax(beta * (mq * l1 + mp * l2), dim=-1)
        A3 = torch.softmax(beta * (ms * (l1 + l2)), dim=-1)
        dA = (2.0 / 3.0) * (A1 + A2 + A3) - A_star_sum
        return 0.5 * dA.square().sum(dim=-1).mean()

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = _eg_only(theta) + reg_eff * theta.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        eg_val = _eg_only(theta).item()
        mp, mq, ms = theta.detach().cpu().tolist()

    return {
        "beta": float(beta),
        "L": float(L),
        "reg_eff": float(reg_eff),
        "mu_par": mp,
        "mu_perp": mq,
        "mu_s": ms,
        "E_g_frust": eg_val,
    }


def compute_hierarchical_cascade_spectrum(
    norms: list[float] | np.ndarray,
    L: int = 3,
    beta: float = 2.5,
    M_mc: int = 150_000,
    seed: int = 0,
    device: torch.device | str = "cuda",
) -> list[dict[str, Any]]:
    """Compute sequential symmetric plateaus and exact stability operators Gamma^{(s)}
    for hierarchical teachers w_k* = nu_k * u_k* (Section 6).

    At stage s (0 <= s <= K - 2), teachers 0..s-1 are assumed recovered and the remaining
    K_s = K - s heads sit on the reduced symmetric plateau bar_w^{(s)}.
    """
    dev = _resolve_device(device)
    norms_arr = np.asarray(norms, dtype=np.float64)
    K = len(norms_arr)
    gen = torch.Generator(device=dev).manual_seed(seed)

    with torch.no_grad():
        xi_all = torch.randn((M_mc, L, K), generator=gen, dtype=torch.float64, device=dev)

    stages: list[dict[str, Any]] = []
    for s in range(K - 1):
        K_s = K - s
        nu_rem = torch.tensor(norms_arr[s:], dtype=torch.float64, device=dev)
        xi_rem = xi_all[:, :, s:]  # (M_mc, L, K_s)

        with torch.no_grad():
            A_star_sum = torch.softmax(beta * xi_rem * nu_rem.view(1, 1, K_s), dim=1).sum(dim=-1)

        m_vec = torch.full((K_s,), 0.25 / float(K_s), dtype=torch.float64, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS(
            [m_vec], lr=1.0, max_iter=100, tolerance_grad=1e-11,
            tolerance_change=1e-13, line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            opt.zero_grad()
            lam_bar = torch.einsum("mlk,k->ml", xi_rem, m_vec)
            A_bar = torch.softmax(beta * lam_bar, dim=1)
            dA = float(K_s) * A_bar - A_star_sum
            loss = 0.5 * dA.square().sum(dim=1).mean()
            loss.backward()
            return loss

        opt.step(closure)

        with torch.no_grad():
            lam_bar = torch.einsum("mlk,k->ml", xi_rem, m_vec)
            A_bar = torch.softmax(beta * lam_bar, dim=1)
            dA_bar = float(K_s) * A_bar - A_star_sum
            E_g_plateau = 0.5 * dA_bar.square().sum(dim=1).mean().item()

            dA_c = dA_bar - (A_bar * dA_bar).sum(dim=1, keepdim=True)
            u = xi_rem - (A_bar.unsqueeze(-1) * xi_rem).sum(dim=1, keepdim=True)  # (M_mc, L, K_s)
            w = A_bar * dA_c  # (M_mc, L)
            Gamma = -(beta ** 2) * torch.einsum("ml,mli,mlj->ij", w, u, u) / float(M_mc)

            eigvals, eigvecs = torch.linalg.eigh(Gamma)
            # Sort descending
            order = torch.argsort(eigvals, descending=True)
            eigvals = eigvals[order].cpu().numpy()
            eigvecs = eigvecs[:, order].cpu().numpy()

            stages.append({
                "stage": s,
                "K_remaining": K_s,
                "norms_remaining": norms_arr[s:].copy(),
                "m_plateau": m_vec.detach().cpu().numpy().copy(),
                "E_g_plateau": E_g_plateau,
                "Gamma": Gamma.cpu().numpy(),
                "eigvals": eigvals,
                "eigvecs": eigvecs,
                "gamma_max": float(eigvals[0]),
                "dominant_vec": eigvecs[:, 0].copy(),
            })

    return stages