"""Exact discrete-time DMFT solvers and finite-d GD cross-validation for Sections 5-7:
  - Fixed-a S_K (m = 1, 2 modes) and S_K wr S_m (H = mK, 3 modes) DMFT solver
  - Exact post-convergence dissection of the linearized instability kernel K_spec(t, s)
    into residual drive gamma_res(t), Gauss-Newton brake gamma_GN(t), and Onsager screening
  - Trainable-a DMFT solver with self-averaging deterministic output weight a(t)
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.dmft import _update_coord_sector
from src.multihead_basis import build_wreath_basis, cyclic_antithetic_noise
from src.utils import psd_sqrt, save_experiment


def attention_forces_and_jacobian_mh(
    lam_hat: torch.Tensor,
    y_star: torch.Tensor,
    v: torch.Tensor,
    beta: float,
    U_H: torch.Tensor,
    m: int = 1,
    a_weight: float | None = None,
    eye_L: torch.Tensor | None = None,
    need_jac: bool = True,
    return_split_jac: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
    """Compute forces g_hat (B, H, L), train loss, and exact Jacobian J_hat (B, HL, HL).

    - If a_weight is None (fixed-a S_K wr S_m rescaled time t_tilde = t / m):
        g_tilde_head = Delta * phi,  J_head = (1/m) * phi phi^T + diag(Delta * dphi).
    - If a_weight is a float (trainable-a physical time t, all a_h = a_weight):
        g_head = a * Delta * phi,    J_head = a^2 * phi phi^T + diag(a * Delta * dphi).
    """
    B, H, L = lam_hat.shape
    lam = torch.einsum("hk,bkl->bhl", U_H, lam_hat)
    A = torch.softmax(beta * lam, dim=-1)
    z = (A * v.unsqueeze(1)).sum(dim=-1)  # (B, H)

    if a_weight is None:
        Delta = z.sum(dim=-1) / float(m) - y_star
        scale_g = 1.0
        scale_gn = 1.0 / float(m)
    else:
        Delta = a_weight * z.sum(dim=-1) - y_star
        scale_g = a_weight
        scale_gn = a_weight * a_weight

    dv = v.unsqueeze(1) - z.unsqueeze(-1)
    phi = beta * A * dv
    g_head = (scale_g * Delta).view(B, 1, 1) * phi
    g_hat = torch.einsum("ah,bhl->bal", U_H.T, g_head)
    train_loss = 0.5 * (Delta ** 2).mean()

    if not need_jac:
        return g_hat, train_loss, None, None

    if eye_L is None:
        eye_L = torch.eye(L, dtype=lam_hat.dtype, device=lam_hat.device).view(1, 1, L, L)
    beta_sq = beta * beta

    dphi = beta_sq * (
        eye_L * (A * dv).unsqueeze(-1)
        - (A.unsqueeze(-1) * A.unsqueeze(-2)) * (dv.unsqueeze(-1) + dv.unsqueeze(-2))
    )

    J_gn_head = scale_gn * torch.einsum("bhl,bkp->bhklp", phi, phi)
    J_res_head = torch.zeros_like(J_gn_head)
    idx_h = torch.arange(H, device=lam_hat.device)
    J_res_head[:, idx_h, idx_h, :, :] = (scale_g * Delta).view(B, 1, 1, 1) * dphi

    U_T = U_H.T
    if return_split_jac:
        J_gn_hat = torch.einsum("ah,bhklp,ck->balcp", U_T, J_gn_head, U_T).reshape(B, H * L, H * L)
        J_res_hat = torch.einsum("ah,bhklp,ck->balcp", U_T, J_res_head, U_T).reshape(B, H * L, H * L)
        return g_hat, train_loss, J_gn_hat + J_res_hat, (J_gn_hat, J_res_hat)

    J_head = J_gn_head + J_res_head
    J_hat = torch.einsum("ah,bhklp,ck->balcp", U_T, J_head, U_T).reshape(B, H * L, H * L)
    return g_hat, train_loss, J_hat, None


@torch.no_grad()
def solve_dmft_multihead(
    alpha: float,
    K: int,
    m: int = 1,
    rho0: float = 0.05,
    T: float = 0.0,
    beta: float = 2.5,
    L: int = 3,
    dt: float = 0.04,
    K_steps: int = 100,
    sigma0: float = 0.5,
    m_spec0: float = 0.10,
    m_p0: float = 0.0,
    M_mc: int = 3000,
    chunk_size: int | None = None,
    max_iter: int = 120,
    damping: float = 0.30,
    tol: float = 1e-4,
    seed: int = 42,
    device: str = "cuda",
    init_state: dict[str, np.ndarray] | None = None,
    data_override: dict[str, torch.Tensor] | None = None,
    compute_instability_kernel: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Solve exact discrete-time DMFT in rescaled time t_tilde = t / m for S_K wr S_m.

    If `compute_instability_kernel=True`, performs one extra pass at convergence to extract
    the exact linearized instability kernel K_spec(t, s), residual drive gamma_res(t),
    Gauss-Newton brake gamma_GN(t), and retarded Onsager integral K_ret_int(t) (Section 5).
    """
    t_start = time.perf_counter()
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    mc_dtype = torch.float32 if dev.type == "cuda" else torch.float64
    coord_dtype = torch.float64

    H = K * m
    HL = H * L
    sqrt_m = math.sqrt(m)
    d_spec = float(K - 1)
    d_intra = float(K * (m - 1))
    T_eff = float(m) * T

    U_H, U_K = build_wreath_basis(K, m, dtype=mc_dtype, device=dev)
    eye_L = torch.eye(L, dtype=mc_dtype, device=dev).view(1, 1, L, L)

    if data_override is not None:
        lam_star_hat = data_override["lam_star_hat"].to(device=dev, dtype=mc_dtype)
        Z_hat = data_override["Z_hat"].to(device=dev, dtype=mc_dtype)
        v = data_override["v"].to(device=dev, dtype=mc_dtype)
        A_star_sum = data_override["A_star_sum"].to(device=dev, dtype=mc_dtype)
        y_star = data_override["y_star"].to(device=dev, dtype=mc_dtype)
        M_mc = lam_star_hat.shape[0]
    else:
        gen = torch.Generator(device=dev).manual_seed(seed)
        M_base = max(1, M_mc // K)
        M_mc = K * M_base
        lam_star_b = torch.randn((M_base, K, L), generator=gen, device=dev, dtype=mc_dtype)
        v_b = torch.randn((M_base, L), generator=gen, device=dev, dtype=mc_dtype)
        lam_star = lam_star_b.repeat(K, 1, 1)
        v = v_b.repeat(K, 1)
        Z_head = cyclic_antithetic_noise((M_base, K_steps, L), K, m, gen, dtype=mc_dtype, device=dev)
        lam_star_hat = torch.einsum("ak,bkl->bal", U_K.T, lam_star)
        Z_hat = torch.einsum("ah,bhnl->banl", U_H.T, Z_head)
        A_star_sum = torch.softmax(beta * lam_star, dim=-1).sum(dim=1)
        y_star = (A_star_sum * v).sum(dim=-1)

    if chunk_size is None:
        if dev.type == "cuda":
            bytes_per_sample = K_steps * K_steps * HL * HL * 4
            chunk_size = max(40, min(4000, int(4_000_000_000 // max(bytes_per_sample, 1))))
        else:
            chunk_size = 200

    mh_p0 = sqrt_m * m_p0
    mh_spec0 = sqrt_m * m_spec0
    C_p0 = sigma0 ** 2 + mh_p0 ** 2
    C_spec0 = sigma0 ** 2 + mh_spec0 ** 2
    C_intra0 = sigma0 ** 2

    decay_init = max(0.0, 1.0 - (rho0 + 0.5 * alpha) * dt)
    idx = torch.arange(K_steps, device=dev)
    diff_idx = idx.unsqueeze(1) - idx.unsqueeze(0) - 1
    mask_lt = diff_idx >= 0
    R_init = torch.zeros((K_steps, K_steps), device=dev, dtype=coord_dtype)
    R_init[mask_lt] = decay_init ** diff_idx[mask_lt].to(coord_dtype)

    if init_state is not None and init_state["R_p"].shape == (K_steps, K_steps):
        R_p = torch.as_tensor(init_state["R_p"], device=dev, dtype=coord_dtype).clone()
        R_spec = torch.as_tensor(init_state["R_spec"], device=dev, dtype=coord_dtype).clone()
        R_intra = torch.as_tensor(init_state["R_intra"], device=dev, dtype=coord_dtype).clone()
        mh_p = torch.as_tensor(sqrt_m * init_state["m_p"], device=dev, dtype=coord_dtype).clone()
        mh_spec = torch.as_tensor(sqrt_m * init_state["m_spec"], device=dev, dtype=coord_dtype).clone()
        C_p = torch.as_tensor(init_state["C_p"], device=dev, dtype=coord_dtype).clone()
        C_spec = torch.as_tensor(init_state["C_spec"], device=dev, dtype=coord_dtype).clone()
        C_intra = torch.as_tensor(init_state["C_intra"], device=dev, dtype=coord_dtype).clone()
    else:
        R_p, R_spec, R_intra = R_init.clone(), R_init.clone(), R_init.clone()
        mh_p = torch.full((K_steps,), mh_p0, device=dev, dtype=coord_dtype)
        mh_spec = torch.full((K_steps,), mh_spec0, device=dev, dtype=coord_dtype)
        C_p = torch.full((K_steps, K_steps), C_p0, device=dev, dtype=coord_dtype)
        C_spec = torch.full((K_steps, K_steps), C_spec0, device=dev, dtype=coord_dtype)
        C_intra = torch.full((K_steps, K_steps), C_intra0, device=dev, dtype=coord_dtype)

    n_chunks = (M_mc + chunk_size - 1) // chunk_size
    max_B = min(chunk_size, M_mc)
    g_buf = torch.empty((max_B, K_steps, H, L), device=dev, dtype=mc_dtype)
    G_buf = torch.zeros((K_steps, H, K_steps, max_B, L, HL), device=dev, dtype=mc_dtype)

    M_p = torch.zeros((K_steps, K_steps), device=dev, dtype=coord_dtype)
    M_spec = torch.zeros((K_steps, K_steps), device=dev, dtype=coord_dtype)
    M_intra = torch.zeros((K_steps, K_steps), device=dev, dtype=coord_dtype)
    B_p = torch.zeros((K_steps, K_steps), device=dev, dtype=coord_dtype)
    B_spec = torch.zeros((K_steps, K_steps), device=dev, dtype=coord_dtype)
    B_intra = torch.zeros((K_steps, K_steps), device=dev, dtype=coord_dtype)
    E_train = torch.zeros((K_steps,), device=dev, dtype=coord_dtype)
    history_err: list[float] = []

    for it in range(1, max_iter + 1):
        L_Sp = psd_sqrt(C_p - torch.outer(mh_p, mh_p)).to(mc_dtype)
        L_Sspec = psd_sqrt(C_spec - torch.outer(mh_spec, mh_spec)).to(mc_dtype)
        L_Sintra = psd_sqrt(C_intra).to(mc_dtype) if m > 1 else None

        R_head = torch.empty((K_steps, K_steps, H), device=dev, dtype=mc_dtype)
        R_head[:, :, 0] = R_p.to(mc_dtype)
        R_head[:, :, 1:K] = R_spec.to(mc_dtype).unsqueeze(-1)
        if m > 1:
            R_head[:, :, K:] = R_intra.to(mc_dtype).unsqueeze(-1)

        mh_p_mc, mh_spec_mc = mh_p.to(mc_dtype), mh_spec.to(mc_dtype)
        M_p.zero_(); M_spec.zero_(); M_intra.zero_()
        B_p.zero_(); B_spec.zero_(); B_intra.zero_()
        d_p = torch.zeros((K_steps,), device=dev, dtype=coord_dtype)
        d_spec_v = torch.zeros((K_steps,), device=dev, dtype=coord_dtype)
        E_train.zero_()

        for c_idx in range(n_chunks):
            i0 = c_idx * chunk_size
            i1 = min(M_mc, i0 + chunk_size)
            B = i1 - i0
            weight = B / float(M_mc)

            ls_c = lam_star_hat[i0:i1]
            Z_c = Z_hat[i0:i1]
            ys_c, v_c = y_star[i0:i1], v[i0:i1]

            om_hat = torch.empty((B, K_steps, H, L), device=dev, dtype=mc_dtype)
            om_hat[:, :, 0, :] = (
                mh_p_mc.view(1, K_steps, 1) * ls_c[:, 0:1, :]
                + torch.einsum("nk,bkl->bnl", L_Sp, Z_c[:, 0, :, :])
            )
            om_hat[:, :, 1:K, :] = (
                mh_spec_mc.view(1, K_steps, 1, 1) * ls_c[:, 1:K, :].unsqueeze(1)
                + torch.einsum("nk,bhkl->bnhl", L_Sspec, Z_c[:, 1:K, :, :])
            )
            if m > 1 and L_Sintra is not None:
                om_hat[:, :, K:, :] = torch.einsum("nk,bhkl->bnhl", L_Sintra, Z_c[:, K:, :, :])

            g_all = g_buf[:B]
            M_c_head = torch.zeros((K_steps, K_steps, H), device=dev, dtype=mc_dtype)
            E_tr_c = torch.empty((K_steps,), device=dev, dtype=mc_dtype)

            for n in range(K_steps):
                if n == 0:
                    lam_n = om_hat[:, 0, :, :]
                else:
                    mem = torch.einsum("kh,bkhl->bhl", R_head[n, :n, :], g_all[:, :n, :, :])
                    lam_n = om_hat[:, n, :, :] - dt * mem

                g_n, loss_n, J_n, _ = attention_forces_and_jacobian_mh(
                    lam_n, ys_c, v_c, beta, U_H, m=m, eye_L=eye_L, need_jac=True
                )
                assert J_n is not None
                g_all[:, n, :, :] = g_n
                E_tr_c[n] = loss_n

                G_buf[n, :, n, :B] = J_n.view(B, H, L, HL).permute(1, 0, 2, 3)
                if n > 0:
                    R_b = R_head[n, :n, :].T.contiguous().unsqueeze(0).repeat(n, 1, 1).view(n * H, 1, n)
                    G_mat = G_buf[:n, :, :n].view(n * H, n, max_B * L * HL)
                    S_full = torch.bmm(R_b, G_mat).view(n, H, max_B, L, HL)[:, :, :B]
                    S_b = S_full.permute(2, 1, 3, 0, 4).reshape(B, HL, n * HL)
                    G_new = (-dt) * torch.bmm(J_n, S_b)
                    G_buf[:n, :, n, :B] = G_new.view(B, H, L, n, HL).permute(3, 1, 0, 2, 4)

                G_row = G_buf[:n + 1, :, n, :B].view(n + 1, H, B, L, H, L)
                diag_hl = torch.diagonal(torch.diagonal(G_row, dim1=1, dim2=4), dim1=2, dim2=3)
                M_c_head[n, :n + 1, :] = diag_hl.sum(dim=-1).mean(dim=1)

            M_p += (-alpha * weight) * M_c_head[:, :, 0].to(coord_dtype)
            M_spec += (-alpha * weight) * M_c_head[:, :, 1:K].mean(dim=-1).to(coord_dtype)
            if m > 1:
                M_intra += (-alpha * weight) * M_c_head[:, :, K:].mean(dim=-1).to(coord_dtype)

            E_train += weight * E_tr_c.to(coord_dtype)
            B_p += (alpha * weight / float(B)) * torch.einsum("bnl,bml->nm", g_all[:, :, 0, :], g_all[:, :, 0, :]).to(coord_dtype)
            B_spec += (alpha * weight / (float(B) * d_spec)) * torch.einsum("bnhl,bmhl->nm", g_all[:, :, 1:K, :], g_all[:, :, 1:K, :]).to(coord_dtype)
            if m > 1:
                B_intra += (alpha * weight / (float(B) * d_intra)) * torch.einsum("bnhl,bmhl->nm", g_all[:, :, K:, :], g_all[:, :, K:, :]).to(coord_dtype)

            d_p += (-alpha * weight / float(B)) * torch.einsum("bnl,bl->n", g_all[:, :, 0, :], ls_c[:, 0, :]).to(coord_dtype)
            d_spec_v += (-alpha * weight / (float(B) * d_spec)) * torch.einsum("bnhl,bhl->n", g_all[:, :, 1:K, :], ls_c[:, 1:K, :]).to(coord_dtype)

        R_p_new, mh_p_new, C_p_new = _update_coord_sector(M_p, B_p, d_p, mh_p0, C_p0, rho0, dt, T=T_eff)
        R_spec_new, mh_spec_new, C_spec_new = _update_coord_sector(M_spec, B_spec, d_spec_v, mh_spec0, C_spec0, rho0, dt, T=T_eff)
        if m > 1:
            d_zero = torch.zeros((K_steps,), device=dev, dtype=coord_dtype)
            R_intra_new, _, C_intra_new = _update_coord_sector(M_intra, B_intra, d_zero, 0.0, C_intra0, rho0, dt, T=T_eff)
        else:
            R_intra_new, C_intra_new = R_intra, C_intra

        err = max(
            (C_p_new - C_p).abs().max().item(), (C_spec_new - C_spec).abs().max().item(),
            (C_intra_new - C_intra).abs().max().item(),
            (R_p_new - R_p).abs().max().item(), (R_spec_new - R_spec).abs().max().item(),
            (R_intra_new - R_intra).abs().max().item(),
            (mh_p_new - mh_p).abs().max().item(), (mh_spec_new - mh_spec).abs().max().item(),
        )
        history_err.append(err)

        R_p = (1.0 - damping) * R_p + damping * R_p_new
        R_spec = (1.0 - damping) * R_spec + damping * R_spec_new
        R_intra = (1.0 - damping) * R_intra + damping * R_intra_new
        mh_p = (1.0 - damping) * mh_p + damping * mh_p_new
        mh_spec = (1.0 - damping) * mh_spec + damping * mh_spec_new
        C_p = (1.0 - damping) * C_p + damping * C_p_new
        C_spec = (1.0 - damping) * C_spec + damping * C_spec_new
        C_intra = (1.0 - damping) * C_intra + damping * C_intra_new

        if verbose and (it == 1 or it % 15 == 0 or err < tol):
            print(
                f"[DMFT K={K}, m={m}, alpha={alpha:.2f}] iter {it:03d} | err={err:.2e} | "
                f"m_spec(T)={mh_spec[-1].item() / sqrt_m:+.4f} | {time.perf_counter() - t_start:.1f}s"
            )
        if err < tol:
            break

    # Final pass: generalization error (+ optional linearized instability kernel dissection)
    L_Sp = psd_sqrt(C_p - torch.outer(mh_p, mh_p)).to(mc_dtype)
    L_Sspec = psd_sqrt(C_spec - torch.outer(mh_spec, mh_spec)).to(mc_dtype)
    L_Sintra = psd_sqrt(C_intra).to(mc_dtype) if m > 1 else None
    mh_p_mc, mh_spec_mc = mh_p.to(mc_dtype), mh_spec.to(mc_dtype)
    E_gen = torch.zeros((K_steps,), device=dev, dtype=coord_dtype)

    K_spec_mat = torch.zeros((K_steps, K_steps), device=dev, dtype=coord_dtype) if compute_instability_kernel else None
    gamma_res = torch.zeros((K_steps,), device=dev, dtype=coord_dtype) if compute_instability_kernel else None
    gamma_gn = torch.zeros((K_steps,), device=dev, dtype=coord_dtype) if compute_instability_kernel else None

    R_head = torch.empty((K_steps, K_steps, H), device=dev, dtype=mc_dtype)
    R_head[:, :, 0] = R_p.to(mc_dtype)
    R_head[:, :, 1:K] = R_spec.to(mc_dtype).unsqueeze(-1)
    if m > 1:
        R_head[:, :, K:] = R_intra.to(mc_dtype).unsqueeze(-1)

    for c_idx in range(n_chunks):
        i0, i1 = c_idx * chunk_size, min(M_mc, (c_idx + 1) * chunk_size)
        B = i1 - i0
        weight = B / float(M_mc)
        ls_c, Z_c = lam_star_hat[i0:i1], Z_hat[i0:i1]
        om_hat = torch.empty((B, K_steps, H, L), device=dev, dtype=mc_dtype)
        om_hat[:, :, 0, :] = mh_p_mc.view(1, K_steps, 1) * ls_c[:, 0:1, :] + torch.einsum("nk,bkl->bnl", L_Sp, Z_c[:, 0, :, :])
        om_hat[:, :, 1:K, :] = mh_spec_mc.view(1, K_steps, 1, 1) * ls_c[:, 1:K, :].unsqueeze(1) + torch.einsum("nk,bhkl->bnhl", L_Sspec, Z_c[:, 1:K, :, :])
        if m > 1 and L_Sintra is not None:
            om_hat[:, :, K:, :] = torch.einsum("nk,bhkl->bnhl", L_Sintra, Z_c[:, K:, :, :])

        lam_te = torch.einsum("hk,bnkl->bnhl", U_H, om_hat)
        A_sum_te = torch.softmax(beta * lam_te, dim=-1).sum(dim=2) / float(m)
        dA = A_sum_te - A_star_sum[i0:i1].unsqueeze(1)
        E_gen += weight * (0.5 * (dA ** 2).sum(dim=-1).mean(dim=0)).to(coord_dtype)

        if compute_instability_kernel:
            assert K_spec_mat is not None and gamma_res is not None and gamma_gn is not None
            ys_c, v_c = y_star[i0:i1], v[i0:i1]
            ls_spec = ls_c[:, 1:K, :]  # (B, K-1, L)
            g_all = g_buf[:B]

            for n in range(K_steps):
                if n == 0:
                    lam_n = om_hat[:, 0, :, :]
                else:
                    mem = torch.einsum("kh,bkhl->bhl", R_head[n, :n, :], g_all[:, :n, :, :])
                    lam_n = om_hat[:, n, :, :] - dt * mem

                g_n, _, J_n, split_jac = attention_forces_and_jacobian_mh(
                    lam_n, ys_c, v_c, beta, U_H, m=m, eye_L=eye_L, need_jac=True, return_split_jac=True
                )
                assert J_n is not None and split_jac is not None
                J_gn_n, J_res_n = split_jac
                g_all[:, n, :, :] = g_n

                # Exact instantaneous decomposition: gamma_res(t_n) and gamma_GN(t_n)
                J_gn_spec = torch.diagonal(J_gn_n.view(B, H, L, H, L)[:, 1:K, :, 1:K, :], dim1=1, dim2=3)  # (B, L, L, K-1)
                J_res_spec = torch.diagonal(J_res_n.view(B, H, L, H, L)[:, 1:K, :, 1:K, :], dim1=1, dim2=3)
                gamma_gn[n] += (weight / (float(B) * d_spec)) * torch.einsum("bal,blpa,bap->", ls_spec, J_gn_spec, ls_spec).to(coord_dtype)
                gamma_res[n] += (-weight / (float(B) * d_spec)) * torch.einsum("bal,blpa,bap->", ls_spec, J_res_spec, ls_spec).to(coord_dtype)

                G_buf[n, :, n, :B] = J_n.view(B, H, L, HL).permute(1, 0, 2, 3)
                if n > 0:
                    R_b = R_head[n, :n, :].T.contiguous().unsqueeze(0).repeat(n, 1, 1).view(n * H, 1, n)
                    G_mat = G_buf[:n, :, :n].view(n * H, n, max_B * L * HL)
                    S_full = torch.bmm(R_b, G_mat).view(n, H, max_B, L, HL)[:, :, :B]
                    S_b = S_full.permute(2, 1, 3, 0, 4).reshape(B, HL, n * HL)
                    G_new = (-dt) * torch.bmm(J_n, S_b)
                    G_buf[:n, :, n, :B] = G_new.view(B, H, L, n, HL).permute(3, 1, 0, 2, 4)

                # Extract full K_spec[n, :n+1] = -(alpha / d_spec) E[sum_{a,l,p} ls_{a,l} G_{(a,l),(a,p)} ls_{a,p}]
                G_row = G_buf[:n + 1, 1:K, n, :B].view(n + 1, K - 1, B, L, H, L)[:, :, :, :, 1:K, :]
                G_spec_aa = torch.diagonal(G_row, dim1=1, dim2=4)  # (n+1, B, L, L, K-1)
                K_row = torch.einsum("bal,mblpa,bap->m", ls_spec, G_spec_aa, ls_spec)
                K_spec_mat[n, :n + 1] += (-alpha * weight / (float(B) * d_spec)) * K_row.to(coord_dtype)

    del G_buf, g_buf
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    out: dict[str, Any] = {
        "params": dict(alpha=alpha, K=K, m=m, rho0=rho0, T=T, beta=beta, L=L, dt=dt, K_steps=K_steps, M_mc=M_mc),
        "t_tilde": np.arange(K_steps, dtype=np.float64) * dt,
        "m_p": (mh_p / sqrt_m).cpu().numpy(),
        "m_spec": (mh_spec / sqrt_m).cpu().numpy(),
        "m_s": (mh_p / (sqrt_m * K)).cpu().numpy(),
        "eps": (mh_spec / (sqrt_m * K)).cpu().numpy(),
        "C_p": C_p.cpu().numpy(), "C_spec": C_spec.cpu().numpy(), "C_intra": C_intra.cpu().numpy(),
        "R_p": R_p.cpu().numpy(), "R_spec": R_spec.cpu().numpy(), "R_intra": R_intra.cpu().numpy(),
        "M_p": M_p.cpu().numpy(), "M_spec": M_spec.cpu().numpy(), "M_intra": M_intra.cpu().numpy(),
        "B_p": B_p.cpu().numpy(), "B_spec": B_spec.cpu().numpy(), "B_intra": B_intra.cpu().numpy(),
        "E_train": E_train.cpu().numpy(), "E_gen": E_gen.cpu().numpy(),
        "history_err": np.asarray(history_err, dtype=np.float64),
        "runtime_sec": round(time.perf_counter() - t_start, 2),
    }

    if compute_instability_kernel:
        assert K_spec_mat is not None and gamma_res is not None and gamma_gn is not None
        K_np = K_spec_mat.cpu().numpy()
        # Strictly retarded Onsager integral: sum_{m < n} K_spec[n, m] (note: sub-diagonal already carries dt from G)
        K_ret_int = np.tril(K_np, k=-1).sum(axis=1)
        out["K_spec"] = K_np
        out["gamma_res"] = gamma_res.cpu().numpy()
        out["gamma_gn"] = gamma_gn.cpu().numpy()
        out["K_ret_int"] = K_ret_int

    return out


# ---------------------------------------------------------------------------
# Trainable-a DMFT solver (self-averaging deterministic a(t), Section 7.3)
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_dmft_trainable_a(
    alpha: float,
    K: int,
    m: int = 1,
    rho0: float = 0.05,
    rho_a: float = 0.05,
    kappa_a: float = 1.0,
    a0: float | None = None,
    beta: float = 2.5,
    L: int = 3,
    dt: float = 0.03,
    K_steps: int = 100,
    sigma0: float = 0.5,
    m_spec0: float = 0.10,
    m_p0: float = 0.0,
    M_mc: int = 3000,
    chunk_size: int | None = None,
    max_iter: int = 120,
    damping: float = 0.30,
    tol: float = 1e-4,
    seed: int = 42,
    init_state: dict[str, np.ndarray] | None = None,
    device: str = "cuda",
    verbose: bool = True,
) -> dict[str, Any]:
    """Solve exact discrete-time DMFT in physical time t with deterministic trainable a_h(t) = a(t)
    in the S_K wr S_m symmetric sector (Section 7.3).
    """
    t_start = time.perf_counter()
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    mc_dtype = torch.float32 if dev.type == "cuda" else torch.float64
    coord_dtype = torch.float64

    H = K * m
    HL = H * L
    sqrt_m = math.sqrt(m)
    d_spec = float(K - 1)
    d_intra = float(K * (m - 1))
    a_init_val = (1.0 / float(m)) if a0 is None else float(a0)

    U_H, U_K = build_wreath_basis(K, m, dtype=mc_dtype, device=dev)
    eye_L = torch.eye(L, dtype=mc_dtype, device=dev).view(1, 1, L, L)

    gen = torch.Generator(device=dev).manual_seed(seed)
    M_base = max(1, M_mc // K)
    M_mc = K * M_base
    lam_star_b = torch.randn((M_base, K, L), generator=gen, device=dev, dtype=mc_dtype)
    v_b = torch.randn((M_base, L), generator=gen, device=dev, dtype=mc_dtype)
    lam_star = lam_star_b.repeat(K, 1, 1)
    v = v_b.repeat(K, 1)
    Z_head = cyclic_antithetic_noise((M_base, K_steps, L), K, m, gen, dtype=mc_dtype, device=dev)
    lam_star_hat = torch.einsum("ak,bkl->bal", U_K.T, lam_star)
    Z_hat = torch.einsum("ah,bhnl->banl", U_H.T, Z_head)
    A_star_sum = torch.softmax(beta * lam_star, dim=-1).sum(dim=1)
    y_star = (A_star_sum * v).sum(dim=-1)

    if chunk_size is None:
        if dev.type == "cuda":
            bytes_per_sample = K_steps * K_steps * HL * HL * 4
            chunk_size = max(40, min(4000, int(4_000_000_000 // max(bytes_per_sample, 1))))
        else:
            chunk_size = 200

    mh_p0, mh_spec0 = sqrt_m * m_p0, sqrt_m * m_spec0
    C_p0, C_spec0, C_intra0 = sigma0 ** 2 + mh_p0 ** 2, sigma0 ** 2 + mh_spec0 ** 2, sigma0 ** 2

    decay_init = max(0.0, 1.0 - (rho0 + 0.5 * alpha * a_init_val ** 2) * dt)
    idx = torch.arange(K_steps, device=dev)
    diff_idx = idx.unsqueeze(1) - idx.unsqueeze(0) - 1
    mask_lt = diff_idx >= 0
    R_init = torch.zeros((K_steps, K_steps), device=dev, dtype=coord_dtype)
    R_init[mask_lt] = decay_init ** diff_idx[mask_lt].to(coord_dtype)

    if init_state is not None and init_state["R_p"].shape == (K_steps, K_steps):
        R_p = torch.as_tensor(init_state["R_p"], device=dev, dtype=coord_dtype).clone()
        R_spec = torch.as_tensor(init_state["R_spec"], device=dev, dtype=coord_dtype).clone()
        R_intra = torch.as_tensor(init_state["R_intra"], device=dev, dtype=coord_dtype).clone()
        mh_p = torch.as_tensor(sqrt_m * init_state["m_p"], device=dev, dtype=coord_dtype).clone()
        mh_spec = torch.as_tensor(sqrt_m * init_state["m_spec"], device=dev, dtype=coord_dtype).clone()
        C_p = torch.as_tensor(init_state["C_p"], device=dev, dtype=coord_dtype).clone()
        C_spec = torch.as_tensor(init_state["C_spec"], device=dev, dtype=coord_dtype).clone()
        C_intra = torch.as_tensor(init_state["C_intra"], device=dev, dtype=coord_dtype).clone()
        a_t = torch.as_tensor(init_state["a_t"], device=dev, dtype=coord_dtype).clone()
    else:
        R_p, R_spec, R_intra = R_init.clone(), R_init.clone(), R_init.clone()
        mh_p = torch.full((K_steps,), mh_p0, device=dev, dtype=coord_dtype)
        mh_spec = torch.full((K_steps,), mh_spec0, device=dev, dtype=coord_dtype)
        C_p = torch.full((K_steps, K_steps), C_p0, device=dev, dtype=coord_dtype)
        C_spec = torch.full((K_steps, K_steps), C_spec0, device=dev, dtype=coord_dtype)
        C_intra = torch.full((K_steps, K_steps), C_intra0, device=dev, dtype=coord_dtype)
        a_t = torch.full((K_steps,), a_init_val, device=dev, dtype=coord_dtype)

    n_chunks = (M_mc + chunk_size - 1) // chunk_size
    max_B = min(chunk_size, M_mc)
    g_buf = torch.empty((max_B, K_steps, H, L), device=dev, dtype=mc_dtype)
    G_buf = torch.zeros((K_steps, H, K_steps, max_B, L, HL), device=dev, dtype=mc_dtype)

    M_p = torch.zeros((K_steps, K_steps), device=dev, dtype=coord_dtype)
    M_spec = torch.zeros((K_steps, K_steps), device=dev, dtype=coord_dtype)
    M_intra = torch.zeros((K_steps, K_steps), device=dev, dtype=coord_dtype)
    B_p = torch.zeros((K_steps, K_steps), device=dev, dtype=coord_dtype)
    B_spec = torch.zeros((K_steps, K_steps), device=dev, dtype=coord_dtype)
    B_intra = torch.zeros((K_steps, K_steps), device=dev, dtype=coord_dtype)
    E_train = torch.zeros((K_steps,), device=dev, dtype=coord_dtype)
    history_err: list[float] = []

    for it in range(1, max_iter + 1):
        L_Sp = psd_sqrt(C_p - torch.outer(mh_p, mh_p)).to(mc_dtype)
        L_Sspec = psd_sqrt(C_spec - torch.outer(mh_spec, mh_spec)).to(mc_dtype)
        L_Sintra = psd_sqrt(C_intra).to(mc_dtype) if m > 1 else None

        R_head = torch.empty((K_steps, K_steps, H), device=dev, dtype=mc_dtype)
        R_head[:, :, 0] = R_p.to(mc_dtype)
        R_head[:, :, 1:K] = R_spec.to(mc_dtype).unsqueeze(-1)
        if m > 1:
            R_head[:, :, K:] = R_intra.to(mc_dtype).unsqueeze(-1)

        mh_p_mc, mh_spec_mc = mh_p.to(mc_dtype), mh_spec.to(mc_dtype)
        M_p.zero_(); M_spec.zero_(); M_intra.zero_()
        B_p.zero_(); B_spec.zero_(); B_intra.zero_()
        d_p = torch.zeros((K_steps,), device=dev, dtype=coord_dtype)
        d_spec_v = torch.zeros((K_steps,), device=dev, dtype=coord_dtype)
        da_data = torch.zeros((K_steps,), device=dev, dtype=coord_dtype)
        E_train.zero_()

        for c_idx in range(n_chunks):
            i0, i1 = c_idx * chunk_size, min(M_mc, (c_idx + 1) * chunk_size)
            B = i1 - i0
            weight = B / float(M_mc)
            ls_c, Z_c = lam_star_hat[i0:i1], Z_hat[i0:i1]
            ys_c, v_c = y_star[i0:i1], v[i0:i1]

            om_hat = torch.empty((B, K_steps, H, L), device=dev, dtype=mc_dtype)
            om_hat[:, :, 0, :] = mh_p_mc.view(1, K_steps, 1) * ls_c[:, 0:1, :] + torch.einsum("nk,bkl->bnl", L_Sp, Z_c[:, 0, :, :])
            om_hat[:, :, 1:K, :] = mh_spec_mc.view(1, K_steps, 1, 1) * ls_c[:, 1:K, :].unsqueeze(1) + torch.einsum("nk,bhkl->bnhl", L_Sspec, Z_c[:, 1:K, :, :])
            if m > 1 and L_Sintra is not None:
                om_hat[:, :, K:, :] = torch.einsum("nk,bhkl->bnhl", L_Sintra, Z_c[:, K:, :, :])

            g_all = g_buf[:B]
            M_c_head = torch.zeros((K_steps, K_steps, H), device=dev, dtype=mc_dtype)
            E_tr_c = torch.empty((K_steps,), device=dev, dtype=mc_dtype)
            da_c = torch.empty((K_steps,), device=dev, dtype=mc_dtype)

            for n in range(K_steps):
                a_n = float(a_t[n].item())
                if n == 0:
                    lam_n = om_hat[:, 0, :, :]
                else:
                    mem = torch.einsum("kh,bkhl->bhl", R_head[n, :n, :], g_all[:, :n, :, :])
                    lam_n = om_hat[:, n, :, :] - dt * mem

                g_n, loss_n, J_n, _ = attention_forces_and_jacobian_mh(
                    lam_n, ys_c, v_c, beta, U_H, m=m, a_weight=a_n, eye_L=eye_L, need_jac=True
                )
                assert J_n is not None
                g_all[:, n, :, :] = g_n
                E_tr_c[n] = loss_n

                # Compute E[Delta * z_bar] for deterministic a(t) update
                lam_h = torch.einsum("hk,bkl->bhl", U_H, lam_n)
                z_h = (torch.softmax(beta * lam_h, dim=-1) * v_c.unsqueeze(1)).sum(dim=-1)  # (B, H)
                z_sum = z_h.sum(dim=-1)
                Delta_n = a_n * z_sum - ys_c
                da_c[n] = (Delta_n * (z_sum / float(H))).mean()

                G_buf[n, :, n, :B] = J_n.view(B, H, L, HL).permute(1, 0, 2, 3)
                if n > 0:
                    R_b = R_head[n, :n, :].T.contiguous().unsqueeze(0).repeat(n, 1, 1).view(n * H, 1, n)
                    G_mat = G_buf[:n, :, :n].view(n * H, n, max_B * L * HL)
                    S_full = torch.bmm(R_b, G_mat).view(n, H, max_B, L, HL)[:, :, :B]
                    S_b = S_full.permute(2, 1, 3, 0, 4).reshape(B, HL, n * HL)
                    G_new = (-dt) * torch.bmm(J_n, S_b)
                    G_buf[:n, :, n, :B] = G_new.view(B, H, L, n, HL).permute(3, 1, 0, 2, 4)

                G_row = G_buf[:n + 1, :, n, :B].view(n + 1, H, B, L, H, L)
                diag_hl = torch.diagonal(torch.diagonal(G_row, dim1=1, dim2=4), dim1=2, dim2=3)
                M_c_head[n, :n + 1, :] = diag_hl.sum(dim=-1).mean(dim=1)

            M_p += (-alpha * weight) * M_c_head[:, :, 0].to(coord_dtype)
            M_spec += (-alpha * weight) * M_c_head[:, :, 1:K].mean(dim=-1).to(coord_dtype)
            if m > 1:
                M_intra += (-alpha * weight) * M_c_head[:, :, K:].mean(dim=-1).to(coord_dtype)

            E_train += weight * E_tr_c.to(coord_dtype)
            da_data += (alpha * weight) * da_c.to(coord_dtype)
            B_p += (alpha * weight / float(B)) * torch.einsum("bnl,bml->nm", g_all[:, :, 0, :], g_all[:, :, 0, :]).to(coord_dtype)
            B_spec += (alpha * weight / (float(B) * d_spec)) * torch.einsum("bnhl,bmhl->nm", g_all[:, :, 1:K, :], g_all[:, :, 1:K, :]).to(coord_dtype)
            if m > 1:
                B_intra += (alpha * weight / (float(B) * d_intra)) * torch.einsum("bnhl,bmhl->nm", g_all[:, :, K:, :], g_all[:, :, K:, :]).to(coord_dtype)

            d_p += (-alpha * weight / float(B)) * torch.einsum("bnl,bl->n", g_all[:, :, 0, :], ls_c[:, 0, :]).to(coord_dtype)
            d_spec_v += (-alpha * weight / (float(B) * d_spec)) * torch.einsum("bnhl,bhl->n", g_all[:, :, 1:K, :], ls_c[:, 1:K, :]).to(coord_dtype)

        # Deterministic Euler update for a(t)
        a_new = torch.empty_like(a_t)
        a_new[0] = a_init_val
        for n in range(K_steps - 1):
            a_new[n + 1] = (1.0 - kappa_a * rho_a * dt) * a_new[n] - kappa_a * dt * da_data[n]

        R_p_new, mh_p_new, C_p_new = _update_coord_sector(M_p, B_p, d_p, mh_p0, C_p0, rho0, dt, T=0.0)
        R_spec_new, mh_spec_new, C_spec_new = _update_coord_sector(M_spec, B_spec, d_spec_v, mh_spec0, C_spec0, rho0, dt, T=0.0)
        if m > 1:
            d_zero = torch.zeros((K_steps,), device=dev, dtype=coord_dtype)
            R_intra_new, _, C_intra_new = _update_coord_sector(M_intra, B_intra, d_zero, 0.0, C_intra0, rho0, dt, T=0.0)
        else:
            R_intra_new, C_intra_new = R_intra, C_intra

        err = max(
            (a_new - a_t).abs().max().item(),
            (C_p_new - C_p).abs().max().item(), (C_spec_new - C_spec).abs().max().item(),
            (C_intra_new - C_intra).abs().max().item(),
            (R_p_new - R_p).abs().max().item(), (R_spec_new - R_spec).abs().max().item(),
            (mh_p_new - mh_p).abs().max().item(), (mh_spec_new - mh_spec).abs().max().item(),
        )
        history_err.append(err)

        a_t = (1.0 - damping) * a_t + damping * a_new
        R_p = (1.0 - damping) * R_p + damping * R_p_new
        R_spec = (1.0 - damping) * R_spec + damping * R_spec_new
        R_intra = (1.0 - damping) * R_intra + damping * R_intra_new
        mh_p = (1.0 - damping) * mh_p + damping * mh_p_new
        mh_spec = (1.0 - damping) * mh_spec + damping * mh_spec_new
        C_p = (1.0 - damping) * C_p + damping * C_p_new
        C_spec = (1.0 - damping) * C_spec + damping * C_spec_new
        C_intra = (1.0 - damping) * C_intra + damping * C_intra_new

        if verbose and (it == 1 or it % 15 == 0 or err < tol):
            print(f"[DMFT train-a K={K}, m={m}, alpha={alpha:.1f}] iter {it:03d} | err={err:.2e} | a(T)={a_t[-1].item():.4f} | m_spec(T)={mh_spec[-1].item()/sqrt_m:+.4f}")
        if err < tol:
            break

    del G_buf, g_buf

    # Generalization error at convergence
    L_Sp = psd_sqrt(C_p - torch.outer(mh_p, mh_p)).to(mc_dtype)
    L_Sspec = psd_sqrt(C_spec - torch.outer(mh_spec, mh_spec)).to(mc_dtype)
    L_Sintra = psd_sqrt(C_intra).to(mc_dtype) if m > 1 else None
    mh_p_mc, mh_spec_mc, a_mc = mh_p.to(mc_dtype), mh_spec.to(mc_dtype), a_t.to(mc_dtype)
    E_gen = torch.zeros((K_steps,), device=dev, dtype=coord_dtype)

    for c_idx in range(n_chunks):
        i0, i1 = c_idx * chunk_size, min(M_mc, (c_idx + 1) * chunk_size)
        B = i1 - i0
        weight = B / float(M_mc)
        ls_c, Z_c = lam_star_hat[i0:i1], Z_hat[i0:i1]
        om_hat = torch.empty((B, K_steps, H, L), device=dev, dtype=mc_dtype)
        om_hat[:, :, 0, :] = mh_p_mc.view(1, K_steps, 1) * ls_c[:, 0:1, :] + torch.einsum("nk,bkl->bnl", L_Sp, Z_c[:, 0, :, :])
        om_hat[:, :, 1:K, :] = mh_spec_mc.view(1, K_steps, 1, 1) * ls_c[:, 1:K, :].unsqueeze(1) + torch.einsum("nk,bhkl->bnhl", L_Sspec, Z_c[:, 1:K, :, :])
        if m > 1 and L_Sintra is not None:
            om_hat[:, :, K:, :] = torch.einsum("nk,bhkl->bnhl", L_Sintra, Z_c[:, K:, :, :])
        lam_te = torch.einsum("hk,bnkl->bnhl", U_H, om_hat)
        A_sum_te = a_mc.view(1, K_steps, 1) * torch.softmax(beta * lam_te, dim=-1).sum(dim=2)
        dA = A_sum_te - A_star_sum[i0:i1].unsqueeze(1)
        E_gen += weight * (0.5 * (dA ** 2).sum(dim=-1).mean(dim=0)).to(coord_dtype)

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "params": dict(alpha=alpha, K=K, m=m, rho0=rho0, rho_a=rho_a, kappa_a=kappa_a, a0=a_init_val, beta=beta, L=L, dt=dt, K_steps=K_steps, M_mc=M_mc),
        "t": np.arange(K_steps, dtype=np.float64) * dt,
        "a_t": a_t.cpu().numpy(),
        "m_p": (mh_p / sqrt_m).cpu().numpy(),
        "m_spec": (mh_spec / sqrt_m).cpu().numpy(),
        "C_p": C_p.cpu().numpy(), "C_spec": C_spec.cpu().numpy(), "C_intra": C_intra.cpu().numpy(),
        "E_train": E_train.cpu().numpy(), "E_gen": E_gen.cpu().numpy(),
        "history_err": np.asarray(history_err, dtype=np.float64),
        "runtime_sec": round(time.perf_counter() - t_start, 2),
        "R_p": R_p.cpu().numpy(),
        "R_spec": R_spec.cpu().numpy(),
        "R_intra": R_intra.cpu().numpy()
    }


# ---------------------------------------------------------------------------
# Finite-d GD cross-validation (fixed-a and trainable-a)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_finite_d_gd_multihead(
    alpha: float,
    K: int,
    m: int = 1,
    d: int = 800,
    rho0: float = 0.05,
    beta: float = 2.5,
    L: int = 3,
    dt: float = 0.03,
    K_steps: int = 100,
    sigma0: float = 0.5,
    m_spec0: float = 0.10,
    m_p0: float = 0.0,
    n_seeds: int = 8,
    N_test: int = 3000,
    seed_offset: int = 100,
    trainable_a: bool = False,
    rho_a: float = 0.05,
    kappa_a: float = 1.0,
    a0: float | None = None,
    device: str = "cuda",
    verbose: bool = True,
) -> dict[str, Any]:
    """Run full-batch explicit-Euler GD (fixed-a in rescaled time t_tilde = t/m, or trainable-a in physical time t)."""
    t_start = time.perf_counter()
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    dtype = torch.float32 if dev.type == "cuda" else torch.float64
    H = K * m
    N = int(round(alpha * d))
    inv_sqrt_d = 1.0 / math.sqrt(d)
    U_H, U_K = build_wreath_basis(K, m, dtype=dtype, device=dev)

    m_diag0 = (m_p0 + (K - 1) * m_spec0) / float(K)
    m_off0 = (m_p0 - m_spec0) / float(K)
    M0_cluster = torch.full((K, K), m_off0, device=dev, dtype=dtype)
    M0_cluster.fill_diagonal_(m_diag0)
    M0 = M0_cluster.repeat_interleave(m, dim=0)

    all_mp = np.zeros((n_seeds, K_steps), dtype=np.float64)
    all_mspec = np.zeros((n_seeds, K_steps), dtype=np.float64)
    all_Cp = np.zeros((n_seeds, K_steps), dtype=np.float64)
    all_Cspec = np.zeros((n_seeds, K_steps), dtype=np.float64)
    all_Cintra = np.zeros((n_seeds, K_steps), dtype=np.float64)
    all_Etrain = np.zeros((n_seeds, K_steps), dtype=np.float64)
    all_Egen = np.zeros((n_seeds, K_steps), dtype=np.float64)
    all_a = np.zeros((n_seeds, K_steps, H), dtype=np.float64)
    a_init_val = (1.0 / float(m)) if a0 is None else float(a0)

    for s in range(n_seeds):
        gen = torch.Generator(device=dev).manual_seed(seed_offset + s)
        raw = torch.randn((d, K), generator=gen, device=dev, dtype=dtype)
        Q_w, _ = torch.linalg.qr(raw, mode="reduced")
        W_star = Q_w * math.sqrt(d)

        X = torch.randn((N, L, d), generator=gen, device=dev, dtype=dtype)
        v = torch.randn((N, L), generator=gen, device=dev, dtype=dtype)
        lam_star = torch.matmul(X, W_star) * inv_sqrt_d
        y_star = (torch.softmax(beta * lam_star, dim=1).sum(dim=-1) * v).sum(dim=-1)

        X_te = torch.randn((N_test, L, d), generator=gen, device=dev, dtype=dtype)
        A_star_sum_te = torch.softmax(beta * torch.matmul(X_te, W_star) * inv_sqrt_d, dim=1).sum(dim=-1)

        Z = torch.randn((d, H), generator=gen, device=dev, dtype=dtype)
        Z = Z - (W_star @ (W_star.T @ Z)) / float(d)
        Q_z, _ = torch.linalg.qr(Z, mode="reduced")
        Z = Q_z * math.sqrt(d)
        W = W_star @ M0.T + sigma0 * Z
        a_vec = torch.full((H,), a_init_val, device=dev, dtype=dtype)

        for n in range(K_steps):
            M_ov = (W.T @ W_star) / float(d)
            C_mat = (W.T @ W) / float(d)
            M_hat = U_H.T @ M_ov @ U_K
            C_eig = torch.diagonal(U_H.T @ C_mat @ U_H)

            sqrt_m = math.sqrt(m)
            all_mp[s, n] = M_hat[0, 0].item() / sqrt_m
            all_mspec[s, n] = torch.diagonal(M_hat[1:K, 1:K]).mean().item() / sqrt_m
            all_Cp[s, n] = C_eig[0].item()
            all_Cspec[s, n] = C_eig[1:K].mean().item()
            all_Cintra[s, n] = C_eig[K:].mean().item() if m > 1 else 0.0
            all_a[s, n] = a_vec.cpu().numpy()

            A_te = torch.softmax(beta * torch.matmul(X_te, W) * inv_sqrt_d, dim=1)
            A_sum_te = (A_te * a_vec.view(1, 1, H)).sum(dim=-1)
            all_Egen[s, n] = 0.5 * ((A_sum_te - A_star_sum_te) ** 2).sum(dim=-1).mean().item()

            lam = torch.matmul(X, W) * inv_sqrt_d
            A = torch.softmax(beta * lam, dim=1)
            z = (A * v.unsqueeze(-1)).sum(dim=1)
            Delta = (z * a_vec.unsqueeze(0)).sum(dim=-1) - y_star
            all_Etrain[s, n] = 0.5 * (Delta ** 2).mean().item()

            if n < K_steps - 1:
                if trainable_a:
                    g = beta * Delta.view(N, 1, 1) * a_vec.view(1, 1, H) * A * (v.unsqueeze(-1) - z.unsqueeze(1))
                    grad_data = torch.einsum("nlh,nld->dh", g, X) * inv_sqrt_d
                    grad_a = (Delta.unsqueeze(-1) * z).sum(dim=0) / float(d) + rho_a * a_vec
                    W = (1.0 - rho0 * dt) * W - dt * grad_data
                    a_vec = a_vec - (kappa_a * dt) * grad_a
                else:
                    g_tilde = beta * Delta.view(N, 1, 1) * A * (v.unsqueeze(-1) - z.unsqueeze(1))
                    grad_data = torch.einsum("nlh,nld->dh", g_tilde, X) * inv_sqrt_d
                    W = (1.0 - rho0 * dt) * W - dt * grad_data

        if verbose:
            print(f"[GD K={K}, m={m}, d={d}, alpha={alpha:.1f}] seed {s+1}/{n_seeds} | m_spec(T)={all_mspec[s,-1]:+.4f} | E_g(T)={all_Egen[s,-1]:.4f}")

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "params": dict(alpha=alpha, K=K, m=m, d=d, rho0=rho0, beta=beta, L=L, dt=dt, K_steps=K_steps, n_seeds=n_seeds, trainable_a=trainable_a),
        "t_tilde": np.arange(K_steps, dtype=np.float64) * dt,
        "m_p": all_mp, "m_spec": all_mspec, "a_t": all_a,
        "C_p_diag": all_Cp, "C_spec_diag": all_Cspec, "C_intra_diag": all_Cintra,
        "E_train": all_Etrain, "E_gen": all_Egen,
        "runtime_sec": round(time.perf_counter() - t_start, 2),
    }


def run_dmft_vs_gd_multihead(
    K: int,
    m: int = 1,
    alpha: float = 6.0,
    params: dict[str, Any] | None = None,
    save_name: str | None = None,
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Cross-validate multi-head DMFT (averaged over MC seeds) against finite-d GD and save to results/raw/."""
    cfg = {
        "K": K, "m": m, "alpha": alpha, "rho0": 0.05, "beta": 2.5, "L": 3,
        "dt": 0.03, "K_steps": 100, "sigma0": 0.5, "m_spec0": 0.10, "m_p0": 0.0,
        "M_mc": 3600, "n_mc_seeds": 1, "d": 800, "n_seeds": 8, "max_iter": 140,
        "damping": 0.28, "tol": 1e-4, "compute_instability_kernel": True,
        "device": "cuda", "seed": 42,
    }
    if params:
        cfg.update(params)
    if save_name is None:
        save_name = f"dmft_vs_gd_K{K}_H{K * m}_alpha_{float(cfg['alpha']):.1f}"

    n_mc_seeds = int(cfg["n_mc_seeds"])
    dmft_runs = []
    prev_state = None
    for j in range(n_mc_seeds):
        r_j = solve_dmft_multihead(
            alpha=float(cfg["alpha"]), K=K, m=m, rho0=float(cfg["rho0"]), beta=float(cfg["beta"]),
            L=int(cfg["L"]), dt=float(cfg["dt"]), K_steps=int(cfg["K_steps"]),
            sigma0=float(cfg["sigma0"]), m_spec0=float(cfg["m_spec0"]), m_p0=float(cfg["m_p0"]),
            M_mc=int(cfg["M_mc"]), max_iter=int(cfg["max_iter"]), damping=float(cfg["damping"]),
            tol=float(cfg["tol"]), seed=int(cfg["seed"]) + j, device=str(cfg["device"]),
            init_state=prev_state,
            compute_instability_kernel=bool(cfg["compute_instability_kernel"]), verbose=True,
        )
        prev_state = r_j
        dmft_runs.append(r_j)

    gd_res = run_finite_d_gd_multihead(
        alpha=float(cfg["alpha"]), K=K, m=m, d=int(cfg["d"]), rho0=float(cfg["rho0"]),
        beta=float(cfg["beta"]), L=int(cfg["L"]), dt=float(cfg["dt"]), K_steps=int(cfg["K_steps"]),
        sigma0=float(cfg["sigma0"]), m_spec0=float(cfg["m_spec0"]), m_p0=float(cfg["m_p0"]),
        n_seeds=int(cfg["n_seeds"]), device=str(cfg["device"]), verbose=True,
    )

    def _mean_dmft(key: str) -> np.ndarray:
        return np.mean(np.stack([r[key] for r in dmft_runs], axis=0), axis=0)

    arrays = {
        "t_tilde": dmft_runs[0]["t_tilde"],
        "dmft_m_p": _mean_dmft("m_p"), "dmft_m_spec": _mean_dmft("m_spec"),
        "dmft_C_p": _mean_dmft("C_p"), "dmft_C_spec": _mean_dmft("C_spec"), "dmft_C_intra": _mean_dmft("C_intra"),
        "dmft_R_p": _mean_dmft("R_p"), "dmft_R_spec": _mean_dmft("R_spec"), "dmft_R_intra": _mean_dmft("R_intra"),
        "dmft_M_p": _mean_dmft("M_p"), "dmft_M_spec": _mean_dmft("M_spec"), "dmft_M_intra": _mean_dmft("M_intra"),
        "dmft_E_train": _mean_dmft("E_train"), "dmft_E_gen": _mean_dmft("E_gen"),
        "dmft_history_err": dmft_runs[0]["history_err"],
        "dmft_m_p_seeds": np.stack([r["m_p"] for r in dmft_runs], axis=0),
        "dmft_m_spec_seeds": np.stack([r["m_spec"] for r in dmft_runs], axis=0),
        "dmft_C_p_diag_seeds": np.stack([np.diag(r["C_p"]) for r in dmft_runs], axis=0),
        "dmft_C_spec_diag_seeds": np.stack([np.diag(r["C_spec"]) for r in dmft_runs], axis=0),
        "dmft_C_intra_diag_seeds": np.stack([np.diag(r["C_intra"]) for r in dmft_runs], axis=0),
        "dmft_E_gen_seeds": np.stack([r["E_gen"] for r in dmft_runs], axis=0),
        "gd_m_p": gd_res["m_p"], "gd_m_spec": gd_res["m_spec"],
        "gd_C_p_diag": gd_res["C_p_diag"], "gd_C_spec_diag": gd_res["C_spec_diag"], "gd_C_intra_diag": gd_res["C_intra_diag"],
        "gd_E_train": gd_res["E_train"], "gd_E_gen": gd_res["E_gen"],
    }
    if cfg["compute_instability_kernel"]:
        for k in ("K_spec", "gamma_res", "gamma_gn", "K_ret_int"):
            arrays[f"dmft_{k}"] = _mean_dmft(k)

    cfg["dmft_final_errs"] = [float(r["history_err"][-1]) for r in dmft_runs]
    cfg["dmft_final_err"] = max(cfg["dmft_final_errs"])
    cfg["dmft_runtime_sec"] = round(sum(r["runtime_sec"] for r in dmft_runs), 2)
    cfg["gd_runtime_sec"] = gd_res["runtime_sec"]
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays


def run_alpha_sweep_dmft_multihead(
    K: int = 3,
    m: int = 1,
    params: dict[str, Any] | None = None,
    save_name: str | None = None,
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Sweep alpha from quasi-isotropic init (m_spec0=2e-3) to extract gamma_dyn(alpha)
    and the linearized kernel dissection (gamma_res, gamma_gn, K_ret_int).
    """
    cfg = {
        "K": K, "m": m,
        "alphas": [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0, 10.0, 12.0],
        "seeds": [42, 43, 44, 45, 46, 47],
        "rho0": 0.05, "beta": 2.5, "L": 3, "K_steps": 100,
        "sigma0": 0.5, "m_spec0": 2e-3, "M_mc": 3000,
        "max_iter": 150, "damping": 0.30, "tol": 1e-4,
        "compute_instability_kernel": True, "device": "cuda",
    }
    if params:
        cfg.update(params)
    if save_name is None:
        save_name = f"dmft_K{K}_H{K * m}_alpha_sweep"

    t0 = time.perf_counter()
    alphas = [float(a) for a in cfg["alphas"]]
    seeds = [int(s) for s in cfg["seeds"]]
    arrays: dict[str, np.ndarray] = {
        "alphas": np.asarray(alphas, dtype=np.float64),
        "seeds": np.asarray(seeds, dtype=np.int64),
    }

    prev_res: dict[int, Any] = {s: None for s in seeds}
    prev_dt: dict[int, float | None] = {s: None for s in seeds}

    for i, alpha in enumerate(alphas):
        dt = min(0.035, 0.20 / max(alpha, 1.0))
        damp = 0.18 if alpha >= 8.0 else (0.25 if alpha >= 5.0 else float(cfg["damping"]))
        runs = []
        for s in seeds:
            same_dt = prev_dt[s] is not None and abs(prev_dt[s] - dt) < 1e-9
            res = solve_dmft_multihead(
                alpha=alpha, K=K, m=m, rho0=float(cfg["rho0"]), beta=float(cfg["beta"]),
                L=int(cfg["L"]), dt=dt, K_steps=int(cfg["K_steps"]),
                sigma0=float(cfg["sigma0"]), m_spec0=float(cfg["m_spec0"]), m_p0=0.0,
                M_mc=int(cfg["M_mc"]), max_iter=int(cfg["max_iter"]), damping=damp,
                tol=float(cfg["tol"]), seed=s, device=str(cfg["device"]),
                init_state=prev_res[s] if same_dt else None,
                compute_instability_kernel=bool(cfg["compute_instability_kernel"]),
                verbose=False,
            )
            prev_res[s], prev_dt[s] = res, dt
            runs.append(res)

        errs = [float(r["history_err"][-1]) for r in runs]
        ms_end = [float(r["m_spec"][-1]) for r in runs]
        print(f"[DMFT K={K}, m={m} sweep] alpha={alpha:4.1f} (dt={dt:.4f}) | max_err={max(errs):.1e} | m_spec(T)={np.mean(ms_end):+.5f}", flush=True)

        arrays[f"a{i}_t"] = runs[0]["t_tilde"]
        save_keys = ["m_p", "m_spec", "E_gen", "E_train"]
        if cfg["compute_instability_kernel"]:
            save_keys += ["gamma_res", "gamma_gn", "K_ret_int"]
        for k in save_keys:
            stacked = np.stack([r[k] for r in runs], axis=0)
            arrays[f"a{i}_{k}"] = stacked.mean(axis=0)
            arrays[f"a{i}_{k}_seeds"] = stacked

    cfg["runtime_sec"] = round(time.perf_counter() - t0, 2)
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays

def run_dmft_vs_gd_trainable_a(
    K: int = 2,
    m: int = 1,
    alpha: float = 6.0,
    params: dict[str, Any] | None = None,
    save_name: str | None = None,
    raw_dir: str | Path = "results/raw",
) -> dict[str, np.ndarray]:
    """Cross-validate trainable-a DMFT (averaged over MC seeds) against finite-d GD."""
    cfg = {
        "K": K, "m": m, "alpha": alpha, "rho0": 0.05, "rho_a": 0.05, "kappa_a": 1.5, "a0": 0.4,
        "beta": 2.5, "L": 3, "dt": 0.025, "K_steps": 80, "sigma0": 0.5, "m_spec0": 0.10, "m_p0": 0.0,
        "M_mc": 4000, "n_mc_seeds": 4, "d": 1200, "n_seeds": 8, "max_iter": 200,
        "damping": 0.22, "tol": 1e-4, "device": "cuda", "seed": 42,
    }
    if params:
        cfg.update(params)
    if save_name is None:
        save_name = f"dmft_vs_gd_K{K}_H{K * m}_trainA"

    dmft_runs = []
    prev_state = None
    for j in range(int(cfg["n_mc_seeds"])):
        r_j = solve_dmft_trainable_a(
            alpha=float(cfg["alpha"]), K=K, m=m, rho0=float(cfg["rho0"]), rho_a=float(cfg["rho_a"]),
            kappa_a=float(cfg["kappa_a"]), a0=float(cfg["a0"]), beta=float(cfg["beta"]),
            L=int(cfg["L"]), dt=float(cfg["dt"]), K_steps=int(cfg["K_steps"]),
            sigma0=float(cfg["sigma0"]), m_spec0=float(cfg["m_spec0"]), m_p0=float(cfg["m_p0"]),
            M_mc=int(cfg["M_mc"]), max_iter=int(cfg["max_iter"]), damping=float(cfg["damping"]),
            tol=float(cfg["tol"]), seed=int(cfg["seed"]) + j, device=str(cfg["device"]),
            init_state=prev_state, verbose=True,
        )
        prev_state = r_j
        dmft_runs.append(r_j)

    gd_res = run_finite_d_gd_multihead(
        alpha=float(cfg["alpha"]), K=K, m=m, d=int(cfg["d"]), rho0=float(cfg["rho0"]),
        beta=float(cfg["beta"]), L=int(cfg["L"]), dt=float(cfg["dt"]), K_steps=int(cfg["K_steps"]),
        sigma0=float(cfg["sigma0"]), m_spec0=float(cfg["m_spec0"]), m_p0=float(cfg["m_p0"]),
        n_seeds=int(cfg["n_seeds"]), trainable_a=True, rho_a=float(cfg["rho_a"]),
        kappa_a=float(cfg["kappa_a"]), a0=float(cfg["a0"]), device=str(cfg["device"]), verbose=True,
    )

    a_seeds = np.stack([r["a_t"] for r in dmft_runs], axis=0)
    ms_seeds = np.stack([r["m_spec"] for r in dmft_runs], axis=0)
    eg_seeds = np.stack([r["E_gen"] for r in dmft_runs], axis=0)
    arrays = {
        "t": dmft_runs[0]["t"],
        "dmft_a_t": a_seeds.mean(axis=0), "dmft_a_t_seeds": a_seeds,
        "dmft_m_spec": ms_seeds.mean(axis=0), "dmft_m_spec_seeds": ms_seeds,
        "dmft_E_gen": eg_seeds.mean(axis=0), "dmft_E_gen_seeds": eg_seeds,
        "dmft_history_err": dmft_runs[0]["history_err"],
        "gd_a_t": gd_res["a_t"], "gd_m_spec": gd_res["m_spec"], "gd_E_gen": gd_res["E_gen"],
    }
    cfg["dmft_final_errs"] = [float(r["history_err"][-1]) for r in dmft_runs]
    cfg["dmft_runtime_sec"] = round(sum(r["runtime_sec"] for r in dmft_runs), 2)
    cfg["gd_runtime_sec"] = gd_res["runtime_sec"]
    if save_name:
        save_experiment(save_name, arrays, cfg, raw_dir=raw_dir)
    return arrays