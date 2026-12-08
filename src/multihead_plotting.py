"""Publication figures (fig16-fig25) for Sections 5, 6, and 7.

Reads saved outputs from `results/raw/` and writes `.pdf` (LaTeX) and `.svg` (Quarto)
figures to `results/figures/` using the unified themes of `src/plotting.py`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np

import src.plotting as base_plt
from src.plotting import _leg_fs, _save_fig, compute_gamma_dyn, set_plot_style
from src.utils import load_experiment


def _add_curve_arrow(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    idx: int,
    direction: int = 1,
    color: str = "black",
    mutation_scale: float = 14.0,
) -> None:
    """Place a clean directional arrowhead at the midpoint of segment (idx, idx + direction)."""
    idx = int(np.clip(idx, 1, len(x) - 2))
    i_next = idx + direction
    xm = 0.5 * (x[idx] + x[i_next])
    ym = 0.5 * (y[idx] + y[i_next])
    dx = x[i_next] - x[idx]
    dy = y[i_next] - y[idx]
    ax.annotate(
        "",
        xy=(xm + 1e-3 * dx, ym + 1e-3 * dy),
        xytext=(xm - 1e-3 * dx, ym - 1e-3 * dy),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, mutation_scale=mutation_scale, shrinkA=0, shrinkB=0),
        zorder=8,
    )


# ===========================================================================
# SECTION 5: Multi-Head Complexity (H = K)
# ===========================================================================

def plot_rs_sk_phase_diagram(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figure 16: RS S_K phase transition for H = K in {2, 3, 4} at beta = 2.5 and 4.0."""
    set_plot_style()
    arr, _ = load_experiment("rs_multihead_SK", raw_dir)
    alphas = arr["alphas"]
    cols = {2: base_plt.NAVY, 3: base_plt.AMBER, 4: base_plt.CRIMSON}

    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.6), sharex=True)
    for row, (beta, b_tag) in enumerate([(2.5, "b2p5"), (4.0, "b4p0")]):
        for K in (2, 3, 4):
            c = cols[K]
            ms = arr[f"K{K}_{b_tag}_down_m_spec"]
            df = arr[f"K{K}_{b_tag}_down_f_erm"] - arr[f"K{K}_{b_tag}_sym_f_erm"]
            S = arr[f"K{K}_{b_tag}_down_S_spec"]
            axes[row, 0].plot(alphas, ms, lw=2.3, color=c, label=rf"$K = {K}$")
            axes[row, 1].plot(alphas, df, lw=2.3, color=c, label=rf"$K = {K}$")
            axes[row, 2].plot(alphas, S, lw=2.3, color=c, label=rf"$K = {K}$")

        axes[row, 0].set(ylabel=r"$m_{\mathrm{spec}}$", title=rf"Specialization ($\beta = {beta:g}$)")
        axes[row, 1].axhline(0.0, color="k", ls="--", lw=1.0)
        axes[row, 1].set(ylabel=r"$f_{\mathrm{spec}} - f_{\mathrm{sym}}$", title=rf"Free-energy gain ($\beta = {beta:g}$)")
        axes[row, 2].set(ylabel=r"$S_{\mathrm{spec}}$", title=rf"Orthogonal decorrelation ($\beta = {beta:g}$)")
        for col in range(3):
            axes[row, col].legend(fontsize=_leg_fs(-0.4))

    for col in range(3):
        axes[1, col].set_xlabel(r"$\alpha = N/d$")

    plt.tight_layout()
    _save_fig(fig, "fig16_rs_sk_phase_diagram", fig_dir, show=show)


def plot_tricritical_and_partial_k3(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figure 17: Cubic-Landau first-order hysteresis (tricritical scan) and K=3 partial states (S_1 x S_2)."""
    set_plot_style()
    tri_name = "rs_tricritical_hysteresis_K4" if (Path(raw_dir) / "rs_tricritical_hysteresis_K4.npz").exists() else "rs_tricritical_SK"
    tri, cfg_tri = load_experiment(tri_name, raw_dir)
    rs_sk, _ = load_experiment("rs_multihead_SK", raw_dir)
    rs_part, _ = load_experiment("rs_partial_k3", raw_dir)
    iso, cfg_iso = load_experiment("erm_K3_H3_isotropic", raw_dir)
    inf, _ = load_experiment("erm_K3_H3_informed", raw_dir)

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3))

    # 1. Tricritical hysteresis (K=4, beta=3.5 across rho0)
    ax = axes[0]
    a_tri = tri["alphas"]
    rho0s = [r for r in tri["rho0s"] if r in (1.0, 1.5, 3.0)] or list(tri["rho0s"])
    cols_r = [base_plt.SLATE, base_plt.NAVY, base_plt.CRIMSON]
    K_show = int(tri["Ks"][-1])
    for r, col in zip(rho0s, cols_r):
        r_tag = f"r{str(float(r)).replace('.', 'p')}"
        md = tri[f"K{K_show}_{r_tag}_down_m_spec"]
        mu = tri[f"K{K_show}_{r_tag}_up_m_spec"]
        ax.plot(a_tri, md, "-", color=col, lw=2.3, label=rf"$\rho_0={r:g}$")
        ax.plot(a_tri, mu, "--", color=col, lw=1.8, alpha=0.88)
        idx_down = int(np.argmin(np.abs(a_tri - 13.0)))
        _add_curve_arrow(ax, a_tri, md, idx_down, direction=-1, color=col)
        if r >= 1.5:
            idx_jump = int(np.argmax(np.diff(mu)))
            _add_curve_arrow(ax, a_tri, mu, idx_jump, direction=+1, color=col)
            idx_low = int(np.argmin(np.abs(a_tri - 11.0)))
            _add_curve_arrow(ax, a_tri, mu, idx_low, direction=+1, color=col)
    ax.set(
        xlabel=r"$\alpha = N/d$", ylabel=r"$m_{\mathrm{spec}}$",
        title=rf"1st-order hysteresis ($K={K_show}, \beta={cfg_tri['beta']:g}$)",
    )
    ax.legend(title="solid: down, dashed: up", title_fontsize=_leg_fs(-1.4), fontsize=_leg_fs(-1.0), loc="upper left")

    # 2. K = 3 Generalization error: RS branches vs stratified ERM
    ax = axes[1]
    a_rs = rs_sk["alphas"]
    a_erm = iso["alphas"]
    n_rec_flat = iso["n_rec"].astype(int).ravel()
    eg_flat = iso["E_g"].ravel()
    a_flat = np.broadcast_to(a_erm[:, None], iso["E_g"].shape).ravel()
    if iso["E_g"].shape[1] > 1:
        a_flat = a_flat + np.random.default_rng(0).uniform(-0.14, 0.14, a_flat.shape)

    ax.plot(a_rs, rs_sk["K3_b2p5_down_E_g"], color=base_plt.NAVY, lw=2.4, zorder=5, label=r"RS $S_3$ (spec.)")
    ax.plot(a_rs, rs_sk["K3_b2p5_sym_E_g"], "--", color=base_plt.AMBER, lw=2.2, zorder=5, label=r"RS $S_3$ (sym.)")
    mask_p = rs_part["alphas"] <= 8.0
    ax.plot(
        rs_part["alphas"][mask_p], rs_part["E_g"][mask_p], "-.", color=base_plt.PURPLE, lw=2.6, zorder=6,
        path_effects=[pe.Stroke(linewidth=4.2, foreground="white", alpha=0.85), pe.Normal()],
        label=r"RS partial ($S_1 \times S_2$)",
    )
    ax.errorbar(
        inf["alphas"], inf["E_g"].mean(1), yerr=inf["E_g"].std(1),
        fmt="s", ms=5.0, mfc="white", mec=base_plt.FOREST, mew=1.6, ecolor=base_plt.FOREST,
        capsize=2.5, zorder=7, label=rf"ERM informed ($d={cfg_iso['d']}$)",
    )
    step_sc = max(1, len(a_flat) // 900)
    a_sc, eg_sc, nr_sc = a_flat[::step_sc], eg_flat[::step_sc], n_rec_flat[::step_sc]
    m0, m12, m3 = (nr_sc == 0), (nr_sc == 1) | (nr_sc == 2), (nr_sc == 3)
    ax.scatter(a_sc[m0], eg_sc[m0], color="#94A3B8", alpha=0.35, s=13, edgecolors="none", zorder=3, label="ERM iso (0 rec.)")
    ax.scatter(a_sc[m12], eg_sc[m12], color=base_plt.CRIMSON, alpha=0.38, s=14, edgecolors="none", zorder=4, label="ERM iso (1–2 rec.)")
    ax.scatter(a_sc[m3], eg_sc[m3], color=base_plt.NAVY, alpha=0.25, s=12, edgecolors="none", zorder=3)
    leg = ax.legend(fontsize=_leg_fs(-1.6), loc="upper right")
    for h in leg.legend_handles:
        if hasattr(h, "set_alpha"):
            h.set_alpha(0.9)

    # 3. Smooth stacked phase-fraction diagram
    ax = axes[2]
    bar_cols = ["#CBD5E1", base_plt.AMBER, base_plt.FOREST, base_plt.NAVY]
    labels = ["0 teachers (trapped)", "1 teacher", "2 teachers", "3 teachers (full)"]
    if iso["E_g"].shape[1] == 1:
        a_grid_s = np.linspace(max(1.0, float(a_erm.min())), float(a_erm.max()), 140)
        bw = 0.55
        W = np.exp(-0.5 * ((a_grid_s[:, None] - a_flat[None, :]) / bw) ** 2)
        W /= W.sum(axis=1, keepdims=True)
        fracs = np.stack([W @ (n_rec_flat == k).astype(np.float64) for k in range(4)], axis=1)
        ax.stackplot(a_grid_s, fracs.T, colors=bar_cols, labels=labels, alpha=0.92)
        ax.set_xlim(float(a_grid_s[0]), float(a_grid_s[-1]))
    else:
        n_rec = iso["n_rec"].astype(int)
        n_seeds = n_rec.shape[1]
        fracs = np.asarray([[(n_rec[i] == k).sum() / n_seeds for k in range(4)] for i in range(len(a_erm))])
        ax.stackplot(a_erm, fracs.T, colors=bar_cols, labels=labels, alpha=0.92)
        ax.set_xlim(float(a_erm[0]), float(a_erm[-1]))
    ax.set(xlabel=r"$\alpha = N/d$", ylabel="Fraction of isotropic runs", ylim=(0.0, 1.0), title=r"Empirical partial recovery ($S_3 \to S_2 \times S_1$)")
    ax.legend(
        fontsize=_leg_fs(-1.2), loc="lower left",
        frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.94,
    )
    plt.tight_layout()
    _save_fig(fig, "fig17_tricritical_and_partial_k3", fig_dir, show=show)


def plot_dmft_k3_collapse_and_dissection(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figure 18: DMFT S_3 validation, alpha/K scaling collapse of gamma_dyn, and K_spec dissection."""
    set_plot_style()
    val, cfg = load_experiment("dmft_vs_gd_K3_H3_alpha_6.0", raw_dir)
    sw_k2, _ = load_experiment("dmft_alpha_sweep", raw_dir)
    sw_k3, _ = load_experiment("dmft_K3_H3_alpha_sweep", raw_dir)

    t = val["t_tilde"]
    d = cfg["d"]

    def _gammas(arr: dict[str, np.ndarray], key: str) -> tuple[np.ndarray, np.ndarray]:
        means, stds = [], []
        for i in range(len(arr["alphas"])):
            ti = arr[f"a{i}_t"]
            gs = [compute_gamma_dyn(ti, s, t_min=0.8, t_max=1.65) for s in arr[f"a{i}_{key}"]]
            means.append(float(np.mean(gs)))
            stds.append(float(np.std(gs, ddof=1) / np.sqrt(len(gs))) if len(gs) > 1 else 0.0)
        return np.asarray(means), np.asarray(stds)

    g2_m, g2_s = _gammas(sw_k2, "eps_seeds")
    g3_m, g3_s = _gammas(sw_k3, "m_spec_seeds")
    gamma_on_2, gamma_on_3 = 0.6480, 0.5656

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3))

    # 1. DMFT vs GD validation (K=3, alpha=6)
    ax = axes[0]
    for dmft_k, gd_k, lbl, col in [
        ("dmft_m_p", "gd_m_p", r"$m_+(t)$", base_plt.NAVY),
        ("dmft_m_spec", "gd_m_spec", r"$m_{\mathrm{spec}}(t)$", base_plt.CRIMSON),
    ]:
        mean_gd, std_gd = val[gd_k].mean(0), val[gd_k].std(0)
        ax.plot(t, val[dmft_k], color=col, lw=2.3, label=f"DMFT {lbl}")
        ax.plot(t, mean_gd, "--", color=col, lw=1.8, label=rf"GD ($d={d}$) {lbl}")
        ax.fill_between(t, mean_gd - std_gd, mean_gd + std_gd, color=col, alpha=0.18)
    ax.set(xlabel=r"Time $t$", ylabel="Overlaps", title=r"DMFT vs GD ($K=3, \alpha=6$)")
    ax.legend(fontsize=_leg_fs(-1.0))

    # 2. Collapse in alpha / K
    ax = axes[1]
    x2, x3 = sw_k2["alphas"] / 2.0, sw_k3["alphas"] / 3.0
    m2, m3 = x2 <= 3.05, x3 <= 3.05
    ax.errorbar(x2[m2], g2_m[m2] / gamma_on_2, yerr=g2_s[m2] / gamma_on_2, fmt="o-", color=base_plt.NAVY, capsize=3, label=r"$K = 2$")
    ax.errorbar(x3[m3], g3_m[m3] / gamma_on_3, yerr=g3_s[m3] / gamma_on_3, fmt="s-", color=base_plt.AMBER, capsize=3, label=r"$K = 3$")
    ax.axhline(0.0, color="k", ls="--", lw=1.0)
    ax.axvspan(0.54, 0.68, color=base_plt.SLATE, alpha=0.12, label=r"Onset $\alpha/K \approx 0.55\text{--}0.68$")
    ax.set_xscale("log")
    ax.set_xlim(0.28, 3.25)
    ax.set_xticks([0.3, 0.5, 1.0, 2.0, 3.0])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set(xlabel=r"Effective sample complexity $\alpha / K$", ylabel=r"$\gamma_{\mathrm{dyn}}(\alpha) / \gamma(K)$", title=r"$\alpha/K$ collapse of dynamical onset")
    ax.legend(fontsize=_leg_fs(-1.0), loc="upper left")

    # 3. Exact linearized instability kernel dissection (K=3, alpha=6)
    ax = axes[2]
    alpha_val = float(cfg["alpha"])
    ax.plot(t, alpha_val * val["dmft_gamma_res"], color=base_plt.FOREST, lw=2.3, label=r"Residual drive $\alpha\gamma_{\mathrm{res}}(t)$")
    ax.plot(t, -alpha_val * val["dmft_gamma_gn"], color=base_plt.CRIMSON, lw=2.3, label=r"GN brake $-\alpha\gamma_{\mathrm{GN}}(t)$")
    ax.plot(t, val["dmft_K_ret_int"], color=base_plt.AMBER, lw=2.3, label=r"Onsager retarded $\int \mathcal{K}_{\mathrm{ret}}$")
    net = alpha_val * (val["dmft_gamma_res"] - val["dmft_gamma_gn"]) + val["dmft_K_ret_int"] - float(cfg["rho0"])
    ax.plot(t, net, "--", color=base_plt.NAVY, lw=2.1, label=r"Net effective rate")
    ax.axhline(0.0, color="k", ls=":", lw=1.0)
    ax.set(xlabel=r"Time $t$", ylabel="Kernel contribution", title=r"Linearized kernel dissection ($K=3, \alpha=6$)")
    ax.legend(fontsize=_leg_fs(-1.4))

    plt.tight_layout()
    _save_fig(fig, "fig18_dmft_k3_collapse_and_dissection", fig_dir, show=show)


# ===========================================================================
# SECTION 6: Overparameterization (H = mK), Frustration & Cascade (Fixed a_h)
# ===========================================================================

def plot_rs_overparam_meanfield(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figure 19: 3-mode RS theory (S_K wr S_m) showing finite mean-field limit m -> inf."""
    set_plot_style()
    rs_ov, _ = load_experiment("rs_multihead_overparam", raw_dir)
    rs_sk, _ = load_experiment("rs_multihead_SK", raw_dir)
    a_ov, a_sk = rs_ov["alphas"], rs_sk["alphas"]

    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.6), sharex=True)

    # Row 0: K = 2, H in {2, 4, 8, 16}
    axes[0, 0].plot(a_sk, rs_sk["K2_b2p5_down_m_spec"], color=base_plt.NAVY, lw=2.3, label=r"$H=2\;(m=1)$")
    axes[0, 1].plot(a_sk, rs_sk["K2_b2p5_down_S_spec"], color=base_plt.NAVY, lw=2.3, label=r"$H=2:\;S_{\mathrm{spec}}$")
    axes[0, 2].plot(a_sk, rs_sk["K2_b2p5_down_E_g"], color=base_plt.NAVY, lw=2.3, label=r"$H=2\;(m=1)$")

    for H, col in [(4, base_plt.AMBER), (8, base_plt.CRIMSON), (16, base_plt.FOREST)]:
        key = f"K2_H{H}_m_spec"
        if key not in rs_ov:
            continue
        m = H // 2
        axes[0, 0].plot(a_ov, rs_ov[key], "o-", ms=3.2, lw=2.1, color=col, label=rf"$H={H}\;(m={m})$")
        axes[0, 1].plot(a_ov, rs_ov[f"K2_H{H}_S_intra"], "s-", ms=3.0, lw=2.0, color=col, label=rf"$H={H}:\;S_{{\mathrm{{intra}}}}$")
        axes[0, 2].plot(a_ov, rs_ov[f"K2_H{H}_E_g"], "o-", ms=3.2, lw=2.1, color=col, label=rf"$H={H}\;(m={m})$")

    # Row 1: K = 3, H in {3, 6, 9, 12}
    axes[1, 0].plot(a_sk, rs_sk["K3_b2p5_down_m_spec"], color=base_plt.NAVY, lw=2.3, label=r"$H=3\;(m=1)$")
    axes[1, 1].plot(a_sk, rs_sk["K3_b2p5_down_S_spec"], color=base_plt.NAVY, lw=2.3, label=r"$H=3:\;S_{\mathrm{spec}}$")
    axes[1, 2].plot(a_sk, rs_sk["K3_b2p5_down_E_g"], color=base_plt.NAVY, lw=2.3, label=r"$H=3\;(m=1)$")

    for H, col in [(6, base_plt.AMBER), (9, base_plt.CRIMSON), (12, base_plt.FOREST)]:
        key = f"K3_H{H}_m_spec"
        if key not in rs_ov:
            continue
        m = H // 3
        axes[1, 0].plot(a_ov, rs_ov[key], "o-", ms=3.2, lw=2.1, color=col, label=rf"$H={H}\;(m={m})$")
        axes[1, 1].plot(a_ov, rs_ov[f"K3_H{H}_S_intra"], "s-", ms=3.0, lw=2.0, color=col, label=rf"$H={H}:\;S_{{\mathrm{{intra}}}}$")
        axes[1, 2].plot(a_ov, rs_ov[f"K3_H{H}_E_g"], "o-", ms=3.2, lw=2.1, color=col, label=rf"$H={H}\;(m={m})$")

    titles = [r"Specialization $m_{\mathrm{spec}}$", r"Orthogonal noise ($S_{\mathrm{intra}}, S_{\mathrm{spec}}$)", r"Generalization error $\mathcal{E}_g$"]
    ylabels = [r"$m_{\mathrm{spec}}$", "Variance", r"$\mathcal{E}_g$"]
    for r, K in enumerate((2, 3)):
        for c in range(3):
            axes[r, c].set(ylabel=ylabels[c], title=rf"$K={K}$ — {titles[c]}")
            axes[r, c].legend(fontsize=_leg_fs(-1.2))
    for c in range(3):
        axes[1, c].set_xlabel(r"$\alpha = N/d$")

    plt.tight_layout()
    _save_fig(fig, "fig19_rs_overparam_meanfield", fig_dir, show=show)


def plot_erm_overparam_and_meanfield(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    fig_name: str = "fig20_erm_overparam_and_meanfield",
    show: bool = True,
) -> None:
    """Figure 20: Collapse of bimodality, K=3 gain, and mean-field saturation."""
    set_plot_style()
    k2_h4, _ = load_experiment("erm_K2_H4_isotropic", raw_dir)
    k3_h3, _ = load_experiment("erm_K3_H3_isotropic", raw_dir)
    k3_h6, _ = load_experiment("erm_K3_H6_isotropic", raw_dir)
    rs_ov, _ = load_experiment("rs_multihead_overparam", raw_dir)
    rs_sk, _ = load_experiment("rs_multihead_SK", raw_dir)

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3))

    # 1. Collapse of bimodality (K=2, H=4)
    ax = axes[0]
    a_h4 = np.broadcast_to(k2_h4["alphas"][:, None], k2_h4["E_g"].shape).ravel()
    eg_h4 = k2_h4["E_g"].ravel()
    ax.scatter(a_h4, eg_h4, color=base_plt.AMBER, alpha=0.32, s=14, edgecolors="none", zorder=3, label=r"ERM $H=4$ (isotropic)")
    ax.plot(rs_ov["alphas"], rs_ov["K2_H4_E_g"], color=base_plt.NAVY, lw=2.4, zorder=5, label=r"RS equilibrium ($K=2, H=4$)")
    ax.set(xlabel=r"$\alpha = N/d$", ylabel=r"$\mathcal{E}_g$", xlim=(0.3, 12.2), title=r"Collapse of bimodality ($K=2, H=4$)")
    leg0 = ax.legend(fontsize=_leg_fs(-1.0))
    for h in leg0.legend_handles:
        if hasattr(h, "set_alpha"):
            h.set_alpha(0.9)

    # 2. Overparameterization gain (K=3): coherent AMBER / AMBER_DARK pair for H=6
    ax = axes[1]
    a_h3 = np.broadcast_to(k3_h3["alphas"][:, None], k3_h3["E_g"].shape).ravel()
    eg_h3 = k3_h3["E_g"].ravel()
    a_h6 = np.broadcast_to(k3_h6["alphas"][:, None], k3_h6["E_g"].shape).ravel()
    eg_h6 = k3_h6["E_g"].ravel()

    ax.scatter(a_h3, eg_h3, color=base_plt.NAVY, alpha=0.25, s=13, edgecolors="none", zorder=2, label=r"ERM $H=3$ ($m=1$)")
    ax.scatter(a_h6, eg_h6, color=base_plt.AMBER, alpha=0.28, s=13, edgecolors="none", zorder=3, label=r"ERM $H=6$ ($m=2$)")
    ax.plot(rs_sk["alphas"], rs_sk["K3_b2p5_down_E_g"], "-", color=base_plt.NAVY, lw=2.3, zorder=5, label=r"RS $H=3$ (eq.)")
    ax.plot(rs_ov["alphas"], rs_ov["K3_H6_E_g"], "--", color=base_plt.AMBER_DARK, lw=2.3, zorder=6, label=r"RS $H=6$ (eq.)")
    ax.set(xlabel=r"$\alpha = N/d$", ylabel=r"$\mathcal{E}_g$", xlim=(0.5, 12.5), title=r"Overparameterization gain ($K=3$)")
    leg1 = ax.legend(fontsize=_leg_fs(-1.2), loc="upper right")
    for h in leg1.legend_handles:
        if hasattr(h, "set_alpha"):
            h.set_alpha(0.9)

    # 3. Mean-field saturation (K=2, alpha=4)
    ax = axes[2]
    Hs = [2, 4, 8, 16]
    all_egs, rs_eg_at4 = [], []
    for idx, H in enumerate(Hs):
        mf, _ = load_experiment(f"erm_meanfield_K2_H{H}_alpha4", raw_dir)
        eg = mf["E_g"][0]
        all_egs.append(eg)
        ax.scatter(
            np.full(len(eg), idx) + np.random.default_rng(H).uniform(-0.16, 0.16, len(eg)),
            eg, color=base_plt.NAVY, alpha=0.25, s=16, edgecolors="none", zorder=3,
            label=f"ERM seeds ({len(eg)})" if idx == 0 else None,
        )
        if H == 2:
            rs_eg_at4.append(float(np.interp(4.0, rs_sk["alphas"], rs_sk["K2_b2p5_down_E_g"])))
        elif f"K2_H{H}_E_g" in rs_ov:
            rs_eg_at4.append(float(np.interp(4.0, rs_ov["alphas"], rs_ov[f"K2_H{H}_E_g"])))
        else:
            rs_eg_at4.append(np.nan)

    vp = ax.violinplot(all_egs, positions=range(len(Hs)), widths=0.52, showmeans=False, showmedians=False, showextrema=False)
    for body in vp["bodies"]:
        body.set_facecolor(base_plt.NAVY)
        body.set_edgecolor(base_plt.NAVY)
        body.set_alpha(0.14)
        body.set_linewidth(0.8)

    ax.plot(range(len(Hs)), rs_eg_at4, "s--", color=base_plt.FOREST, lw=2.3, ms=6.8, zorder=6, label="RS equilibrium")
    ax.set_xticks(range(len(Hs)))
    ax.set_xticklabels([f"$H={H}$" for H in Hs])
    ax.set(xlabel="Number of student heads $H$", ylabel=r"$\mathcal{E}_g$ at $\alpha = 4.0$", title=r"Mean-field saturation ($K=2, \alpha=4$)")
    leg = ax.legend(fontsize=_leg_fs(-1.0), loc="upper right")
    for h in leg.legend_handles:
        if hasattr(h, "set_alpha"):
            h.set_alpha(0.85)

    plt.tight_layout()
    _save_fig(fig, fig_name, fig_dir, show=show)


def plot_dmft_3modes_k2_h4(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figure 21: 3-mode DMFT (K=2, H=4, alpha=4.0) vs GD and Gauss-Newton friction reduction."""
    set_plot_style()
    val, cfg = load_experiment("dmft_vs_gd_K2_H4_alpha_4.0", raw_dir)

    t4 = val["t_tilde"]
    if "h2_t" in val:
        t2, h2_eps, h2_Mm = val["h2_t"], val["h2_eps"], val["h2_M_m"]
    else:
        ref_h2, _ = load_experiment("dmft_vs_gd_alpha_4.0", raw_dir)
        t2, h2_eps, h2_Mm = ref_h2["t"], ref_h2["dmft_eps"], ref_h2["dmft_M_m"]
    n_cmp = min(len(t2), len(t4))
    d = cfg["d"]

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3))

    # 1. Specialization m_spec(t_tilde)
    ax = axes[0]
    mean_gd, std_gd = val["gd_m_spec"].mean(0), val["gd_m_spec"].std(0)
    ax.plot(t4, val["dmft_m_spec"], color=base_plt.CRIMSON, lw=2.3, label=r"DMFT $H=4$ ($m_{\mathrm{spec}}$)")
    ax.plot(t4, mean_gd, "--", color=base_plt.CRIMSON, lw=1.8, label=rf"GD $H=4$ ($d={d}$)")
    ax.fill_between(t4, mean_gd - std_gd, mean_gd + std_gd, color=base_plt.CRIMSON, alpha=0.18)
    ax.plot(t2[:n_cmp], 2.0 * h2_eps[:n_cmp], ":", color=base_plt.NAVY, lw=2.3, label=r"DMFT $H=2$ ($2\epsilon$)")
    ax.set(xlabel=r"Rescaled time $\tilde{t}$", ylabel=r"$m_{\mathrm{spec}}(\tilde{t})$", title=r"Specialization: $H=4$ vs $H=2$ ($\alpha=4$)")
    ax.legend(fontsize=_leg_fs(-0.8))

    # 2. 3rd mode C_intra vs C_spec
    ax = axes[1]
    for dmft_k, gd_k, lbl, col in [
        ("dmft_C_spec", "gd_C_spec_diag", r"$C_{\mathrm{spec}}$", base_plt.NAVY),
        ("dmft_C_intra", "gd_C_intra_diag", r"$C_{\mathrm{intra}}$", base_plt.AMBER),
    ]:
        dmft_diag = np.diag(val[dmft_k])
        mean_c, std_c = val[gd_k].mean(0), val[gd_k].std(0)
        ax.plot(t4, dmft_diag, color=col, lw=2.3, label=f"DMFT {lbl}")
        ax.plot(t4, mean_c, "--", color=col, lw=1.8, label=f"GD {lbl}")
        ax.fill_between(t4, mean_c - std_c, mean_c + std_c, color=col, alpha=0.18)
    ax.set(xlabel=r"Rescaled time $\tilde{t}$", ylabel="Squared norm", title=r"3rd mode $C_{\mathrm{intra}}$ vs $C_{\mathrm{spec}}$ ($\alpha=4$)")
    ax.legend(fontsize=_leg_fs(-0.8))

    # 3. Gauss-Newton friction reduction
    ax = axes[2]
    ax.plot(t4, -np.diag(val["dmft_M_spec"]), color=base_plt.CRIMSON, lw=2.3, label=r"$H=4:\;\Gamma_{\mathrm{spec}}$")
    ax.plot(t4, -np.diag(val["dmft_M_intra"]), color=base_plt.AMBER, lw=2.3, label=r"$H=4:\;\Gamma_{\mathrm{intra}}$")
    ax.plot(t2[:n_cmp], -np.diag(h2_Mm)[:n_cmp], ":", color=base_plt.NAVY, lw=2.3, label=r"$H=2:\;\Gamma_-$")
    ax.axhline(0.0, color="k", ls="--", lw=1.0)
    ax.set(xlabel=r"Rescaled time $\tilde{t}$", ylabel=r"Instantaneous friction $\Gamma(\tilde{t})$", title=r"Gauss-Newton friction reduction ($\alpha=4$)")
    ax.legend(fontsize=_leg_fs(-0.8))

    plt.tight_layout()
    _save_fig(fig, "fig21_dmft_3modes_k2_h4", fig_dir, show=show)


def plot_frustration_and_cascade(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figure 22: Geometric frustration fixed point (H=3, K=2) and hierarchical K=4 cascade (SGD vs online ODEs)."""
    set_plot_style()
    inc, _ = load_experiment("ext_incommensurable_H3_K2", raw_dir)
    cas, cfg_cas = load_experiment("ext_hierarchical_K4_cascade", raw_dir)
    ode_cas, _ = load_experiment("ext_hierarchical_K4_ode", raw_dir)

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3))
    cols_h = [base_plt.NAVY, base_plt.AMBER, base_plt.CRIMSON]

    # 1. Frustration fixed point in (w1*, w2*) plane
    ax = axes[0]
    ax.plot([0, 1.3], [0, 1.3], "--", color="#CBD5E1", lw=1.3)
    ax.scatter([1, 0], [0, 1], s=75, facecolors="white", edgecolors=[base_plt.NAVY, base_plt.AMBER], linewidths=2.1, zorder=5, label=r"Teachers $w_1^\star, w_2^\star$")
    for h in range(3):
        ov_f = inc["fixed_overlaps"][0, :, h, :]
        ax.plot(ov_f[:, 0], ov_f[:, 1], "-", color=cols_h[h], lw=2.2, alpha=0.90)
        ax.scatter([ov_f[-1, 0]], [ov_f[-1, 1]], marker="x", s=70, color=cols_h[h], zorder=6)
        ds = np.hypot(np.diff(ov_f[:, 0]), np.diff(ov_f[:, 1]))
        s_cum = np.concatenate([[0.0], np.cumsum(ds)])
        if s_cum[-1] > 0.15:
            for frac in (0.35, 0.75):
                idx_arr = int(np.argmin(np.abs(s_cum - frac * s_cum[-1])))
                _add_curve_arrow(ax, ov_f[:, 0], ov_f[:, 1], idx_arr, direction=+1, color=cols_h[h], mutation_scale=13.0)
    if "fp_mu_par" in inc:
        mp, mq, ms = float(inc["fp_mu_par"]), float(inc["fp_mu_perp"]), float(inc["fp_mu_s"])
        ax.scatter([mp, mq, ms], [mq, mp, ms], marker="*", s=140, color="black", zorder=7, label="Variational fixed point")
    ax.set(xlabel=r"Overlap with $w_1^\star$", ylabel=r"Overlap with $w_2^\star$", title=r"Geometric frustration ($H=3, K=2$, $a_h=2/3$)")
    ax.legend(fontsize=_leg_fs(-1.0), loc="upper right")

    # 2. Hierarchical K=4 cascade: Online SGD vs closed online ODEs
    ax = axes[1]
    is_online = "tau" in cas
    tau_sim = cas["tau"] if is_online else float(cfg_cas["alpha"]) * cas["t"]
    sim_tag = "SGD" if is_online else "GD"
    tau_max_plot = 70
    mask_sim = tau_sim <= tau_max_plot + 1e-9
    ode_mask = ode_cas["tau"] <= tau_max_plot + 1e-9
    cols_k = [base_plt.NAVY, base_plt.FOREST, base_plt.AMBER, base_plt.CRIMSON]

    for k, nu in enumerate(cas["norms"]):
        med = np.median(cas["rel_recovery"][:, mask_sim, k], axis=0)
        q25, q75 = np.percentile(cas["rel_recovery"][:, mask_sim, k], [25, 75], axis=0)
        ax.plot(tau_sim[mask_sim], med, "-", color=cols_k[k], lw=2.2, label=rf"$\nu_{k+1}={nu:g}$ ({sim_tag})")
        ax.fill_between(tau_sim[mask_sim], q25, q75, color=cols_k[k], alpha=0.16)
        ax.plot(ode_cas["tau"][ode_mask], ode_cas["max_cos"][ode_mask, k], "--", color=cols_k[k], lw=1.8, alpha=0.9)
    ax.set(xlabel=r"Online time $\tau$", ylabel=r"$\max_h \cos(w_h, u_k^\star)$", ylim=(0, 1.05), title=rf"Hierarchical cascade (solid: {sim_tag}, dashed: ODE)")
    ax.legend(loc="lower right", fontsize=_leg_fs(-1.0))

    # 3. Sequential generalization error staircase vs analytical plateau floors
    ax = axes[2]
    mask_eg = tau_sim <= 55.0
    ode_mask_eg = ode_cas["tau"] <= 55.0
    eg_med = np.median(cas["E_gen"][:, mask_eg], axis=0)
    eg_q25, eg_q75 = np.percentile(cas["E_gen"][:, mask_eg], [25, 75], axis=0)
    sim_lbl = rf"Online SGD ($d={cfg_cas['d']}$)" if is_online else rf"GD ($d={cfg_cas['d']}, \alpha={cfg_cas['alpha']:g}$)"
    ax.plot(tau_sim[mask_eg], eg_med, color=base_plt.NAVY, lw=2.3, label=sim_lbl)
    ax.fill_between(tau_sim[mask_eg], eg_q25, eg_q75, color=base_plt.NAVY, alpha=0.18)
    ax.plot(ode_cas["tau"][ode_mask_eg], ode_cas["E_g"][ode_mask_eg], "--", color=base_plt.CRIMSON, lw=2.1, label="Online ODEs")
    if "plateau_eg" in ode_cas:
        for s_idx, eg_p in enumerate(ode_cas["plateau_eg"]):
            ax.axhline(float(eg_p), color=base_plt.SLATE, ls=":", lw=1.2, label="Theoretical plateaus" if s_idx == 0 else None)
    ax.set_yscale("log")
    ax.set_xlim(0.0, 55.0)
    ax.set_ylim(4e-4, 0.55)
    ax.set(xlabel=r"Online time $\tau$", ylabel=r"Generalization error $\mathcal{E}_g$", title=r"Saddle-to-saddle error staircase")
    ax.legend(fontsize=_leg_fs(-1.0), loc="lower left")

    plt.tight_layout()
    _save_fig(fig, "fig22_frustration_and_cascade", fig_dir, show=show)


# ===========================================================================
# SECTION 7: Trainable Output Weights (a_h in R)
# ===========================================================================

def plot_pruning_splitting_staircase(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figure 23: First-order pruning-splitting staircase, H=3 pruning, and large-m 2nd-order transition."""
    set_plot_style()
    st, _ = load_experiment("ext_staircase_H6_K2", raw_dir)
    inc, _ = load_experiment("ext_incommensurable_H3_K2", raw_dir)
    mf, _ = load_experiment("ext_meanfield_pruning_H16_K2", raw_dir)

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3))

    # 1. Staircase for (H=6, K=2)
    ax = axes[0]
    lams = st["lambdas"]
    ax.errorbar(lams, st["n_active"].mean(1), yerr=st["n_active"].std(1), fmt="o-", color=base_plt.NAVY, lw=2.3, capsize=3, label="Active heads (ERM)")
    lam_grid = np.linspace(lams.min(), lams.max(), 400)
    n_th = np.where(lam_grid < 2.0, 2.0, np.where(lam_grid < 6.0, 4.0, 6.0))
    ax.plot(lam_grid, n_th, "--", color=base_plt.CRIMSON, lw=2.0, label=r"Theory ($\Lambda_m^\star = m(m+1)$)")
    ax.axvline(2.0, color=base_plt.SLATE, ls=":", lw=1.2)
    ax.axvline(6.0, color=base_plt.SLATE, ls=":", lw=1.2)
    ax.set(xlabel=r"$\Lambda = \rho_a / \rho_0$", ylabel="Number of active heads", ylim=(1.2, 6.8), title=r"Pruning-splitting staircase ($H=6, K=2$)")
    ax.legend(fontsize=_leg_fs(-1.0), loc="lower right")

    # 2. H=3, K=2 spontaneous pruning (a_h(t) and E_g drop)
    ax = axes[1]
    t_inc = inc["t"]
    cols_h = [base_plt.NAVY, base_plt.AMBER, base_plt.CRIMSON]
    a_sorted_t = np.sort(np.abs(inc["trainable_a"]), axis=-1)
    for h, lbl in enumerate([r"$|a|_{(1)} \to 0$", r"$|a|_{(2)}$", r"$|a|_{(3)}$"]):
        m_a, s_a = a_sorted_t[:, :, h].mean(0), a_sorted_t[:, :, h].std(0)
        ax.plot(t_inc, m_a, color=cols_h[h], lw=2.2, label=lbl)
        ax.fill_between(t_inc, m_a - s_a, m_a + s_a, color=cols_h[h], alpha=0.16)
    ax.axhline(2.0 / 3.0, color=base_plt.SLATE, ls=":", lw=1.3, label=r"Fixed $a_h=2/3$")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(t_inc, inc["fixed_E_gen"].mean(0), "--", color="black", lw=1.6, label=r"$\mathcal{E}_g$ fixed")
    ax2.plot(t_inc, inc["trainable_E_gen"].mean(0), "-", color=base_plt.FOREST, lw=2.0, label=r"$\mathcal{E}_g$ trainable")
    ax2.set_ylabel(r"$\mathcal{E}_g(t)$", color=base_plt.FOREST)
    ax.set(xlabel=r"Time $t$", ylabel=r"Sorted $|a_h(t)|$", title=r"Spontaneous pruning ($H=3, K=2, \Lambda=1$)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", bbox_to_anchor=(0.99, 0.45), ncol=2, columnspacing=0.9, handlelength=1.6, fontsize=_leg_fs(-1.8))

    # 3. Large-m continuous 2nd-order mean-field pruning transition (H=16, K=2)
    ax = axes[2]
    lt = mf["lambda_tildes"]
    ax.errorbar(lt, mf["p_active"].mean(1), yerr=mf["p_active"].std(1), fmt="o", ms=5.8, color=base_plt.NAVY, capsize=3, label=r"ERM ($H=16, m=8$)")
    lt_grid = np.linspace(0.0, lt.max(), 300)
    ax.plot(lt_grid, np.minimum(1.0, np.sqrt(lt_grid)), "-", color=base_plt.CRIMSON, lw=2.3, label=r"Theory $p^\star(\tilde{\Lambda}) = \min(1, \sqrt{\tilde{\Lambda}})$")
    ax.axvline(1.0, color=base_plt.SLATE, ls=":", lw=1.2)
    ax.set(xlabel=r"Mean-field ratio $\tilde{\Lambda} = \tilde{\rho}_a / \tilde{\rho}_0$", ylabel=r"Active fraction $p_{\mathrm{act}}$", ylim=(0, 1.08), title=r"2nd-order mean-field transition ($m \to \infty$)")
    ax.legend(fontsize=_leg_fs(-1.0), loc="lower right")

    plt.tight_layout()
    _save_fig(fig, "fig23_pruning_splitting_staircase", fig_dir, show=show)


def plot_online_two_timescale(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figure 24: Coupled online ODEs vs finite-d SGD and winner-take-all acceleration with kappa_a."""
    set_plot_style()
    arr, cfg = load_experiment("ext_online_two_timescale", raw_dir)

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3))

    # 1. ODE vs finite-d SGD (H=2, K=2, kappa_a=1.0)
    ax = axes[0]
    ax.plot(arr["val_ode_tau"], arr["val_ode_a"][:, 0], color=base_plt.NAVY, lw=2.3, label=r"ODE $a(\tau)$")
    ax.plot(arr["val_sgd_tau"], arr["val_sgd_a"].mean((0, 2)), "--", color=base_plt.NAVY, lw=1.8, label=rf"SGD ($d={cfg['d']}$) $a(\tau)$")
    ax.plot(arr["val_ode_tau"], arr["val_ode_eg"], color=base_plt.CRIMSON, lw=2.3, label=r"ODE $\mathcal{E}_g(\tau)$")
    eg_m, eg_s = arr["val_sgd_eg"].mean(0), arr["val_sgd_eg"].std(0)
    ax.plot(arr["val_sgd_tau"], eg_m, "--", color=base_plt.CRIMSON, lw=1.8, label=r"SGD $\mathcal{E}_g(\tau)$")
    ax.fill_between(arr["val_sgd_tau"], eg_m - eg_s, eg_m + eg_s, color=base_plt.CRIMSON, alpha=0.18)
    ax.set(xlabel=r"Online time $\tau = \eta_w t$", ylabel="Observable", title=r"Online ODEs vs SGD ($\kappa_a = 1$)")
    ax.legend(fontsize=_leg_fs(-1.2))

    # 2 & 3. Winner-take-all pruning speed across kappa_a for (H=4, K=2, Lambda=1)
    kappas = arr["kappas"]
    cols_k = [base_plt.NAVY, base_plt.AMBER, base_plt.CRIMSON]
    for ka, col in zip(kappas, cols_k):
        k_tag = f"ka{str(float(ka)).replace('.', 'p')}"
        tau = arr[f"{k_tag}_tau"]
        a_s = np.sort(np.abs(arr[f"{k_tag}_a"]), axis=-1)
        a_gap = a_s[:, -1] - a_s[:, 0]
        axes[1].plot(tau, a_gap, color=col, lw=2.3, label=rf"$\kappa_a = {ka:g}$")
        axes[2].plot(tau, arr[f"{k_tag}_eg"], color=col, lw=2.3, label=rf"$\kappa_a = {ka:g}$")

    axes[1].set(xlabel=r"Online time $\tau$", ylabel=r"$|a|_{\max} - |a|_{\min}$", title=r"Winner-take-all symmetry breaking ($H=4, K=2$)")
    axes[1].legend(fontsize=_leg_fs(-0.8))
    axes[2].set_yscale("log")
    axes[2].set(xlabel=r"Online time $\tau$", ylabel=r"Generalization error $\mathcal{E}_g(\tau)$", title=r"Convergence speed vs $\kappa_a$")
    axes[2].legend(fontsize=_leg_fs(-0.8))

    plt.tight_layout()
    _save_fig(fig, "fig24_online_two_timescale", fig_dir, show=show)


def plot_rs_and_dmft_trainable_a(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figure 25: RS (alpha, Lambda) pruning phase diagram, ERM alpha-reversal, and trainable-a DMFT vs GD."""
    set_plot_style()
    pd, _ = load_experiment("rs_pruning_phase_diagram", raw_dir)
    erm_a, cfg_erm = load_experiment("erm_K2_H4_isotropic_trainA", raw_dir)
    dmft_a, cfg_dmft = load_experiment("dmft_vs_gd_K2_H2_trainA", raw_dir)

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3))

    # 1. RS phase diagram in (alpha, Lambda): f(m=1) - f(m=2)
    ax = axes[0]
    ax.grid(False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    alphas, lambdas = pd["alphas"], pd["lambdas"]
    df = pd["df_prune_minus_split"]
    vmax = float(np.nanmax(np.abs(df)))
    im = ax.pcolormesh(alphas, lambdas, df, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="gouraud", rasterized=True)
    ax.contour(alphas, lambdas, df, levels=[0.0], colors="black", linewidths=2.3)
    ax.axhline(2.0, color="black", ls=":", lw=1.3, label=r"$\Lambda^\star = 2$ ($\alpha\to\infty$)")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"$f_{\mathrm{pruned}} - f_{\mathrm{split}}$")
    ax.text(11.6, 0.42, "Pruned\n($m_{\\mathrm{act}}=1$)", color="white", fontsize=_leg_fs(-0.4), fontweight="bold", ha="center")
    ax.text(3.2, 2.25, "Split ($m_{\\mathrm{act}}=2$)", color="white", fontsize=_leg_fs(-0.4), fontweight="bold", ha="center")
    ax.set(xlabel=r"$\alpha = N/d$", ylabel=r"$\Lambda = \rho_a / \rho_0$", title=r"RS pruning phase diagram ($K=2, H=4$)")
    ax.legend(
        loc="upper right", fontsize=_leg_fs(-1.0),
        frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.94,
    )

    # 2. Finite-d ERM alpha-reversal at Lambda = 1.0 (H=4, K=2)
    ax = axes[1]
    a_erm = erm_a["alphas"]
    a_s = erm_a["a_sorted"]
    a_top = a_s[:, :, 2:].mean(axis=-1)
    a_bot = a_s[:, :, :2].mean(axis=-1)
    ax.errorbar(a_erm, a_top.mean(1), yerr=a_top.std(1), fmt="o-", color=base_plt.NAVY, capsize=3, label=r"Active pair $|a|_{(3,4)}$")
    ax.errorbar(a_erm, a_bot.mean(1), yerr=a_bot.std(1), fmt="s-", color=base_plt.CRIMSON, capsize=3, label=r"Pruned pair $|a|_{(1,2)}$")
    idx_lam1 = int(np.argmin(np.abs(lambdas - 1.0)))
    df_lam1 = df[idx_lam1]
    cross = np.where(np.diff(np.sign(df_lam1)))[0]
    if len(cross) > 0:
        i0 = cross[0]
        a_cross = alphas[i0] - df_lam1[i0] * (alphas[i0 + 1] - alphas[i0]) / (df_lam1[i0 + 1] - df_lam1[i0])
        ax.axvline(a_cross, color=base_plt.FOREST, ls="--", lw=1.8, label=rf"RS $\alpha_{{\mathrm{{prune}}}}(1) \approx {a_cross:.1f}$")
    ax.set(xlabel=r"$\alpha = N/d$", ylabel=r"Sorted output weights $|a_h|$", title=rf"Data-induced pruning ($\Lambda=1$, ERM $d={cfg_erm['d']}$)")
    ax.legend(fontsize=_leg_fs(-1.0))

    # 3. Trainable-a DMFT vs GD validation (K=2, H=2, alpha=6.0)
    ax = axes[2]
    t = dmft_a["t"]
    d = cfg_dmft["d"]

    ax.plot(t, dmft_a["dmft_a_t"], color=base_plt.NAVY, lw=2.3, label=r"DMFT $a(t)$")
    if "dmft_a_t_seeds" in dmft_a and dmft_a["dmft_a_t_seeds"].shape[0] > 1:
        n_mc = dmft_a["dmft_a_t_seeds"].shape[0]
        sem_a = dmft_a["dmft_a_t_seeds"].std(axis=0, ddof=1) / np.sqrt(n_mc)
        ax.fill_between(t, dmft_a["dmft_a_t"] - sem_a, dmft_a["dmft_a_t"] + sem_a, color=base_plt.NAVY, alpha=0.14)
    gd_a_m, gd_a_s = dmft_a["gd_a_t"].mean((0, 2)), dmft_a["gd_a_t"].std((0, 2))
    ax.plot(t, gd_a_m, "--", color=base_plt.NAVY, lw=1.8, label=rf"GD ($d={d}$) $a(t)$")
    ax.fill_between(t, gd_a_m - gd_a_s, gd_a_m + gd_a_s, color=base_plt.NAVY, alpha=0.18)

    ax.plot(t, dmft_a["dmft_m_spec"], color=base_plt.CRIMSON, lw=2.3, label=r"DMFT $m_{\mathrm{spec}}(t)$")
    if "dmft_m_spec_seeds" in dmft_a and dmft_a["dmft_m_spec_seeds"].shape[0] > 1:
        n_mc = dmft_a["dmft_m_spec_seeds"].shape[0]
        sem_m = dmft_a["dmft_m_spec_seeds"].std(axis=0, ddof=1) / np.sqrt(n_mc)
        ax.fill_between(t, dmft_a["dmft_m_spec"] - sem_m, dmft_a["dmft_m_spec"] + sem_m, color=base_plt.CRIMSON, alpha=0.14)
    gd_ms_m, gd_ms_s = dmft_a["gd_m_spec"].mean(0), dmft_a["gd_m_spec"].std(0)
    ax.plot(t, gd_ms_m, "--", color=base_plt.CRIMSON, lw=1.8, label=r"GD $m_{\mathrm{spec}}(t)$")
    ax.fill_between(t, gd_ms_m - gd_ms_s, gd_ms_m + gd_ms_s, color=base_plt.CRIMSON, alpha=0.18)

    ax.set(xlabel=r"Time $t$", ylabel="Order parameters", title=rf"Trainable-$a$ DMFT vs GD ($\alpha={cfg_dmft['alpha']:g}$)")
    ax.legend(fontsize=_leg_fs(-1.0))

    plt.tight_layout()
    _save_fig(fig, "fig25_rs_and_dmft_trainable_a", fig_dir, show=show)


def generate_blog_thumbnails(
    raw_dir: str | Path = "results/raw",
    out_dir: str | Path = "results/figures/thumbnails",
) -> None:
    """Generate 5 clean 16:10 single-panel SVG thumbnails for the Quarto blog listing."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    set_plot_style("web")
    figsize = (5.6, 3.5)

    try:
        # 1. Part I — 2D RS static phase diagram (alpha, beta)
        arr2d, _ = load_experiment("rs_phase_diagram_2d", raw_dir)
        A_g, B_g = np.meshgrid(arr2d["alphas"], arr2d["betas"])
        fav = arr2d["spec_f_erm"] <= arr2d["sym_f_erm"] + 1e-5
        eps_eq = np.where(fav, arr2d["spec_eps"], 0.0)
        Sm_eq = np.where(fav, arr2d["spec_S_m"], 0.0)

        fig, ax = plt.subplots(figsize=figsize)
        ax.grid(False)
        ax.set_facecolor("#D5DCE6")
        ax.contourf(A_g, B_g, Sm_eq, levels=[0.015, float(Sm_eq.max()) + 1.0], colors=["#F4B942"])
        ax.contourf(A_g, B_g, eps_eq, levels=[0.02, float(eps_eq.max()) + 1.0], colors=[base_plt.NAVY])
        ax.text(2.6, 2.7, "Specialized", color="white", fontsize=12, fontweight="bold", ha="center")
        ax.text(0.88, 1.05, "Sym.", color="#334155", fontsize=9.5, fontweight="semibold", ha="center")
        ax.set(xlabel=r"$\alpha = N/d$", ylabel=r"$\beta$ (softmax)", xlim=(0.5, 4.5))
        plt.tight_layout()
        fig.savefig(out / "thumb_01_statics.svg", bbox_inches="tight", transparent=True)
        plt.close(fig)

        # 2. Part II — DMFT alpha-sweep fan (critical slowing down vs takeoff)
        arr_sw, cfg_sw = load_experiment("dmft_alpha_sweep", raw_dir)
        alphas_sw = arr_sw["alphas"]
        eps0_sw = float(cfg_sw["eps0"])
        cols_sw = plt.cm.viridis(np.linspace(0.08, 0.92, len(alphas_sw)))

        fig, ax = plt.subplots(figsize=figsize)
        for i, col in enumerate(cols_sw):
            t_i = arr_sw[f"a{i}_t"]
            ratio_i = np.maximum(np.abs(arr_sw[f"a{i}_eps"]), 1e-12) / eps0_sw
            ax.plot(t_i, np.log(ratio_i), color=col, lw=2.0)
        ax.axhline(0.0, color="#64748B", ls=":", lw=1.1)
        ax.set(
            xlabel=r"Time $t$",
            ylabel=r"$\ln(|\epsilon(t)|/\epsilon_0)$",
            title=r"DMFT critical slowing down ($\alpha \in [0.6, 10]$)",
        )
        plt.tight_layout()
        fig.savefig(out / "thumb_02_dmft.svg", bbox_inches="tight", transparent=True)
        plt.close(fig)

        # 3. Part III — S_3 cubic Landau potential f(q1, q2)
        q = np.linspace(-0.35, 1.25, 220)
        Q1, Q2 = np.meshgrid(q, q)
        r_val, c3_val, u_val = 0.22, 1.0, 0.75
        F = 0.5 * r_val * (Q1**2 + Q2**2) - 0.25 * c3_val * Q1 * (Q1**2 + 3.0 * Q2**2) + 0.25 * u_val * (Q1**2 + Q2**2) ** 2
        fig, ax = plt.subplots(figsize=figsize)
        ax.grid(False)
        levels = np.linspace(float(F.min()), float(np.percentile(F, 82)), 18)
        ax.contourf(Q1, Q2, F, levels=levels, cmap="viridis_r", alpha=0.88)
        ax.contour(Q1, Q2, F, levels=levels, colors="white", linewidths=0.7, alpha=0.55)
        ax.plot([0, 1.1], [0, 1.1], "--", color="white", lw=1.2, alpha=0.85)
        ax.plot([0, 1.15], [0, 0], ":", color="#FDE68A", lw=1.3, alpha=0.9)
        ax.set(xlabel=r"$q_1$ ($S_1 \times S_2$ axis)", ylabel=r"$q_2$", title=r"$S_3$ cubic Landau landscape")
        plt.tight_layout()
        fig.savefig(out / "thumb_03_sk_complexity.svg", bbox_inches="tight", transparent=True)
        plt.close(fig)

        # 4. Part IV — Geometric frustration trajectories (H=3, K=2)
        inc, _ = load_experiment("ext_incommensurable_H3_K2", raw_dir)
        cols_h = [base_plt.NAVY, base_plt.AMBER, base_plt.CRIMSON]
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot([0, 1.25], [0, 1.25], "--", color="#CBD5E1", lw=1.2)
        ax.scatter([1, 0], [0, 1], s=70, facecolors="white", edgecolors=[base_plt.NAVY, base_plt.AMBER], linewidths=2.0, zorder=5)
        for h in range(3):
            ov = inc["fixed_overlaps"][0, :, h, :]
            ax.plot(ov[:, 0], ov[:, 1], color=cols_h[h], lw=2.3)
        if "fp_mu_par" in inc:
            mp, mq, ms = float(inc["fp_mu_par"]), float(inc["fp_mu_perp"]), float(inc["fp_mu_s"])
            ax.scatter([mp, mq, ms], [mq, mp, ms], marker="*", s=130, color="#111827", zorder=7)
        ax.set(xlabel=r"Overlap with $w_1^\star$", ylabel=r"Overlap with $w_2^\star$", title=r"Geometric frustration ($H=3, K=2$)")
        plt.tight_layout()
        fig.savefig(out / "thumb_04_overparam.svg", bbox_inches="tight", transparent=True)
        plt.close(fig)

        # 5. Part V — RS pruning phase diagram in (alpha, Lambda)
        pd_a, _ = load_experiment("rs_pruning_phase_diagram", raw_dir)
        df = pd_a["df_prune_minus_split"]
        vmax = float(np.nanmax(np.abs(df)))
        fig, ax = plt.subplots(figsize=figsize)
        ax.grid(False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
        ax.pcolormesh(pd_a["alphas"], pd_a["lambdas"], df, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="gouraud", rasterized=True)
        ax.contour(pd_a["alphas"], pd_a["lambdas"], df, levels=[0.0], colors="black", linewidths=2.3)
        ax.axhline(2.0, color="black", ls=":", lw=1.2)
        ax.text(10.8, 0.55, "Pruned", color="white", fontsize=11, fontweight="bold", ha="center")
        ax.text(4.0, 2.22, "Split", color="white", fontsize=11, fontweight="bold", ha="center")
        ax.set(xlabel=r"$\alpha = N/d$", ylabel=r"$\Lambda = \rho_a / \rho_0$", title=r"RS pruning phase diagram")
        plt.tight_layout()
        fig.savefig(out / "thumb_05_pruning.svg", bbox_inches="tight", transparent=True)
        plt.close(fig)

        print(f"[thumbnails] generated 5 SVG thumbnails in {out}")
    finally:
        set_plot_style("pdf")


def generate_all_multihead_figures(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = False,
    themes: tuple[str, ...] = ("pdf", "web"),
) -> None:
    """Regenerate all 10 multi-head figures (fig16-fig25) in .pdf and .svg."""
    try:
        for theme in themes:
            set_plot_style(theme)
            plot_rs_sk_phase_diagram(raw_dir, fig_dir, show=show)
            plot_tricritical_and_partial_k3(raw_dir, fig_dir, show=show)
            plot_dmft_k3_collapse_and_dissection(raw_dir, fig_dir, show=show)
            plot_rs_overparam_meanfield(raw_dir, fig_dir, show=show)
            plot_erm_overparam_and_meanfield(raw_dir, fig_dir, show=show)
            plot_dmft_3modes_k2_h4(raw_dir, fig_dir, show=show)
            plot_frustration_and_cascade(raw_dir, fig_dir, show=show)
            plot_pruning_splitting_staircase(raw_dir, fig_dir, show=show)
            plot_online_two_timescale(raw_dir, fig_dir, show=show)
            plot_rs_and_dmft_trainable_a(raw_dir, fig_dir, show=show)
        generate_blog_thumbnails(raw_dir, fig_dir)
    finally:
        set_plot_style("pdf")