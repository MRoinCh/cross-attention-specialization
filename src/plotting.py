"""Unified Matplotlib plotting routines for all paper (.pdf) and blog (.svg) figures.

This module never runs simulations: it reads saved outputs from `results/raw/`
and writes publication-ready figures to `results/figures/`.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from src.utils import load_experiment

# Active theme state ("pdf" for LaTeX report, "web" for Quarto / Distill blog)
_ACTIVE_THEME = "pdf"

THEMES: dict[str, dict[str, object]] = {
    "pdf": {
        "colors": {
            "NAVY": "#194178",     # Matches LaTeX accent RGB(25, 65, 120)
            "CRIMSON": "#C0392B",
            "FOREST": "#2E7D32",
            "AMBER": "#D97706",
            "SLATE": "#64748B",
        },
        "rc": {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "stix",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "center",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#000000",
            "axes.linewidth": 0.8,
            "axes.labelcolor": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "legend.edgecolor": "#E2E8F0",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "-",
            "lines.linewidth": 2.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 200,
            "svg.fonttype": "path",
        },
    },
    "web": {
        "colors": {
            "NAVY": "#0E6391",     # Matches --accent-dark in site-perso/styles.css
            "CRIMSON": "#C83E37",
            "FOREST": "#1F8A70",
            "AMBER": "#D97706",
            "SLATE": "#57606A",
        },
        "rc": {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "stixsans",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlecolor": "#111827",
            "axes.titlepad": 10.0,
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.labelcolor": "#57606A",
            "xtick.color": "#57606A",
            "ytick.color": "#57606A",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "legend.labelcolor": "#24292F",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.alpha": 0.85,
            "grid.linewidth": 0.7,
            "grid.linestyle": "-",
            "lines.linewidth": 2.2,
            "figure.facecolor": "none",
            "axes.facecolor": "none",
            "savefig.dpi": 200,
            "svg.fonttype": "path",  # Renders STIX math identically on all browsers
        },
    },
}

# Module-level palette updated dynamically by set_plot_style()
NAVY = "#194178"
CRIMSON = "#C0392B"
FOREST = "#2E7D32"
AMBER = "#D97706"
SLATE = "#64748B"


def set_plot_style(theme: str | None = None) -> None:
    """Apply a consistent academic ('pdf') or Distill-inspired ('web') Matplotlib style."""
    global _ACTIVE_THEME, NAVY, CRIMSON, FOREST, AMBER, SLATE

    if theme is not None:
        if theme not in THEMES:
            raise ValueError(f"Unknown theme '{theme}'. Expected one of {list(THEMES)}.")
        _ACTIVE_THEME = theme

    spec = THEMES[_ACTIVE_THEME]
    colors = spec["colors"]
    assert isinstance(colors, dict)
    NAVY = colors["NAVY"]
    CRIMSON = colors["CRIMSON"]
    FOREST = colors["FOREST"]
    AMBER = colors["AMBER"]
    SLATE = colors["SLATE"]

    plt.rcdefaults()
    plt.rcParams.update(spec["rc"])


def _save_fig(
    fig: plt.Figure,
    fig_name: str,
    fig_dir: str | Path,
    show: bool = True,
    theme: str | None = None,
) -> None:
    active = _ACTIVE_THEME if theme is None else theme
    out_dir = Path(fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if active == "pdf":
        fig.savefig(out_dir / f"{fig_name}.pdf", bbox_inches="tight", transparent=False)
        print(f"[figure:pdf] saved {fig_name}.pdf")
    elif active == "web":
        fig.savefig(out_dir / f"{fig_name}.svg", bbox_inches="tight", transparent=True)
        print(f"[figure:web] saved {fig_name}.svg")
    else:
        raise ValueError(f"Unknown theme '{active}'.")

    if show:
        plt.show()
    else:
        plt.close(fig)


# ==============================================================================
# Phase 1: Online dynamics (Figures 1 & 2)
# ==============================================================================

def plot_online_trajectories(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figure 1: Multi-seed isotropic online SGD ensemble vs closed ODEs."""
    set_plot_style()
    arr, cfg = load_experiment("online_trajectory", raw_dir)
    t = arr["t"]
    d, n_seeds = cfg["d"], cfg["n_seeds"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # 1. Permutation-invariant overlaps m_s(t) and |eps(t)|
    ax = axes[0]
    for key_all, key_ode, col, label in [
        ("m_s_all", "m_s_ode", NAVY, r"$m_s(t)$"),
        ("eps_all", "eps_ode", CRIMSON, r"$|\epsilon(t)|$"),
    ]:
        mean, std = arr[key_all].mean(axis=0), arr[key_all].std(axis=0)
        for s in range(min(2, arr[key_all].shape[0])):
            ax.plot(t, arr[key_all][s], color=col, alpha=0.22, lw=1.0)
        ax.plot(t, mean, color=col, lw=2.2, label=rf"PyTorch mean ({n_seeds} seeds) {label}")
        ax.fill_between(t, mean - std, mean + std, color=col, alpha=0.16)
        ax.plot(t, arr[key_ode], color=col, ls="--", lw=2.0, label=rf"ODE {label}")
    ax.set(xlabel=r"Time $t = \mu / d$", ylabel="Order parameters", title=rf"Online specialization ($d={d}$, isotropic init)")
    ax.legend(fontsize=8.0)

    # 2. Generalization error E_g(t)
    ax = axes[1]
    mean_eg, std_eg = arr["E_g_all"].mean(axis=0), arr["E_g_all"].std(axis=0)
    for s in range(min(2, arr["E_g_all"].shape[0])):
        ax.plot(t, arr["E_g_all"][s], color="#334155", alpha=0.22, lw=1.0, label="Single seeds" if s == 0 else None)
    ax.plot(t, mean_eg, color="#1E293B", lw=2.2, label=rf"PyTorch mean ({n_seeds} seeds)")
    ax.fill_between(t, mean_eg - std_eg, mean_eg + std_eg, color="#1E293B", alpha=0.15)
    ax.plot(t, arr["E_g_ode"], color=CRIMSON, ls="--", lw=2.2, label="ODE theory")
    ax.set(xlabel=r"Time $t = \mu / d$", ylabel=r"Generalization error $\mathcal{E}_g(t)$", title="Generalization curve and metastable plateau")
    ax.legend(fontsize=8.0)

    plt.tight_layout()
    _save_fig(fig, "fig01_online_trajectories", fig_dir, show=show)


def plot_escape_scaling(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figure 2: Logarithmic escape-time scaling with WLS error propagation."""
    set_plot_style()
    arr, cfg = load_experiment("online_escape_scaling", raw_dir)

    d_list = arr["d_list"]
    log_d = np.log(d_list.astype(np.float64))
    means = arr["mean_tau"]
    sems = arr["sem_tau"]
    slope_th = cfg["slope_theory"]

    # Weighted least squares (exact propagation of sem_tau)
    w = 1.0 / (sems ** 2)
    W = np.sum(w)
    x_bar = np.sum(w * log_d) / W
    y_bar = np.sum(w * means) / W
    S_xx = np.sum(w * (log_d - x_bar) ** 2)
    slope_wls = float(np.sum(w * (log_d - x_bar) * (means - y_bar)) / S_xx)
    intercept_wls = float(y_bar - slope_wls * x_bar)
    slope_err = float(1.0 / math.sqrt(S_xx))
    chi2_red = float(np.sum(w * (means - (slope_wls * log_d + intercept_wls)) ** 2) / max(len(d_list) - 2, 1))
    print(f"[WLS Fig. 2] slope = {slope_wls:.3f} +/- {slope_err:.3f} (chi2/dof = {chi2_red:.2f}) | theory = {slope_th:.3f}")

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.errorbar(
        log_d, means, yerr=sems, fmt="o", color=NAVY, capsize=4, lw=1.8,
        label=rf"PyTorch ({cfg['n_seeds']} seeds, $\eta={cfg['eta']:g}$)",
    )
    x_grid = np.linspace(log_d.min() - 0.12, log_d.max() + 0.12, 100)
    y_fit = slope_wls * x_grid + intercept_wls
    # 1-sigma confidence band of the linear fit
    y_std = np.sqrt(1.0 / W + ((x_grid - x_bar) ** 2) / S_xx)
    ax.plot(x_grid, y_fit, "--", color=AMBER, lw=2.0, label=rf"WLS fit: slope = ${slope_wls:.2f} \pm {slope_err:.2f}$")
    ax.fill_between(x_grid, y_fit - y_std, y_fit + y_std, color=AMBER, alpha=0.16)

    c_th = y_bar - slope_th * x_bar
    ax.plot(x_grid, slope_th * x_grid + c_th, ":", color=CRIMSON, lw=2.3, label=rf"Gradient-flow theory $1/(2\gamma)$ = {slope_th:.2f}")

    ax.set_xticks(log_d)
    ax.set_xticklabels([str(int(d)) for d in d_list])
    ax.set(
        xlabel=r"Dimension $d$ ($\ln d$ scale)",
        ylabel=r"Mean escape time $\langle \tau_{\mathrm{esc}} \rangle$",
        title=r"Logarithmic escape-time scaling $\langle \tau_{\mathrm{esc}} \rangle \approx \frac{\ln d}{2\gamma} + \mathrm{cst}$",
    )
    ax.legend()

    plt.tight_layout()
    _save_fig(fig, "fig02_escape_scaling", fig_dir, show=show)


# ==============================================================================
# Phase 2: Static RS theory and finite-d ERM validation (Figures 3-7)
# ==============================================================================

def plot_rs_phase_diagram_1d(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figure 3: 1D RS phase diagram (overlaps, free-energy difference, generalization error)."""
    set_plot_style()
    arr, _ = load_experiment("rs_phase_diagram_1d", raw_dir)
    alphas = arr["alphas"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.1))

    axes[0].plot(alphas, arr["spec_eps"], "o-", ms=4, color=NAVY, label=r"$\epsilon$ (specialized)")
    axes[0].plot(alphas, arr["spec_m_s"], "s--", ms=4, color=AMBER, label=r"$m_s$ (specialized)")
    axes[0].plot(alphas, arr["sym_m_s"], ":", lw=2.2, color=FOREST, label=r"$m_s$ (symmetric)")
    axes[0].set(xlabel=r"$\alpha = N/d$", ylabel="Overlaps", title="Order parameters")
    axes[0].legend()

    axes[1].plot(alphas, arr["spec_f_erm"] - arr["sym_f_erm"], "o-", ms=4, color=NAVY)
    axes[1].axhline(0.0, color="k", ls="--", lw=0.9)
    axes[1].set(xlabel=r"$\alpha = N/d$", ylabel=r"$f_{\mathrm{spec}} - f_{\mathrm{sym}}$", title="Free-energy difference")

    axes[2].plot(alphas, arr["sym_E_g"], "--", color=NAVY, label="Symmetric branch")
    axes[2].plot(alphas, arr["spec_E_g"], "o-", ms=4, color=AMBER, label="Specialized branch")
    axes[2].set(xlabel=r"$\alpha = N/d$", ylabel=r"$\mathcal{E}_g$", title="Generalization error")
    axes[2].legend()

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([0.2, 0.5, 1, 2, 4, 8, 12])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlim(0.18, 13.0)

    plt.tight_layout()
    _save_fig(fig, "fig03_rs_phase_diagram_1d", fig_dir, show=show)


def plot_erm_validation(
    informed: bool = False,
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figures 4 & 5: Cross-validation of RS predictions against finite-d ERM (L-BFGS)."""
    set_plot_style()
    exp_name = "erm_validation_informed" if informed else "erm_validation_isotropic"
    fig_name = "fig05_erm_validation_informed" if informed else "fig04_erm_validation_isotropic"
    arr, cfg = load_experiment(exp_name, raw_dir)

    a_rs = arr["alphas_rs"]
    a_emp = arr["alphas_emp"]
    d = cfg["d"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    if "emp_spec_eps_all" in arr:
        rng_j = np.random.default_rng(0)
        for i_a, a_val in enumerate(a_emp):
            n_s = arr["emp_spec_eps_all"].shape[1]
            jitter = rng_j.uniform(-0.14, 0.14, size=n_s)
            axes[0].scatter(a_val + jitter, arr["emp_spec_eps_all"][i_a], color=NAVY, alpha=0.55, s=24, edgecolors="white", linewidths=0.4, zorder=3)
            axes[1].scatter(a_val + jitter, arr["emp_spec_f_erm_all"][i_a], color=NAVY, alpha=0.55, s=24, edgecolors="white", linewidths=0.4, zorder=3)
            axes[2].scatter(a_val + jitter, arr["emp_spec_E_g_all"][i_a], color=AMBER, alpha=0.55, s=24, edgecolors="white", linewidths=0.4, zorder=3)

    def _med_iqr(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q25, q50, q75 = np.percentile(mat, [25, 50, 75], axis=1)
        return q50, np.vstack([q50 - q25, q75 - q50])
    
    # 1. Overlaps
    ax = axes[0]
    ax.plot(a_rs, arr["rs_spec_eps"], "-", color=NAVY, label=r"RS $\epsilon$")
    ax.plot(a_rs, arr["rs_spec_m_s"], "-", color=AMBER, label=r"RS $m_s$ (spec.)")
    ax.plot(a_rs, arr["rs_sym_m_s"], ":", color=FOREST, label=r"RS $m_s$ (sym.)")
    med_eps, iqr_eps = _med_iqr(arr["emp_spec_eps_all"])
    ax.errorbar(a_emp, med_eps, yerr=iqr_eps, fmt="o", ms=5.5, color=NAVY, capsize=3, zorder=4, label=rf"ERM $d={d}$ $\epsilon$ (median $\pm$ IQR)")
    med_ms, iqr_ms = _med_iqr(arr["emp_spec_m_s_all"])
    ax.errorbar(a_emp, med_ms, yerr=iqr_ms, fmt="o", ms=5.5, color=AMBER, capsize=3, zorder=4, label=rf"ERM $d={d}$ $m_s$ (median $\pm$ IQR)")
    ax.errorbar(a_emp, arr["emp_sym_m_s_mean"], yerr=arr["emp_sym_m_s_std"], fmt="^", ms=5, color=FOREST)
    ax.set(xlabel=r"$\alpha = N/d$", ylabel="Overlaps", title="Order parameters")
    ax.legend(fontsize=8.0)

    # 2. Free energy / training loss
    ax = axes[1]
    ax.plot(a_rs, arr["rs_spec_f_erm"], "-", color=NAVY, label="RS (spec.)")
    ax.plot(a_rs, arr["rs_sym_f_erm"], "--", color=FOREST, label="RS (sym.)")
    med_f, iqr_f = _med_iqr(arr["emp_spec_f_erm_all"])
    ax.errorbar(a_emp, med_f, yerr=iqr_f, fmt="o", ms=5.5, color=NAVY, capsize=3, zorder=4, label=rf"ERM $d={d}$ (spec., median $\pm$ IQR)")
    ax.errorbar(a_emp, arr["emp_sym_f_erm_mean"], yerr=arr["emp_sym_f_erm_std"], fmt="^", ms=5, color=FOREST, label=rf"ERM $d={d}$ (sym.)")
    ax.set(xlabel=r"$\alpha = N/d$", ylabel=r"$f_{\mathrm{ERM}} = \min \mathcal{H}/d$", title="Free energy / Training loss")
    ax.legend(fontsize=8.0)

    # 3. Generalization error
    ax = axes[2]
    ax.plot(a_rs, arr["rs_spec_E_g"], "-", color=AMBER, label="RS (spec.)")
    ax.plot(a_rs, arr["rs_sym_E_g"], "--", color=NAVY, label="RS (sym.)")
    med_e_g, iqr_e_g = _med_iqr(arr["emp_spec_E_g_all"])
    ax.errorbar(a_emp, med_e_g, yerr=iqr_e_g, fmt="o", ms=5.5, color=AMBER, capsize=3, zorder=4, label=rf"ERM $d={d}$ (spec. median $\pm$ IQR)")
    ax.errorbar(a_emp, arr["emp_sym_E_g_mean"], yerr=arr["emp_sym_E_g_std"], fmt="^", ms=5, color=NAVY, label=rf"ERM $d={d}$ (sym.)")
    ax.set(xlabel=r"$\alpha = N/d$", ylabel=r"$\mathcal{E}_g$", title="Generalization error")
    ax.legend(fontsize=8.0)

    plt.tight_layout()
    _save_fig(fig, fig_name, fig_dir, show=show)


def plot_rs_phase_diagram_2d(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    eps_thresh: float = 0.02,
    Sm_thresh: float = 0.015,
    show: bool = True,
) -> None:
    """Figure 6: 2D static RS phase diagram in the (alpha, beta) plane."""
    set_plot_style()
    arr, _ = load_experiment("rs_phase_diagram_2d", raw_dir)
    alphas, betas = arr["alphas"], arr["betas"]

    is_global_free = arr["spec_f_erm"] <= arr["sym_f_erm"] + 1e-5
    eps_eq = np.where(is_global_free, arr["spec_eps"], 0.0)
    Sm_eq = np.where(is_global_free, arr["spec_S_m"], 0.0)

    phase = np.zeros_like(eps_eq, dtype=int)
    phase[(Sm_eq > Sm_thresh) & (eps_eq <= eps_thresh)] = 1
    phase[eps_eq > eps_thresh] = 2

    A_grid, B_grid = np.meshgrid(alphas, betas)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))

    # Heatmaps need all four spines visible and no grid overlay
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.grid(False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)

    ax = axes[0, 0]
    im1 = ax.pcolormesh(A_grid, B_grid, eps_eq, shading="nearest", cmap="inferno", vmin=0.0, vmax=0.5, rasterized=True)
    ax.contour(A_grid, B_grid, eps_eq, levels=[eps_thresh, 0.15, 0.30, 0.40], colors="white", linewidths=1.0, alpha=0.85)
    ax.set(xlabel=r"$\alpha = N/d$", ylabel=r"$\beta$ (softmax)", title=r"Equilibrium specialization $\epsilon(\alpha, \beta)$")
    plt.colorbar(im1, ax=ax, label=r"$\epsilon$")

    ax = axes[0, 1]
    im2 = ax.pcolormesh(A_grid, B_grid, Sm_eq, shading="nearest", cmap="viridis", rasterized=True)
    ax.contour(A_grid, B_grid, eps_eq, levels=[eps_thresh], colors="white", linestyles="--", linewidths=1.4)
    ax.set(xlabel=r"$\alpha = N/d$", ylabel=r"$\beta$ (softmax)", title=r"Noise decorrelation $S_-(\alpha, \beta)$")
    plt.colorbar(im2, ax=ax, label=r"$S_-$")
    axes[0, 1].set_xlim(0.5, 4.5)

    ax = axes[1, 0]
    cmap_phase = ListedColormap(["#D5DCE6", "#F4B942", NAVY])
    im3 = ax.pcolormesh(A_grid, B_grid, phase, shading="nearest", cmap=cmap_phase, vmin=-0.5, vmax=2.5, rasterized=True)
    cbar = plt.colorbar(im3, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["Symmetric", "Decorrelated\n($S_- > 0$)", "Specialized\n($\\epsilon > 0$)"])
    ax.set(xlabel=r"$\alpha = N/d$", ylabel=r"$\beta$ (softmax)", title="Static phase diagram (RS)")
    axes[1, 0].set_xlim(0.5, 4.5)

    ax = axes[1, 1]
    idx_slices = np.linspace(0, len(betas) - 1, min(5, len(betas)), dtype=int)
    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(idx_slices)))
    for col, idx in zip(colors, idx_slices):
        ax.plot(alphas, eps_eq[idx], "o-", color=col, lw=2.0, ms=4, label=rf"$\beta = {betas[idx]:g}$")
    ax.set(xlabel=r"$\alpha = N/d$", ylabel=r"$\epsilon(\alpha)$", title="Transition slices (continuous 2nd-order)")
    ax.legend()

    plt.tight_layout()
    _save_fig(fig, "fig06_rs_phase_diagram_2d", fig_dir, show=show)


def plot_rs_L_study(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figure 7: Effect of sequence length L on the static RS phase transition."""
    set_plot_style()
    arr, _ = load_experiment("rs_L_study", raw_dir)
    alphas = arr["alphas"]
    Ls = arr["Ls"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    colors = plt.cm.viridis(np.linspace(0.12, 0.88, len(Ls)))

    for col, L_val in zip(colors, Ls):
        L_int = int(L_val)
        free_fav = arr[f"L{L_int}_spec_f_erm"] <= arr[f"L{L_int}_sym_f_erm"] + 1e-5
        eps = np.where(free_fav, arr[f"L{L_int}_spec_eps"], 0.0)
        Sm = np.where(free_fav, arr[f"L{L_int}_spec_S_m"], 0.0)
        lbl = rf"$L = {L_int}$" + (" (committee)" if L_int == 2 else "")

        axes[0].plot(alphas, eps, "o-", color=col, ms=4, label=lbl)
        axes[1].plot(alphas, Sm, "o-", color=col, ms=4, label=lbl)
        axes[2].plot(alphas, arr[f"L{L_int}_spec_E_g"], "o-", color=col, ms=4, label=lbl)
        axes[2].plot(alphas, arr[f"L{L_int}_sym_E_g"], "--", color=col, lw=1.3, alpha=0.55)

    axes[0].set(xlabel=r"$\alpha = N/d$", ylabel=r"$\epsilon$", title=r"Specialization vs $L$")
    axes[1].set(xlabel=r"$\alpha = N/d$", ylabel=r"$S_-$", title=r"Noise decorrelation vs $L$")
    axes[2].set(xlabel=r"$\alpha = N/d$", ylabel=r"$\mathcal{E}_g$", title="Generalization (solid: spec., dashed: sym.)")
    for ax in axes:
        ax.legend()

    plt.tight_layout()
    _save_fig(fig, "fig07_rs_L_study", fig_dir, show=show)


# ==============================================================================
# Phase 4: DMFT validation, two-time kernels, alpha_dyn, hyperparams & noise
# ==============================================================================

def plot_dmft_vs_gd(
    alpha: float,
    fig_index: int,
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figures 8, 9, 10: DMFT trajectories vs finite-d full-batch GD."""
    set_plot_style()
    arr, cfg = load_experiment(f"dmft_vs_gd_alpha_{alpha:.1f}", raw_dir)
    t = arr["t"]
    d = cfg["d"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    ax = axes[0]
    for dmft_k, gd_k, label, col in [
        ("dmft_m_s", "gd_m_s", r"$m_s(t)$", NAVY),
        ("dmft_eps", "gd_eps", r"$\epsilon(t)$", CRIMSON),
    ]:
        mean_gd, std_gd = arr[gd_k].mean(axis=0), arr[gd_k].std(axis=0)
        ax.plot(t, arr[dmft_k], color=col, lw=2.2, label=f"DMFT {label}")
        ax.plot(t, mean_gd, color=col, ls="--", lw=1.6, label=rf"GD ($d={d}$) {label}")
        ax.fill_between(t, mean_gd - std_gd, mean_gd + std_gd, color=col, alpha=0.18)
    ax.set(xlabel=r"Time $t$", ylabel="Overlaps", title=rf"Specialization ($\alpha = {alpha:g}$)")
    ax.legend()

    ax = axes[1]
    for dmft_k, gd_k, label, col in [
        ("dmft_E_gen", "gd_E_gen", r"$\mathcal{E}_g(t)$", NAVY),
        ("dmft_E_train", "gd_E_train", r"$\mathcal{E}_{\mathrm{train}}(t)$", FOREST),
    ]:
        mean_gd, std_gd = arr[gd_k].mean(axis=0), arr[gd_k].std(axis=0)
        ax.plot(t, arr[dmft_k], color=col, lw=2.2, label=f"DMFT {label}")
        ax.plot(t, mean_gd, color=col, ls="--", lw=1.6, label=f"GD {label}")
        ax.fill_between(t, mean_gd - std_gd, mean_gd + std_gd, color=col, alpha=0.18)
    ax.set(xlabel=r"Time $t$", ylabel="Loss", title="Generalization vs Training loss")
    ax.legend()

    ax = axes[2]
    for dmft_arr, gd_k, label, col in [
        (np.diag(arr["dmft_C_p"]), "gd_C_p_diag", r"$C_+(t,t)$", NAVY),
        (np.diag(arr["dmft_C_m"]), "gd_C_m_diag", r"$C_-(t,t)$", AMBER),
    ]:
        mean_gd, std_gd = arr[gd_k].mean(axis=0), arr[gd_k].std(axis=0)
        ax.plot(t, dmft_arr, color=col, lw=2.2, label=f"DMFT {label}")
        ax.plot(t, mean_gd, color=col, ls="--", lw=1.6, label=f"GD {label}")
        ax.fill_between(t, mean_gd - std_gd, mean_gd + std_gd, color=col, alpha=0.18)
    ax.set(xlabel=r"Time $t$", ylabel="Squared norm", title=r"Symmetric ($+$) and antisymmetric ($-$) sectors")
    ax.legend()

    plt.tight_layout()
    _save_fig(fig, f"fig{fig_index:02d}_dmft_vs_gd_alpha_{alpha:.1f}", fig_dir, show=show)


def plot_two_time_kernels(
    alpha: float = 4.0,
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figure 11: Two-time correlation C_-, response R_-, retarded memory M_-^ret, and friction Gamma_-."""
    set_plot_style()
    arr, cfg = load_experiment(f"dmft_vs_gd_alpha_{alpha:.1f}", raw_dir)
    t = arr["t"]
    dt = float(cfg["dt"])
    extent = [t[0], t[-1], t[-1], t[0]]

    M_mat = arr["dmft_M_m"]
    gamma_inst = -np.diag(M_mat)

    # Strictly lower-triangular retarded memory M_-^ret(t, s) = M_{n,m} / dt (m < n)
    M_ret = np.full_like(M_mat, np.nan)
    tril_idx = np.tril_indices_from(M_mat, k=-1)
    M_ret[tril_idx] = M_mat[tril_idx] / dt

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))

    # 1. Correlation C_-(t, s)
    ax = axes[0, 0]
    ax.grid(False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    im0 = ax.imshow(arr["dmft_C_m"], extent=extent, aspect="auto", cmap="viridis")
    ax.set(xlabel=r"$s$", ylabel=r"$t$", title=r"Correlation $C_-(t, s)$")
    plt.colorbar(im0, ax=ax, fraction=0.046, pad=0.04)

    # 2. Causal response R_-(t, s)
    ax = axes[0, 1]
    ax.grid(False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    im1 = ax.imshow(arr["dmft_R_m"], extent=extent, aspect="auto", cmap="magma")
    ax.set(xlabel=r"$s$", ylabel=r"$t$", title=r"Causal response $R_-(t, s)$")
    plt.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)

    # 3. Retarded memory M_-^ret(t, s) (s < t, diagonal masked)
    ax = axes[1, 0]
    ax.grid(False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    cmap_mem = plt.cm.RdBu_r.copy()
    cmap_mem.set_bad("#F8FAFC")
    vmax = float(np.nanpercentile(np.abs(M_ret), 99.0))
    im2 = ax.imshow(M_ret, extent=extent, aspect="auto", cmap=cmap_mem, vmin=-vmax, vmax=vmax)
    ax.set(xlabel=r"$s$", ylabel=r"$t$", title=r"Retarded memory $M_-^{\mathrm{ret}}(t, s)$ ($s < t$)")
    plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

    # 4. Instantaneous friction Gamma_-(t) = -M_-(t, t)
    ax = axes[1, 1]
    ax.plot(t, gamma_inst, color=NAVY, lw=2.2, label=r"$\Gamma_-(t) = -M_{n,n}^{(-)}$")
    ax.axhline(0.0, color="k", ls="--", lw=0.9)
    ax.set(xlabel=r"Time $t$", ylabel=r"$\Gamma_-(t)$", title=r"Instantaneous friction $\Gamma_-(t)$ (diagonal of $M_-$)")
    ax.legend()

    plt.tight_layout()
    _save_fig(fig, f"fig11_two_time_kernels_alpha_{alpha:.1f}", fig_dir, show=show)


def compute_gamma_dyn(
    t: np.ndarray,
    eps: np.ndarray,
    t_min: float = 0.8,
    t_max: float = 1.98,
) -> float:
    """Extract effective linear growth rate gamma_dyn on a common physical window [t_min, t_max]."""
    eps_abs = np.abs(eps)
    mask = (t >= t_min) & (t <= t_max) & (eps_abs < 0.15) & np.isfinite(eps_abs) & (eps_abs > 0.0)
    if int(np.sum(mask)) >= 3:
        t_fit = t[mask]
        y_fit = np.log(np.maximum(eps_abs[mask], 1e-12))
        t_c = t_fit - float(np.mean(t_fit))
        y_c = y_fit - float(np.mean(y_fit))
        denom = float(np.sum(t_c * t_c))
        return float(np.sum(t_c * y_c) / denom) if denom > 1e-12 else 0.0
    i0 = int(np.argmin(np.abs(t - t_min)))
    i1 = int(np.argmin(np.abs(t - min(t_max, float(t[-1])))))
    return (math.log(max(float(eps_abs[i1]), 1e-12)) - math.log(max(float(eps_abs[i0]), 1e-12))) / max(float(t[i1] - t[i0]), 1e-8)


def plot_dmft_alpha_sweep(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    t_eval: float = 1.98,
    show: bool = True,
) -> None:
    """Figure 12: DMFT alpha sweep from quasi-isotropic init with MC uncertainty bars."""
    set_plot_style()
    arr, cfg = load_experiment("dmft_alpha_sweep", raw_dir)
    alphas = arr["alphas"]
    eps0 = float(cfg["eps0"])
    colors = plt.cm.viridis(np.linspace(0.08, 0.94, len(alphas)))

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    gammas_mean, gammas_std = [], []
    ms_end, eps_end, eg_end = [], [], []

    for i, (a, col) in enumerate(zip(alphas, colors)):
        t = arr[f"a{i}_t"]
        eps = arr[f"a{i}_eps"]
        ratio = np.maximum(np.abs(eps), 1e-12) / eps0
        axes[0].plot(t, np.log(ratio), color=col, lw=1.9, label=rf"$\alpha = {a:g}$")

        if f"a{i}_eps_seeds" in arr:
            g_list = [compute_gamma_dyn(t, e_s, t_min=0.8, t_max=1.98) for e_s in arr[f"a{i}_eps_seeds"]]
            gammas_mean.append(float(np.mean(g_list)))
            gammas_std.append(float(np.std(g_list, ddof=1)) if len(g_list) > 1 else 0.0)
        else:
            gammas_mean.append(compute_gamma_dyn(t, eps, t_min=0.8, t_max=1.98))
            gammas_std.append(0.0)

        idx = int(np.argmin(np.abs(t - t_eval)))
        ms_end.append(float(arr[f"a{i}_m_s"][idx]))
        eps_end.append(float(abs(eps[idx])))
        eg_end.append(float(arr[f"a{i}_E_gen"][idx]))

    axes[0].axhline(0.0, color="k", ls=":", lw=1.1)
    axes[0].set(xlabel=r"Time $t$", ylabel=r"$\ln(|\epsilon(t)|/\epsilon_0)$", title="Growth of head asymmetry")
    axes[0].legend(fontsize=6.8, ncol=2)

    axes[1].errorbar(
        alphas, gammas_mean, yerr=gammas_std, fmt="o-", color=CRIMSON,
        lw=2.1, capsize=3.5, label=r"Effective rate $\gamma_{\mathrm{dyn}}(\alpha)$ (MC mean $\pm$ std)",
    )
    axes[1].axhline(0.0, color="k", ls="--", lw=1.1)
    axes[1].axvline(
        0.85, color=NAVY, ls=":", lw=1.8,
        label=r"Static RS onset ($\epsilon_{\mathrm{RS}}=0.02$ at $\alpha \approx 0.85$)",
    )
    axes[1].set(xlabel=r"$\alpha = N / d$", ylabel=r"Growth rate $\gamma_{\mathrm{dyn}}$", title="Dynamical instability vs static threshold")
    axes[1].legend(fontsize=8.0)

    axes[2].plot(alphas, ms_end, "o-", color=NAVY, lw=2.0, label=rf"$m_s(t={t_eval:g})$")
    axes[2].plot(alphas, eps_end, "s-", color=CRIMSON, lw=2.0, label=rf"$|\epsilon(t={t_eval:g})|$")
    axes[2].plot(alphas, eg_end, "^--", color=FOREST, lw=2.0, label=rf"$\mathcal{{E}}_g(t={t_eval:g})$")
    axes[2].set(xlabel=r"$\alpha = N / d$", ylabel=rf"Value at $t = {t_eval:g}$", title="State reached by gradient flow")
    axes[2].legend(fontsize=8.2)

    for ax in (axes[1], axes[2]):
        ax.set_xscale("log")
        ax.set_xticks([0.6, 1, 1.5, 2, 3, 4, 6, 10])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlim(0.55, 11.0)

    plt.tight_layout()
    _save_fig(fig, "fig12_dmft_alpha_sweep", fig_dir, show=show)


def plot_dmft_hyperparam_study(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figure 13: Trajectories and final trade-off curves vs weight decay rho and softmax beta."""
    set_plot_style()
    arr, cfg = load_experiment("dmft_hyperparam_alpha4", raw_dir)
    alpha = cfg["alpha"]
    rhos, betas = arr["rhos"], arr["betas"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6))

    # Row 1: Weight decay rho
    cols_r = plt.cm.viridis(np.linspace(0.1, 0.9, len(rhos)))
    eps_end_r, eg_end_r = [], []
    for i, (r, col) in enumerate(zip(rhos, cols_r)):
        t = arr[f"rho{i}_t"]
        axes[0, 0].plot(t, arr[f"rho{i}_eps"], color=col, lw=1.9, label=rf"$\rho = {r:g}$")
        eps_end_r.append(arr[f"rho{i}_eps"][-1])
        eg_end_r.append(arr[f"rho{i}_E_gen"][-1])
    axes[0, 0].set(xlabel=r"Time $t$", ylabel=r"$\epsilon(t)$", title=rf"Specialization trajectories vs $\rho$ ($\alpha={alpha:g}$)")
    axes[0, 0].legend(fontsize=7.5, ncol=2)

    ax_r = axes[0, 1]
    ax_r2 = ax_r.twinx()
    ax_r2.spines["top"].set_visible(False)
    l1 = ax_r.plot(rhos, eps_end_r, "o-", color=NAVY, lw=2.2, label=r"$\epsilon(T)$")
    l2 = ax_r2.plot(rhos, eg_end_r, "s--", color=CRIMSON, lw=2.0, label=r"$\mathcal{E}_g(T)$")
    ax_r.set_xscale("log")
    ax_r.set(xlabel=r"Weight decay $\rho$ (log scale)", ylabel=r"Final specialization $\epsilon(T)$", title=rf"Trade-off in $\rho$ ($\alpha={alpha:g}$)")
    ax_r2.set_ylabel(r"Final generalization error $\mathcal{E}_g(T)$", color=CRIMSON)
    ax_r.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="best")

    # Row 2: Softmax inverse temperature beta
    cols_b = plt.cm.plasma(np.linspace(0.1, 0.88, len(betas)))
    eps_end_b, eg_end_b = [], []
    for j, (b, col) in enumerate(zip(betas, cols_b)):
        t = arr[f"beta{j}_t"]
        axes[1, 0].plot(t, arr[f"beta{j}_eps"], color=col, lw=1.9, label=rf"$\beta = {b:g}$")
        eps_end_b.append(arr[f"beta{j}_eps"][-1])
        eg_end_b.append(arr[f"beta{j}_E_gen"][-1] / arr[f"beta{j}_E_gen"][0])
    axes[1, 0].set(xlabel=r"Time $t$", ylabel=r"$\epsilon(t)$", title=rf"Specialization trajectories vs $\beta$ ($\alpha={alpha:g}$)")
    axes[1, 0].legend(fontsize=7.5, ncol=2)

    ax_b = axes[1, 1]
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    l3 = ax_b.plot(betas, eps_end_b, "o-", color=NAVY, lw=2.2, label=r"$\epsilon(T)$")
    l4 = ax_b2.plot(betas, eg_end_b, "s--", color=CRIMSON, lw=2.0, label=r"$\mathcal{E}_g(T)/\mathcal{E}_g(0)$")
    ax_b.set(xlabel=r"Inverse softmax temperature $\beta$", ylabel=r"Final specialization $\epsilon(T)$", title=rf"Non-monotonic trade-off in $\beta$ ($\alpha={alpha:g}$)")
    ax_b2.set_ylabel(r"Relative gen. error $\mathcal{E}_g(T)/\mathcal{E}_g(0)$", color=CRIMSON)
    ax_b.legend(l3 + l4, [l.get_label() for l in l3 + l4], loc="best")

    plt.tight_layout()
    _save_fig(fig, "fig13_dmft_hyperparam", fig_dir, show=show)


def plot_noise_study(
    alpha: float,
    fig_index: int,
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = True,
) -> None:
    """Figures 14 & 15: Isotropic Langevin noise (DMFT) vs anisotropic mini-batch SGD."""
    set_plot_style()
    arr, cfg = load_experiment(f"noise_study_alpha_{alpha:.1f}", raw_dir)
    temps = arr["temps"]
    fracs = arr["batch_fracs"]
    d_val = cfg["d"]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.4))

    cols_T = plt.cm.plasma(np.linspace(0.1, 0.85, len(temps)))
    for i, (col, T_val) in enumerate(zip(cols_T, temps)):
        t = arr[f"T{i}_t"]
        lbl = r"$T = 0$ (GF)" if T_val == 0.0 else rf"$T = {T_val:g}$"
        axes[0, 0].plot(t, np.abs(arr[f"T{i}_eps"]), color=col, lw=2.2, label=lbl)
        axes[0, 1].plot(t, arr[f"T{i}_E_gen"], color=col, lw=2.2, label=lbl)
    axes[0, 0].set_title(rf"DMFT Langevin: specialization $\epsilon(t)$ ($\alpha={alpha:g}$)")
    axes[0, 1].set_title(rf"DMFT Langevin: generalization $\mathcal{{E}}_g(t)$ ($\alpha={alpha:g}$)")

    cols_f = plt.cm.viridis(np.linspace(0.1, 0.88, len(fracs)))
    for j, (col, frac) in enumerate(zip(cols_f, fracs)):
        t = arr[f"frac{j}_t"]
        lbl = "Full-batch" if frac >= 1.0 else rf"SGD ($B/N = {frac:g}$)"
        for k_idx, key in enumerate(("eps", "E_gen")):
            vals = arr[f"frac{j}_{key}"]
            mean, std = vals.mean(axis=0), vals.std(axis=0)
            axes[1, k_idx].plot(t, mean, color=col, lw=2.0, label=lbl)
            axes[1, k_idx].fill_between(t, mean - std, mean + std, color=col, alpha=0.15)
    axes[1, 0].set_title(rf"Mini-batch SGD ($d={d_val}$): $\epsilon(t)$ ($\alpha={alpha:g}$)")
    axes[1, 1].set_title(rf"Mini-batch SGD ($d={d_val}$): $\mathcal{{E}}_g(t)$ ($\alpha={alpha:g}$)")

    for i in range(2):
        axes[i, 0].set_ylabel(r"$\epsilon(t)$")
        axes[i, 1].set_ylabel(r"$\mathcal{E}_g(t)$")
        for j in range(2):
            axes[i, j].set_xlabel(r"Time $t$")
            axes[i, j].legend()

    plt.tight_layout()
    _save_fig(fig, f"fig{fig_index:02d}_noise_study_alpha_{alpha:.1f}", fig_dir, show=show)


def generate_all_figures(
    raw_dir: str | Path = "results/raw",
    fig_dir: str | Path = "results/figures",
    show: bool = False,
    themes: tuple[str, ...] = ("pdf", "web"),
) -> None:
    """Regenerate all 15 figures (.pdf with 'pdf' theme, .svg with 'web' theme)."""
    try:
        for theme in themes:
            set_plot_style(theme)
            plot_online_trajectories(raw_dir, fig_dir, show=show)
            plot_escape_scaling(raw_dir, fig_dir, show=show)
            plot_rs_phase_diagram_1d(raw_dir, fig_dir, show=show)
            plot_erm_validation(informed=False, raw_dir=raw_dir, fig_dir=fig_dir, show=show)
            plot_erm_validation(informed=True, raw_dir=raw_dir, fig_dir=fig_dir, show=show)
            plot_rs_phase_diagram_2d(raw_dir, fig_dir, show=show)
            plot_rs_L_study(raw_dir, fig_dir, show=show)
            plot_dmft_vs_gd(10.0, fig_index=8, raw_dir=raw_dir, fig_dir=fig_dir, show=show)
            plot_dmft_vs_gd(4.0, fig_index=9, raw_dir=raw_dir, fig_dir=fig_dir, show=show)
            plot_dmft_vs_gd(1.0, fig_index=10, raw_dir=raw_dir, fig_dir=fig_dir, show=show)
            plot_two_time_kernels(4.0, raw_dir=raw_dir, fig_dir=fig_dir, show=show)
            plot_dmft_alpha_sweep(raw_dir, fig_dir, show=show)
            plot_dmft_hyperparam_study(raw_dir, fig_dir, show=show)
            plot_noise_study(2.5, fig_index=14, raw_dir=raw_dir, fig_dir=fig_dir, show=show)
            plot_noise_study(4.0, fig_index=15, raw_dir=raw_dir, fig_dir=fig_dir, show=show)
    finally:
        set_plot_style("pdf")