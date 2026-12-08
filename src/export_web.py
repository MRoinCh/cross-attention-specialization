"""Export lightweight, rounded JSON datasets (< 500 KB) for Quarto Observable JS."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.plotting import compute_gamma_dyn
from src.utils import load_experiment


def _r(arr: np.ndarray | list[float], decimals: int = 4) -> list[Any]:
    """Convert a NumPy array to a nested Python list rounded to `decimals` digits."""
    return np.round(np.asarray(arr, dtype=np.float64), decimals).tolist()


def _write_json(payload: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[web_data] wrote {out_path} ({size_kb:.1f} KB)")


# ==============================================================================
# Parts I & II: Minimal Two-Head Model (H = K = 2)
# ==============================================================================

def export_rs_phase_explorer(
    raw_dir: str | Path = "results/raw",
    web_dir: str | Path = "results/web_data",
) -> None:
    """Export 2D (alpha, beta) RS phase diagram + L-study curves for OJS sliders."""
    arr2d, cfg2d = load_experiment("rs_phase_diagram_2d", raw_dir)
    arrL, cfgL = load_experiment("rs_L_study", raw_dir)

    free_fav_2d = arr2d["spec_f_erm"] <= arr2d["sym_f_erm"] + 1e-5
    eps_2d = np.where(free_fav_2d, arr2d["spec_eps"], 0.0)
    Sm_2d = np.where(free_fav_2d, arr2d["spec_S_m"], 0.0)

    by_L = {}
    for L_val in arrL["Ls"]:
        L_int = int(L_val)
        fav = arrL[f"L{L_int}_spec_f_erm"] <= arrL[f"L{L_int}_sym_f_erm"] + 1e-5
        by_L[str(L_int)] = {
            "eps": _r(np.where(fav, arrL[f"L{L_int}_spec_eps"], 0.0)),
            "S_m": _r(np.where(fav, arrL[f"L{L_int}_spec_S_m"], 0.0)),
            "E_g_spec": _r(arrL[f"L{L_int}_spec_E_g"]),
            "E_g_sym": _r(arrL[f"L{L_int}_sym_E_g"]),
        }

    payload = {
        "grid_2d": {
            "rho": cfg2d["rho"],
            "L": cfg2d["L"],
            "alphas": _r(arr2d["alphas"], 3),
            "betas": _r(arr2d["betas"], 3),
            "eps": _r(eps_2d),
            "S_m": _r(Sm_2d),
            "E_g_spec": _r(arr2d["spec_E_g"]),
            "E_g_sym": _r(arr2d["sym_E_g"]),
        },
        "by_L": {
            "rho": cfgL["rho"],
            "beta": cfgL["beta"],
            "alphas": _r(arrL["alphas"], 3),
            "Ls": [int(x) for x in arrL["Ls"]],
            "curves": by_L,
        },
    }
    _write_json(payload, Path(web_dir) / "rs_phase_explorer.json")


def export_dmft_dynamics_explorer(
    raw_dir: str | Path = "results/raw",
    web_dir: str | Path = "results/web_data",
) -> None:
    """Export DMFT alpha-sweep and (rho, beta) sensitivity trajectories for OJS."""
    arr_sw, cfg_sw = load_experiment("dmft_alpha_sweep", raw_dir)
    arr_hp, cfg_hp = load_experiment("dmft_hyperparam_alpha4", raw_dir)

    alphas = arr_sw["alphas"]
    gamma_dyn_mean, gamma_dyn_std = [], []
    by_alpha = {}
    for i, a in enumerate(alphas):
        t = arr_sw[f"a{i}_t"]
        eps = np.abs(arr_sw[f"a{i}_eps"])
        if f"a{i}_eps_seeds" in arr_sw:
            g_list = [compute_gamma_dyn(t, e_s, t_min=0.8, t_max=1.98) for e_s in arr_sw[f"a{i}_eps_seeds"]]
            gamma_dyn_mean.append(float(np.mean(g_list)))
            gamma_dyn_std.append(float(np.std(g_list, ddof=1)) if len(g_list) > 1 else 0.0)
        else:
            gamma_dyn_mean.append(compute_gamma_dyn(t, eps, t_min=0.8, t_max=1.98))
            gamma_dyn_std.append(0.0)

        by_alpha[f"{float(a):g}"] = {
            "t": _r(t, 3),
            "m_s": _r(arr_sw[f"a{i}_m_s"]),
            "eps": _r(eps, 7),
            "E_gen": _r(arr_sw[f"a{i}_E_gen"]),
        }

    by_rho = {}
    for i, r in enumerate(arr_hp["rhos"]):
        by_rho[f"{float(r):g}"] = {
            "t": _r(arr_hp[f"rho{i}_t"], 3),
            "eps": _r(arr_hp[f"rho{i}_eps"]),
            "E_gen": _r(arr_hp[f"rho{i}_E_gen"]),
        }

    by_beta = {}
    for j, b in enumerate(arr_hp["betas"]):
        by_beta[f"{float(b):g}"] = {
            "t": _r(arr_hp[f"beta{j}_t"], 3),
            "eps": _r(arr_hp[f"beta{j}_eps"]),
            "E_gen": _r(arr_hp[f"beta{j}_E_gen"]),
        }

    payload = {
        "alpha_sweep": {
            "eps0": cfg_sw["eps0"],
            "alphas": _r(alphas, 3),
            "gamma_dyn": _r(gamma_dyn_mean),
            "gamma_dyn_std": _r(gamma_dyn_std),
            "alpha_stat_onset": 0.85,
            "by_alpha": by_alpha,
        },
        "hyperparam": {
            "alpha": cfg_hp["alpha"],
            "rhos": _r(arr_hp["rhos"], 3),
            "betas": _r(arr_hp["betas"], 3),
            "by_rho": by_rho,
            "by_beta": by_beta,
        },
    }
    _write_json(payload, Path(web_dir) / "dmft_dynamics_explorer.json")


def export_noise_explorer(
    raw_dir: str | Path = "results/raw",
    web_dir: str | Path = "results/web_data",
) -> None:
    """Export Langevin (DMFT) and mini-batch SGD trajectories for alpha in {2.5, 4.0}."""
    payload: dict[str, Any] = {}
    for alpha in (2.5, 4.0):
        arr, cfg = load_experiment(f"noise_study_alpha_{alpha:.1f}", raw_dir)
        langevin = {}
        for i, T_val in enumerate(arr["temps"]):
            langevin[f"{float(T_val):g}"] = {
                "t": _r(arr[f"T{i}_t"], 3),
                "eps": _r(np.abs(arr[f"T{i}_eps"])),
                "E_gen": _r(arr[f"T{i}_E_gen"]),
            }
        sgd = {}
        for j, frac in enumerate(arr["batch_fracs"]):
            sgd[f"{float(frac):g}"] = {
                "t": _r(arr[f"frac{j}_t"], 3),
                "eps_mean": _r(arr[f"frac{j}_eps"].mean(axis=0)),
                "eps_std": _r(arr[f"frac{j}_eps"].std(axis=0)),
                "E_gen_mean": _r(arr[f"frac{j}_E_gen"].mean(axis=0)),
                "E_gen_std": _r(arr[f"frac{j}_E_gen"].std(axis=0)),
            }
        payload[f"{alpha:.1f}"] = {
            "d": cfg["d"],
            "temps": _r(arr["temps"], 4),
            "batch_fracs": _r(arr["batch_fracs"], 3),
            "langevin": langevin,
            "sgd": sgd,
        }
    _write_json(payload, Path(web_dir) / "noise_explorer.json")


def export_all_web_data(
    raw_dir: str | Path = "results/raw",
    web_dir: str | Path = "results/web_data",
) -> None:
    """Export Parts I & II web-ready JSON files for Quarto Observable JS."""
    export_rs_phase_explorer(raw_dir, web_dir)
    export_dmft_dynamics_explorer(raw_dir, web_dir)
    export_noise_explorer(raw_dir, web_dir)


# ==============================================================================
# Parts III & IV: Multi-Head Complexity, Overparameterization & Trainable a_h
# ==============================================================================

def export_multihead_phase_explorer(
    raw_dir: str | Path = "results/raw",
    web_dir: str | Path = "results/web_data",
) -> None:
    """Export RS S_K (K=2,3,4), partial RS branches (K=3,4), RS overparam (H=mK), and isotropic ERM (K=2,3,4)."""
    rs_sk, _ = load_experiment("rs_multihead_SK", raw_dir)
    rs_ov, _ = load_experiment("rs_multihead_overparam", raw_dir)

    rs_by_K = {}
    for K in (2, 3, 4):
        rs_by_K[str(K)] = {
            "m_spec": _r(rs_sk[f"K{K}_b2p5_down_m_spec"]),
            "S_spec": _r(rs_sk[f"K{K}_b2p5_down_S_spec"]),
            "E_g_spec": _r(rs_sk[f"K{K}_b2p5_down_E_g"]),
            "E_g_sym": _r(rs_sk[f"K{K}_b2p5_sym_E_g"]),
            "df_erm": _r(rs_sk[f"K{K}_b2p5_down_f_erm"] - rs_sk[f"K{K}_b2p5_sym_f_erm"]),
        }

    # Partial RS branches (when they exist: K=3 S_1xS_2, K=4 S_1xS_3)
    rs_partial_by_K: dict[str, Any] = {}
    for K, name, a_max, lbl in [
        (3, "rs_partial_k3", 8.0, "RS partial (S₁ × S₂)"),
        (4, "rs_partial_k4", 10.0, "RS partial (S₁ × S₃)"),
    ]:
        if (Path(raw_dir) / f"{name}.npz").exists():
            rp, _ = load_experiment(name, raw_dir)
            a_arr = rp["alphas"] if "alphas" in rp else rp["alpha"]
            mask = a_arr <= a_max
            rs_partial_by_K[str(K)] = {
                "label": lbl,
                "alphas": _r(a_arr[mask], 3),
                "E_g": _r(rp["E_g"][mask], 4),
            }

    # Isotropic ERM clouds for K = 2, 3, 4 (capped at ~400 stratified points each)
    erm_by_K: dict[str, Any] = {}
    if (Path(raw_dir) / "erm_validation_isotropic.npz").exists():
        e2, cfg2 = load_experiment("erm_validation_isotropic", raw_dir)
        a2 = e2["alphas_spec"].ravel()
        eg2 = e2["emp_spec_E_g"].ravel()
        # Full specialization for K=2 when eps > 0.15 (equiv. m_spec > 0.30)
        nrec2 = np.where(e2["emp_spec_eps"].ravel() > 0.15, 2, 0)
        step2 = max(1, len(a2) // 400)
        erm_by_K["2"] = {
            "d": int(cfg2["d"]),
            "alphas": _r(a2[::step2], 3),
            "E_g": _r(eg2[::step2], 4),
            "n_rec": nrec2[::step2].tolist(),
        }

    for K in (3, 4):
        ename = f"erm_K{K}_H{K}_isotropic"
        if (Path(raw_dir) / f"{ename}.npz").exists():
            ek, cfgk = load_experiment(ename, raw_dir)
            ak = np.broadcast_to(ek["alphas"][:, None], ek["E_g"].shape).ravel()
            egk = ek["E_g"].ravel()
            nreck = ek["n_rec"].astype(int).ravel()
            stepk = max(1, len(ak) // 400)
            erm_by_K[str(K)] = {
                "d": int(cfgk["d"]),
                "alphas": _r(ak[::stepk], 3),
                "E_g": _r(egk[::stepk], 4),
                "n_rec": nreck[::stepk].tolist(),
            }

    rs_overparam: dict[str, Any] = {}
    for tag in ("K2_H4", "K2_H8", "K2_H16", "K3_H6", "K3_H9", "K3_H12"):
        if f"{tag}_m_spec" not in rs_ov:
            continue
        entry: dict[str, Any] = {
            "m_spec": _r(rs_ov[f"{tag}_m_spec"]),
            "S_intra": _r(rs_ov[f"{tag}_S_intra"]),
            "E_g": _r(rs_ov[f"{tag}_E_g"]),
        }
        if f"{tag}_S_spec" in rs_ov:
            entry["S_spec"] = _r(rs_ov[f"{tag}_S_spec"])
        rs_overparam[tag] = entry

    payload = {
        "rs_sk": {"alphas": _r(rs_sk["alphas"], 3), "by_K": rs_by_K},
        "rs_partial_by_K": rs_partial_by_K,
        "erm_by_K": erm_by_K,
        "rs_overparam": {"alphas": _r(rs_ov["alphas"], 3), "by_cfg": rs_overparam},
    }
    _write_json(payload, Path(web_dir) / "multihead_phase_explorer.json")


def export_multihead_dmft_3modes(
    raw_dir: str | Path = "results/raw",
    web_dir: str | Path = "results/web_data",
) -> None:
    """Export 3-mode DMFT (K=2, H=4) and H=2 baseline comparison for OJS."""
    val4, _ = load_experiment("dmft_vs_gd_K2_H4_alpha_4.0", raw_dir)
    if "h2_t" in val4:
        t2, h2_eps, h2_Mm = val4["h2_t"], val4["h2_eps"], val4["h2_M_m"]
        h2_eg = val4["h2_E_gen"] if "h2_E_gen" in val4 else None
    else:
        ref_h2, _ = load_experiment("dmft_vs_gd_alpha_4.0", raw_dir)
        t2, h2_eps, h2_Mm, h2_eg = ref_h2["t"], ref_h2["dmft_eps"], ref_h2["dmft_M_m"], ref_h2["dmft_E_gen"]

    by_alpha: dict[str, Any] = {}
    alphas_avail: list[float] = []

    crit_h2_path = Path(raw_dir) / "dmft_K2_H2_critical_window.npz"
    crit_h2 = load_experiment("dmft_K2_H2_critical_window", raw_dir)[0] if crit_h2_path.exists() else None

    crit_path = Path(raw_dir) / "dmft_K2_H4_critical_window.npz"
    if crit_path.exists():
        crit, _ = load_experiment("dmft_K2_H4_critical_window", raw_dir)
        for a, tag in [(2.5, "a2p5"), (3.5, "a3p5")]:
            if f"{tag}_t_tilde" in crit:
                alphas_avail.append(a)
                entry: dict[str, Any] = {
                    "t": _r(crit[f"{tag}_t_tilde"], 3),
                    "m_spec": _r(crit[f"{tag}_m_spec"]),
                    "E_gen": _r(crit[f"{tag}_E_gen"]),
                    "C_spec": _r(np.diag(crit[f"{tag}_C_spec"])),
                    "C_intra": _r(np.diag(crit[f"{tag}_C_intra"])),
                    "gamma_spec": _r(-np.diag(crit[f"{tag}_M_spec"])),
                    "gamma_intra": _r(-np.diag(crit[f"{tag}_M_intra"])),
                }
                if crit_h2 is not None and f"{tag}_t_tilde" in crit_h2:
                    entry["h2_ref"] = {
                        "t": _r(crit_h2[f"{tag}_t_tilde"], 3),
                        "m_spec": _r(crit_h2[f"{tag}_m_spec"]),
                        "E_gen": _r(crit_h2[f"{tag}_E_gen"]),
                        "gamma_m": _r(-np.diag(crit_h2[f"{tag}_M_spec"])),
                    }
                by_alpha[f"{a:g}"] = entry

    n_cmp = min(len(t2), len(val4["t_tilde"]))
    alphas_avail.append(4.0)
    h2_ref: dict[str, Any] = {
        "t": _r(t2[:n_cmp], 3),
        "m_spec": _r(2.0 * h2_eps[:n_cmp]),
        "gamma_m": _r(-np.diag(h2_Mm)[:n_cmp]),
    }
    if h2_eg is not None:
        h2_ref["E_gen"] = _r(h2_eg[:n_cmp])

    by_alpha["4"] = {
        "t": _r(val4["t_tilde"], 3),
        "m_spec": _r(val4["dmft_m_spec"]),
        "E_gen": _r(val4["dmft_E_gen"]),
        "C_spec": _r(np.diag(val4["dmft_C_spec"])),
        "C_intra": _r(np.diag(val4["dmft_C_intra"])),
        "gamma_spec": _r(-np.diag(val4["dmft_M_spec"])),
        "gamma_intra": _r(-np.diag(val4["dmft_M_intra"])),
        "h2_ref": h2_ref,
    }

    _write_json({"alphas": alphas_avail, "by_alpha": by_alpha}, Path(web_dir) / "multihead_dmft_3modes.json")


def export_multihead_2d_animation(
    raw_dir: str | Path = "results/raw",
    web_dir: str | Path = "results/web_data",
) -> None:
    """Export 2D (w1*, w2*) trajectories for H=3 (fixed vs trainable) & hierarchical K=4 cascade."""
    inc, _ = load_experiment("ext_incommensurable_H3_K2", raw_dir)
    cas, cfg_cas = load_experiment("ext_hierarchical_K4_cascade", raw_dir)
    ode_cas, _ = load_experiment("ext_hierarchical_K4_ode", raw_dir)

    h3_payload: dict[str, Any] = {
        "t": _r(inc["t"], 2),
        "fixed_ov": _r(inc["fixed_overlaps"][0], 3),          # (T, 3, 2)
        "trainable_ov": _r(inc["trainable_overlaps"][0], 3),  # (T, 3, 2)
        "trainable_a": _r(inc["trainable_a"][0], 3),          # (T, 3)
        "fixed_Eg": _r(inc["fixed_E_gen"].mean(0), 6),
        "trainable_Eg": _r(inc["trainable_E_gen"].mean(0), 6),
    }
    if "fp_mu_par" in inc:
        h3_payload["fp"] = {
            "mu_par": round(float(inc["fp_mu_par"]), 4),
            "mu_perp": round(float(inc["fp_mu_perp"]), 4),
            "mu_s": round(float(inc["fp_mu_s"]), 4),
        }

    is_online = "tau" in cas
    tau_sim = cas["tau"] if is_online else float(cfg_cas["alpha"]) * cas["t"]
    mask_sim = tau_sim <= 65.0
    # Subsample slightly if very dense to keep JSON compact
    idx_sim = np.where(mask_sim)[0]
    step_sim = max(1, len(idx_sim) // 160)
    idx_sim = idx_sim[::step_sim]

    ode_mask = ode_cas["tau"] <= 65.0
    idx_ode = np.where(ode_mask)[0]
    step_ode = max(1, len(idx_ode) // 160)
    idx_ode = idx_ode[::step_ode]

    cascade_payload: dict[str, Any] = {
        "tau": _r(tau_sim[idx_sim], 2),
        "norms": _r(cas["norms"], 2),
        "cos_med": _r(np.median(cas["rel_recovery"][:, idx_sim, :], axis=0), 3),  # (T, 4)
        "E_gen_med": _r(np.median(cas["E_gen"][:, idx_sim], axis=0), 5),
        "ode_tau": _r(ode_cas["tau"][idx_ode], 2),
        "ode_cos": _r(ode_cas["max_cos"][idx_ode], 3),
        "ode_Eg": _r(ode_cas["E_g"][idx_ode], 5),
    }
    if "plateau_eg" in ode_cas:
        cascade_payload["plateau_eg"] = _r(ode_cas["plateau_eg"], 5)

    payload = {
        "H3_K2": h3_payload,
        "cascade_K4": cascade_payload,
    }
    _write_json(payload, Path(web_dir) / "multihead_2d_animation.json")


def export_trainable_a_explorer(
    raw_dir: str | Path = "results/raw",
    web_dir: str | Path = "results/web_data",
) -> None:
    """Export Part IV datasets: pruning staircase, mean-field transition, two-timescale WTA, and RS pruning."""
    st, _ = load_experiment("ext_staircase_H6_K2", raw_dir)
    mf, _ = load_experiment("ext_meanfield_pruning_H16_K2", raw_dir)
    tt, _ = load_experiment("ext_online_two_timescale", raw_dir)
    pd, _ = load_experiment("rs_pruning_phase_diagram", raw_dir)
    erm_a, cfg_erm = load_experiment("erm_K2_H4_isotropic_trainA", raw_dir)

    by_kappa: dict[str, Any] = {}
    for ka in tt["kappas"]:
        k_tag = f"ka{str(float(ka)).replace('.', 'p')}"
        tau = tt[f"{k_tag}_tau"]
        a_s = np.sort(np.abs(tt[f"{k_tag}_a"]), axis=-1)
        a_gap = a_s[:, -1] - a_s[:, 0]
        step = max(1, len(tau) // 160)
        by_kappa[f"{float(ka):g}"] = {
            "tau": _r(tau[::step], 2),
            "a_gap": _r(a_gap[::step], 4),
            "E_gen": _r(tt[f"{k_tag}_eg"][::step], 5),
        }

    # Extract RS phase boundary Lambda_c(alpha) where df_prune_minus_split = 0
    alphas_pd, lambdas_pd = pd["alphas"], pd["lambdas"]
    df_pd = pd["df_prune_minus_split"]
    boundary_a, boundary_L = [], []
    for j, a_val in enumerate(alphas_pd):
        col = df_pd[:, j]
        cross = np.where(np.diff(np.sign(col)))[0]
        if len(cross) > 0:
            i0 = int(cross[0])
            L_cross = lambdas_pd[i0] - col[i0] * (lambdas_pd[i0 + 1] - lambdas_pd[i0]) / (col[i0 + 1] - col[i0])
            boundary_a.append(float(a_val))
            boundary_L.append(float(L_cross))

    a_s_erm = erm_a["a_sorted"]
    a_top = a_s_erm[:, :, 2:].mean(axis=-1)
    a_bot = a_s_erm[:, :, :2].mean(axis=-1)

    payload = {
        "staircase_H6_K2": {
            "Lambdas": _r(st["lambdas"], 3),
            "n_active_mean": _r(st["n_active"].mean(1), 3),
            "n_active_std": _r(st["n_active"].std(1), 3),
        },
        "meanfield_H16_K2": {
            "Lambda_tildes": _r(mf["lambda_tildes"], 3),
            "p_active_mean": _r(mf["p_active"].mean(1), 3),
            "p_active_std": _r(mf["p_active"].std(1), 3),
        },
        "two_timescale": {
            "kappas": _r(tt["kappas"], 2),
            "by_kappa": by_kappa,
        },
        "rs_pruning": {
            "boundary_alpha": _r(boundary_a, 3),
            "boundary_Lambda": _r(boundary_L, 3),
            "erm_d": int(cfg_erm["d"]),
            "erm_alphas": _r(erm_a["alphas"], 3),
            "erm_top_mean": _r(a_top.mean(1), 3),
            "erm_top_std": _r(a_top.std(1), 3),
            "erm_bot_mean": _r(a_bot.mean(1), 3),
            "erm_bot_std": _r(a_bot.std(1), 3),
        },
    }
    _write_json(payload, Path(web_dir) / "trainable_a_explorer.json")


def export_multihead_dmft_k3_collapse(
    raw_dir: str | Path = "results/raw",
    web_dir: str | Path = "results/web_data",
) -> None:
    """Export alpha/K dynamical collapse (K=2 vs K=3) and K=3 linearized kernel dissection for Part III OJS."""
    val, cfg = load_experiment("dmft_vs_gd_K3_H3_alpha_6.0", raw_dir)
    sw_k2, _ = load_experiment("dmft_alpha_sweep", raw_dir)
    sw_k3, _ = load_experiment("dmft_K3_H3_alpha_sweep", raw_dir)

    def _gammas(arr: dict[str, np.ndarray], key: str) -> tuple[np.ndarray, np.ndarray]:
        means, sems = [], []
        for i in range(len(arr["alphas"])):
            ti = arr[f"a{i}_t"]
            gs = [compute_gamma_dyn(ti, s, t_min=0.8, t_max=1.65) for s in arr[f"a{i}_{key}"]]
            means.append(float(np.mean(gs)))
            sems.append(float(np.std(gs, ddof=1) / np.sqrt(len(gs))) if len(gs) > 1 else 0.0)
        return np.asarray(means), np.asarray(sems)

    g2_m, g2_s = _gammas(sw_k2, "eps_seeds")
    g3_m, g3_s = _gammas(sw_k3, "m_spec_seeds")
    gamma_on_2, gamma_on_3 = 0.6480, 0.5656

    m2 = (sw_k2["alphas"] / 2.0) <= 3.05
    m3 = (sw_k3["alphas"] / 3.0) <= 3.05

    t = val["t_tilde"]
    alpha_val = float(cfg["alpha"])
    rho0_val = float(cfg["rho0"])
    res_drive = alpha_val * val["dmft_gamma_res"]
    gn_brake = -alpha_val * val["dmft_gamma_gn"]
    onsager_ret = val["dmft_K_ret_int"]
    net_rate = res_drive + gn_brake + onsager_ret - rho0_val

    payload = {
        "collapse": {
            "K2": {
                "alphas": _r(sw_k2["alphas"][m2], 3),
                "alpha_over_K": _r(sw_k2["alphas"][m2] / 2.0, 3),
                "gamma_norm": _r(g2_m[m2] / gamma_on_2, 4),
                "sem_norm": _r(g2_s[m2] / gamma_on_2, 4),
            },
            "K3": {
                "alphas": _r(sw_k3["alphas"][m3], 3),
                "alpha_over_K": _r(sw_k3["alphas"][m3] / 3.0, 3),
                "gamma_norm": _r(g3_m[m3] / gamma_on_3, 4),
                "sem_norm": _r(g3_s[m3] / gamma_on_3, 4),
            },
        },
        "dissection_K3_alpha6": {
            "alpha": alpha_val,
            "rho0": rho0_val,
            "t": _r(t, 3),
            "res_drive": _r(res_drive, 4),
            "gn_brake": _r(gn_brake, 4),
            "onsager_ret": _r(onsager_ret, 4),
            "net_rate": _r(net_rate, 4),
        },
    }
    _write_json(payload, Path(web_dir) / "multihead_dmft_k3_collapse.json")


def export_all_multihead_web_data(
    raw_dir: str | Path = "results/raw",
    web_dir: str | Path = "results/web_data",
) -> None:
    """Export Parts III & IV web-ready JSON files for Quarto Observable JS."""
    export_multihead_phase_explorer(raw_dir, web_dir)
    export_multihead_dmft_3modes(raw_dir, web_dir)
    export_multihead_2d_animation(raw_dir, web_dir)
    export_trainable_a_explorer(raw_dir, web_dir)
    export_multihead_dmft_k3_collapse(raw_dir, web_dir)