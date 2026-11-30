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
    """Export all web-ready JSON files for Quarto Observable JS."""
    export_rs_phase_explorer(raw_dir, web_dir)
    export_dmft_dynamics_explorer(raw_dir, web_dir)
    export_noise_explorer(raw_dir, web_dir)