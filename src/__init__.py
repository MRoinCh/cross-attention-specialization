"""High-dimensional theory of multi-head cross-attention specialization."""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from src.dmft import (
    run_alpha_sweep_dmft,
    run_dmft_vs_gd_experiment,
    run_finite_d_gd,
    run_finite_d_sgd,
    run_hyperparam_study_dmft,
    run_noise_study,
    solve_dmft,
)
from src.online import (
    compute_theoretical_gamma,
    run_escape_time_scaling,
    run_online_trajectory,
    run_online_ensemble,
)
from src.replicas import (
    run_erm_validation,
    run_L_study_rs,
    run_phase_diagram_2d,
    run_rs_phase_diagram_1d,
    solve_rs_branch,
)

__all__ = [
    "compute_theoretical_gamma",
    "run_online_trajectory",
    "run_online_ensemble",
    "run_escape_time_scaling",
    "solve_rs_branch",
    "run_rs_phase_diagram_1d",
    "run_erm_validation",
    "run_phase_diagram_2d",
    "run_L_study_rs",
    "solve_dmft",
    "run_finite_d_gd",
    "run_finite_d_sgd",
    "run_dmft_vs_gd_experiment",
    "run_alpha_sweep_dmft",
    "run_hyperparam_study_dmft",
    "run_noise_study",
]