# Non-Equilibrium Field Theory for Multi-Head Cross-Attention Specialization

Analytical and numerical study of **spontaneous symmetry breaking (head specialization)** in a minimal high-dimensional multi-head cross-attention teacher–student model ($L$ tokens, softmax inverse temperature $\beta$, $L_2$ weight decay $\rho$), unifying online dynamics ($\alpha \to \infty$), replica-symmetric (RS) equilibrium statics, and non-equilibrium Dynamical Mean-Field Theory (DMFT) at finite sample complexity $\alpha = N/d$.

The study covers both the minimal two-head model ($H = K = 2$, Sections 1–4) and its full multi-head generalizations ($H = K \ge 3$, commensurable overparameterization $H = mK$, incommensurable frustration, hierarchical cascades, and trainable output weights $a_h \in \mathbb{R}$, Sections 5–7). This repository contains the modular Python/PyTorch solvers, saved simulation outputs, reproduction notebooks, and LaTeX source for the accompanying technical report (`paper/main.pdf`).

---

## Summary of Main Results

For the reference configuration ($L = 3$, $\beta = 2.5$, $\rho_0 = 0.05$):

| Regime / Section | Core Method | Threshold / Scale | Key Phenomenology |
| :--- | :--- | :--- | :--- |
| **Online ($H=K=2$, Sec. 1)** | Closed ODEs, linear stability | $N_{\mathrm{esc}} \sim \frac{d \ln d}{2\eta\gamma}$ | Unstable symmetric plateau ($\gamma > 0$), logarithmic escape time |
| **Static ($H=K=2$, Sec. 2)** | RS replicas, Moreau envelope | $\alpha_{\mathrm{stat}} \approx 0.85$ ($\epsilon \ge 0.02$) | Continuous 2nd-order transition, early orthogonal noise decorrelation ($S_- > 0$) |
| **DMFT ($H=K=2$, Sec. 3–4)** | MSRJD, Volterra, tangent Picard | $\gamma_{\mathrm{dyn}} = 0$ at $\alpha \approx 1.3\text{--}1.4$ | Critical slowing down on $\alpha \in [1.5, 5.5]$, bimodal ERM trapping, rapid takeoff for $\alpha \gtrsim 6$ |
| **Complexity ($H=K \ge 3$, Sec. 5)** | $S_K$ Landau, partial RS ($S_1 \times S_2$), linearized DMFT | $\alpha/K \approx 0.55\text{--}0.68$ (dynamical onset) | Cubic asymmetry $\kappa(K) > 0$, metastable decorrelated branch, partial ERM traps, $\alpha/K$ collapse & Onsager compensation |
| **Overparam. & Extensions (Sec. 6)** | $S_K \wr S_m$ 3-mode RS/DMFT, variational & cascade ODEs | $m \to \infty$ finite limit; $\gamma_s \propto \beta^4 \nu_s^2$ | Collapse of bimodal traps, $1/m$ Gauss–Newton friction reduction, geometric frustration ($H=3, K=2$), sequential saddle-to-saddle cascades |
| **Trainable $a_h \in \mathbb{R}$ (Sec. 7)** | Exact $L_2$ pruning, 2-timescale ODEs, self-averaging RS/DMFT | $\lambda_m^\star = m(m+1)$; $\tilde{\lambda}_c = 1$; $\alpha_{\mathrm{prune}}(\lambda)$ | 1st-order pruning–splitting staircase (2nd-order as $m \to \infty$), winner-take-all instability ($\kappa_a$), data-induced pruning transition |

---

## Repository Structure

```text
cross-attention-specialization/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── utils.py                 # .npz + config.json I/O and symmetric PSD matrix square root
│   ├── online.py                # Sec. 1: closed online ODEs (H=K=2), finite-d SGD, escape scaling
│   ├── replicas.py              # Sec. 2: Z2-antithetic RS/Moreau solver, finite-d ERM, (alpha, beta) & L studies
│   ├── dmft.py                  # Sec. 3–4: exact discrete-time DMFT (H=K=2), finite-d GD/SGD & Langevin
│   ├── plotting.py              # Unified Matplotlib style generating fig01–fig15 (.pdf for LaTeX, .svg for Quarto)
│   ├── multihead_basis.py       # S_K wr S_m & S_1 x S_2 bases, Z_K antithetic sampling, gamma(K), kappa(K), RS linear stability, frustration & cascade spectra
│   ├── multihead_replicas.py    # Sec. 5–7: 3-mode RS (S_K wr S_m), tricritical scans, partial S_1 x S_2 RS, trainable-a RS & parallel ERM
│   ├── multihead_dmft.py        # Sec. 5–7: multi-head discrete DMFT, linearized kernel dissection (gamma_res, gamma_gn, K_ret), trainable-a DMFT
│   ├── multihead_extensions.py  # Sec. 6–7: general online ODEs, two-timescale SGD, frustration, hierarchical cascade, pruning–splitting staircase
│   ├── multihead_plotting.py    # Publication figures fig16–fig25 (.pdf and .svg) using src/plotting.py themes
│   └── export_web.py            # Lightweight rounded JSON exports (< 500 KB) for Observable JS interactive plots
├── notebooks/
│   ├── main_experiments.ipynb      # End-to-end reproduction for Sections 1–4 (RUN_SIMULATIONS = False by default)
│   ├── multihead_experiments.ipynb # Step-by-step reproduction for Sections 5–7 (granular RUN_SEC5 / RUN_SEC6 / RUN_SEC7 flags)
│   └── 00_sandbox.ipynb            # Temporary scratchpad for exploratory checks
├── results/
│   ├── raw/                     # Saved compressed simulation outputs (.npz) and parameter configs (.json)
│   ├── web_data/                # Rounded JSON datasets for interactive blog visualizations
│   └── figures/                 # All 25 publication figures (fig01–fig25 in .pdf and .svg)
└── paper/
    ├── main.tex                 # Technical report source (Sections 1–7, Appendices A–J)
    ├── references.bib           # Bibliography
    └── main.pdf                 # Compiled technical report
```

## Reproducing the Results


1. Instant figure regeneration (default):

- For Sections 1–4 (`fig01`–`fig15`): open `notebooks/main_experiments.ipynb` with `RUN_SIMULATIONS = False` and run all cells.

- For Sections 5–7 (`fig16`–`fig25`): open `notebooks/multihead_experiments.ipynb` with `RUN_SEC5 = RUN_SEC6 = RUN_SEC7 = False` and run all cells.
This reloads the saved `.npz` files from `results/raw/` and regenerates all `.pdf` and `.svg` figures in `results/figures/`.

2. Full recomputation from scratch:

- Set `RUN_SIMULATIONS = True` in `notebooks/main_experiments.ipynb` (Sections 1–4), or enable `RUN_SEC5`, `RUN_SEC6`, and/or `RUN_SEC7 = True` in `notebooks/multihead_experiments.ipynb` (Sections 5–7, GPU recommended for DMFT and batched online/cascade runs).

3. Compiling the technical report:

- From the `paper/` directory, compile `main.tex` with BibTeX.