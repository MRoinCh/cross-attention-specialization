# Non-Equilibrium Field Theory for Multi-Head Cross-Attention Specialization

Analytical and numerical study of **spontaneous symmetry breaking (head specialization)** in a minimal high-dimensional two-head cross-attention teacher–student model ($H = K = 2$, $L$ tokens, softmax inverse temperature $\\beta$, $L\_2$ weight decay $\\rho$).

This repository contains the modular Python solvers, saved simulation outputs, reproduction notebook, and LaTeX source for the accompanying technical paper (`paper/main.pdf`).

\---

## Summary of Main Results

For the reference configuration ($L = 3$, $\\beta = 2.5$, $\\rho = 0.05$):

|Regime / Theory|Core Method|Threshold / Scale|Key Phenomenology|
|-|-|-|-|
|**Online** ($\\alpha \\to \\infty$)|Closed ODEs, linear stability|$N\_{\\mathrm{esc}} \\sim \\frac{d \\ln d}{2\\eta\\gamma}$|Unstable symmetric plateau ($\\gamma > 0$), logarithmic escape time|
|**Static** (finite $\\alpha = N/d$)|RS replicas, Moreau envelope|$\\alpha\_{\\mathrm{stat}} \\approx 1.0\\text{--}1.5$|Continuous 2nd-order transition, early orthogonal noise decorrelation ($S\_- > 0$)|
|**DMFT** (finite $\\alpha = N/d$)|MSRJD, Volterra, tangent Picard|$\\alpha\_{\\mathrm{dyn}} \\approx 3.2$|Dynamical trapping on $\[\\alpha\_{\\mathrm{stat}}, \\alpha\_{\\mathrm{dyn}}]$, critical slowing down|

\---

## Repository Structure

```text
cross-attention-specialization/
├── README.md
├── requirements.txt
├── src/
│   ├── \_\_init\_\_.py
│   ├── utils.py            # .npz + config.json I/O and symmetric PSD matrix square root
│   ├── online.py           # Phase 1: closed online ODEs, finite-d SGD, Lyapunov exponent \& escape scaling
│   ├── replicas.py         # Phase 2: Z2-antithetic RS/Moreau solver, finite-d L-BFGS ERM, 2D (alpha, beta) \& L studies
│   ├── dmft.py             # Phase 3-4: exact discrete-time DMFT (Volterra + tangent propagation), finite-d GD/SGD \& Langevin
│   ├── plotting.py         # Unified Matplotlib style generating all 15 figures (.pdf for LaTeX, .svg for Quarto)
│   └── export\_web.py       # Lightweight rounded JSON exports (< 500 KB) for Observable JS interactive plots
├── notebooks/
│   └── main\_experiments.ipynb   # End-to-end reproduction notebook (RUN\_SIMULATIONS = False by default)
├── results/
│   ├── raw/                # Saved compressed simulation outputs (.npz) and parameter configs (.json)
│   ├── web\_data/           # Rounded JSON datasets for interactive blog visualizations
│   └── figures/            # Final publication figures (.pdf and .svg)
└── paper/
    ├── main.tex            # Technical report source
    ├── references.bib      # Bibliography
    └── main.pdf            # Compiled technical report
```

\---

## Installation

Python 3.11+ is recommended. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
# Windows (PowerShell):
.\\.venv\\Scripts\\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

> \*\*GPU note:\*\* The discrete-time DMFT solver (`src/dmft.py`) automatically uses CUDA when available (mixed `float32`/`float64` precision) and falls back cleanly to CPU otherwise. Install a CUDA-enabled build of PyTorch from \[pytorch.org](https://pytorch.org/) for fast DMFT runs.

\---

## Reproducing the Results

1. **Instant figure regeneration (default):** Open `notebooks/main\_experiments.ipynb` with `RUN\_SIMULATIONS = False` and run all cells. This reloads the saved `.npz` files from `results/raw/`, regenerates all 15 figures in `results/figures/` (`.pdf` and `.svg`), and exports the lightweight `.json` files in `results/web\_data/`.
2. **Full recomputation from scratch:** Set `RUN\_SIMULATIONS = True` in Cell 1 of `notebooks/main\_experiments.ipynb` and run all cells.
3. **Compiling the technical paper:** From the `paper/` directory, compile `main.tex` with BibTeX (compatible with both `pdflatex` and `xelatex`):

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```