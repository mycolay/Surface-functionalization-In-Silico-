# 🧪 In-Silico DFT Study: Hybrid Organosilica Adsorbents (EBHS series)

This repository contains the complete computational chemistry stack, Python scripts, structures, and manuscript files for the publication-grade in-silico study of **Ethylene-Bridged Hybrid Silicas (EBHS)**. 

The study models the adsorption mechanism of small inorganic cations ($\text{Cu}^{2+}$) versus bulky copper-phthalocyanine organic reactive dyes (C.I. Reactive Blue 231) on monofunctional and bifunctional surfaces.

---

## 📁 Repository Structure

*   `стаття/` — Contains the LaTeX source manuscript (`BifNS_article.tex`), figures, and the compiled publication-ready PDF (`BifNS_article.pdf`).
*   `workspace/08_inna_melnyk_insilico/` — Core folder for the EBHS adsorption DFT calculations:
    *   `v2_high_quality_dft.py` — High-quality DFT computation script utilizing B3LYP-D3(BJ)/def2-TZVP, IEF-PCM aqueous solvation, and Boys-Bernardi Counterpoise BSSE corrections.
    *   `run_v2_study.sh` — Bash shell script configured with CUDA libraries and `LD_LIBRARY_PATH` to execute the GPU calculations.
    *   `check_env.py` / `run_check_env.sh` — Diagnostics tool to verify GPU-acceleration and functional support.
    *   `08_ebhs_adsorption_study.py` — V1 pilot simulation script (GFN2-xTB / double-zeta DFT).
    *   `xyz_v2/` — Contains optimized `.xyz` molecular geometries and BFGS convergence logs.
    *   `v2_results.json` — Final aggregated electronic, dispersion, solvation, and BSSE thermodynamic terms.
    *   `CATALOG_OF_STUDIES.md` — Central computational register for Dr. Inna Melnyk's hybrid materials portfolio (IMS-01 to IMS-07).
    *   `VISUALIZATION_GUIDE.md` — Renders guide for publication graphics.
*   `orca_inputs/` / `run_orca_batch.sh` — Configuration files for framework cluster batch simulations using the ORCA package.
*   `si-nano-factory/` — Core module for silica nanoparticle cluster assembly and automated generation of hybrid frameworks.

---

## 💻 Computational Stack & Methodology

Calculations are accelerated using graphics processing units (GPU) to enable rigorous, large-scale DFT models:

*   **Software Engine:** PySCF (electronic structure) + `gpu4pyscf` (GPU-acceleration running on **NVIDIA RTX 3090**).
*   **Functional:** Hybrid **B3LYP** with Density Fitting (RI approximation).
*   **Dispersion:** Grimme's **D3(BJ)** empirical dispersion corrections with Becke-Johnson damping.
*   **Geometry Optimization:** double-zeta **def2-SVP** basis set with BFGS algorithm (force threshold $f_{\text{max}} < 0.05$ eV/Å) via the Atomic Simulation Environment (ASE).
*   **Single-Point Refinement:** triple-zeta **def2-TZVP** basis set on the optimized coordinates.
*   **Solvation:** Polarizable Continuum Model (specifically, **IEF-PCM**) for water ($\varepsilon = 78.39$) at the def2-TZVP level.
*   **BSSE Correction:** Boys-Bernardi Counterpoise correction applied to eliminate basis set superposition errors on all adsorption complexes.

---

## 🚀 How to Run

1.  **Clone the repository:**
    ```bash
    git clone <your-repository-url>
    cd Si_моделювання
    ```

2.  **Verify the GPU environment:**
    Ensure CUDA 12.x/13.x driver libraries are installed and visible in WSL.
    ```bash
    cd workspace/08_inna_melnyk_insilico
    chmod +x run_check_env.sh
    ./run_check_env.sh
    ```

3.  **Execute the adsorption DFT study:**
    ```bash
    chmod +x run_v2_study.sh
    ./run_v2_study.sh
    ```
    This script launches the calculations in the background. Convergence progress can be tracked in real-time by tailing `xyz_v2/ebhs_a_opt.log` or reading `v2_experiment.log`.

---

## 🔬 Adsorption Thermodynamic Equations

The aqueous phase binding energy ($\Delta E_{\text{aq}}$) is defined as:

$$\Delta E_{\text{aq}} = \Delta E_{\text{gas}} + \Delta\Delta E_{\text{solv}} + E_{\text{BSSE}}$$

$$\Delta E_{\text{gas}} = E_{\text{complex, gas}} - \left(E_{\text{surface, gas}} + E_{\text{adsorbate, gas}}\right)$$

$$\Delta\Delta E_{\text{solv}} = \Delta G_{\text{solv}}(\text{complex}) - \left[\Delta G_{\text{solv}}(\text{surface}) + \Delta G_{\text{solv}}(\text{adsorbate})\right]$$

$$E_{\text{BSSE}} = \left(E^{\text{super}}_{\text{surface}} - E^{\text{own}}_{\text{surface}}\right) + \left(E^{\text{super}}_{\text{adsorbate}} - E^{\text{own}}_{\text{adsorbate}}\right)$$
