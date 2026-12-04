# Gent Balloon | Nonlinear Dynamics

<div align="center">

![Python](https://img.shields.io/badge/Python-Scientific%20Computing-3776ab?style=flat-square) ![COMSOL](https://img.shields.io/badge/COMSOL-6.4-0e7490?style=flat-square) ![Gent](https://img.shields.io/badge/Gent-Electromechanics-475569?style=flat-square)

![Hero](assets/hero_3d_balloon.png)

*Reference shell and DC energy landscape; field arrows enlarged, not a COMSOL field solution.*

</div>

**Voltage-driven spherical electroelastic shells · Computational reproducibility archive**

[Model](#model-and-baseline-parameters) · [Reproduction](#reproduce-the-calculations) · [Evidence index](#evidence-index) · [Limitations](#interpretation-and-limitations) · [Native models](comsol/models/README.md)

> **Archive status:** the complete V3 research archive, including the frozen baseline and WS-10–13 numerical extension, is available in [published release v1.2.0](https://github.com/Pavankreative/Gent-Balloon-Nonlinear-Dynamics/releases/tag/v1.2.0) (2 December 2026; commit `99db45bfe2ac30a90c48fb21f76375d3b810681a`). All four new 1000-dpi publication figures, the source script, full console log and extracted numerical tables are available. The four figures, script and log match the corresponding archived V3 files by Git blob hash. Manuscript and supplementary Word documents are intentionally excluded. Archive completeness does not certify every numerical acceptance criterion.

## Latest research | WS-10–13

![WS-10–13 shell and thickness overview](assets/ws10_13_hero_3d.svg)

*Data-driven overview of the five computed incompressible radial-shell cases. The shell is schematic; electrode separation is enlarged. The curves join sampled values, not additional simulations.*

| New result | Archived outcome |
| --- | --- |
| Simple forcing-zero derivative | C′ₗ = −0.088461187767 (nonzero) |
| Detuning unfolding | 9 finite-time tangencies; maximum relative discrepancy 6.957%, at most 0.980% for abs(ξ) ≥ 2 |
| Weak-damping scaling | Six local lower-branch tangencies; full-range exponent 0.469003 (fails target), weakest-three 0.484410 (within target) |
| Mechanism isolation | Shifted symmetric Duffing with cubic coupling has forcing zeros but no reversal; matched asymmetric polynomial has both |
| Finite-thickness continuation | Five cases, H/A = 0–0.04; cancellation persists and abs(Kₗ) decreases |
| Thickness sensitivity | dΩ₀/dη ≈ −0.3297 at η = 0 |

### New numerical motion gallery

![Discrete detuning sweep](assets/ws10_detuning_motion.svg)

![Finite-thickness shell sequence](assets/ws13_thickness_motion.svg)

*Animations select only archived numerical samples (SVG animation support depends on the viewer; a static initial state is included). The original GIF gallery below remains unchanged.*

[Full solver log](ws10_13/ws10_to_ws13_summary.txt) · [Verification source](ws10_13/ws10_to_ws13_verify.py) · [CSV results and reproduction notes](ws10_13/README.md)

## Research at a glance

| Mechanism | Reported numerical result |
|---|---|
| Loop threshold reversal | Omega = 0.346607 |
| Left first-order forcing cancellation | Omega = 2.693532 |
| Transport sampling | 4096 primary launches; finite-horizon labels |
| Continuum comparison | Below 0.0033% residual for four equilibrium/modal quantities |

## Motion gallery

![Breathing](assets/breathing_3d_anim.gif)

*Conservative above-saddle interwell orbit (AC and damping off), synchronized shell and phase-space marker. Homoclinic curves are references.*

![Separatrix](assets/separatrix_3d_manifold.png)

*Phase-lifted conservative separatrix; first-order threshold curves, not computed perturbed manifolds.*

![Transport](assets/transport_basin_anim.gif)

*Original 4,096-launch capture labels at 12, 48 and 96 cycles; no interpolated classifications. Continuum residual refers only to four static/modal quantities.*

Computational reproducibility materials for a study of frequency-dependent homoclinic splitting, transport and finite-thickness continuum effects in a voltage-driven Gent dielectric-elastomer balloon. The associated manuscript is prepared for *Communications in Nonlinear Science and Numerical Simulation* (CNSNS). Manuscript and supplementary Word documents are intentionally excluded. This repository is a research-data package, not evidence of journal acceptance.

## Scope and repository contents

| Directory | Contents |
| --- | --- |
| [`ws10_13/`](ws10_13/) | WS-10–13 source, original execution log, detuning/tangency/Floquet/thickness CSV tables and checksums. Four original publication PNGs included. |
| `baseline/` | Original constant-mass membrane analysis script, archived console output, load/frequency sweep CSV, and direct transport CSV. |
| `nonlinear_dynamics/` | WS-02–07 script, archived console output, 70-case structural survey, direct splitting results, two trajectory-map NPZ archives, and original Figures 1–4. |
| `continuum/` | Independent finite-thickness/near-incompressible radial audit script; archived console output and original Figure 5. The script reads the COMSOL exports from `comsol/exports/` or its own directory in standalone mode. |
| [`comsol/exports/`](comsol/exports/) | Numerical TXT exports from the equilibrium, eigenfrequency and transient studies. |
| [`comsol/models/`](comsol/models/) | All seven principal native COMSOL `.mph` files. |
| [`SHA256SUMS_recovered.txt`](SHA256SUMS_recovered.txt) | Archived SHA-256 checksums for seven recovered CSV/log files and five original figures, all now deposited. Not a complete repository checksum manifest. |

## Model and baseline parameters

The dimensionless radial membrane equation uses constant radial mass and the voltage law `V(tau) = Vdc + Vac*sin(Omega*tau)`:

```text
lambda'' + zeta*lambda' = P*lambda^2 + 2*V(tau)^2*lambda^3
                         - 2*(lambda - lambda^(-5))/(1-(2*lambda^2+lambda^(-4)-3)/Jm)
```

Baseline: `Jm=30`, `P=1.2`, `Vdc=0.1`, `zeta=0.05`. The continuum transient uses `Vac=0.005`, `Omega=1` and five cycles. The finite-thickness reference has `H/A=0.02`, `A=1 mm`, `H=0.02 mm`, `mu=1 MPa`, `rho=1000 kg/m^3`, relative permittivity 4 and bulk/shear modulus ratio 1000 in the nearly incompressible formulation. The COMSOL exports identify version 6.4.0.429. The pressure and voltage scales and continuum derivations are implemented in the accompanying audit and described in the manuscript.

## Reproduce the calculations

The baseline and nonlinear dynamics scripts retain the recovered source text, with possible line-ending normalization. The continuum script has only a documentation and input-path adjustment to support the repository directory structure, with a standalone same-directory fallback. No scientific expressions or solver settings were changed. The original upload filename `upgrade_all(1).py` is normalized to `upgrade_all.py`. No scientific computations were rerun during repository assembly. The archived results are kept separate from newly generated output. Python 3 with NumPy, SciPy, SymPy and Matplotlib is required; the WS-02–07 log records NumPy 2.3.5. Exact versions for all dependencies were not recorded in the available archive, so `requirements.txt` is a dependency specification rather than a historical environment lockfile.

From the repository root (PowerShell on Windows):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe baseline/upgrade_all.py --out rerun/baseline --grid 16 --periods 12
.\.venv\Scripts\python.exe nonlinear_dynamics/ws_upgrade_verify.py --out rerun/nonlinear_dynamics --grid 32 --cycles 96
Copy-Item -Recurse continuum rerun/continuum
Copy-Item comsol/exports/*.txt rerun/continuum/
.\.venv\Scripts\python.exe rerun/continuum/finite_thickness_audit.py
```

The baseline command uses the script defaults; the archived baseline invocation is not independently recorded. The WS-02–07 command uses the parameters explicitly recorded in its console log. The continuum script writes its outputs next to itself, so it is run from a separate copy to avoid overwriting the archive. On Linux/macOS use `.venv/bin/python` and `cp -r continuum rerun/continuum` followed by `cp comsol/exports/*.txt rerun/continuum/` instead. These are reproduction instructions, not newly executed verification runs; the full trajectory and BVP calculations can be computationally demanding. Use fresh output directories for subsequent reruns.

To reproduce the WS-10–13 calculations independently, run `python ws10_13/ws10_to_ws13_verify.py --out rerun/ws10_13`. See the [stage notes](ws10_13/README.md) for the continuation retry and unresolved branch. These commands can be computationally demanding. The original outputs were not recomputed for this deposit.

To rebuild the original showcase (requires Pillow): `python scripts/build_visuals.py`. No archived capture labels are recomputed.

## Evidence index

The four original WS-10–13 publication figures are deposited in [`ws10_13/`](ws10_13/README.md). See the [figure cross-reference and checksums](ws10_13/README.md#publication-figures-and-integrity) for the mapping to the V3 manuscript.

| Research result | Primary archived evidence |
| --- | --- |
| Constant-mass membrane equation and baseline checks | `baseline/upgrade_all.py`, `baseline/run_output.txt` |
| Baseline parameter sweeps and transport | `baseline/sweeps.csv`, `baseline/transport.csv` |
| Frequency-driven threshold reversal and first-order forcing zero | `nonlinear_dynamics/ws_console_summary.txt`, `nonlinear_dynamics/ws_fig1.png` |
| Second-order coefficient and direct weak-damping splitting tests | `nonlinear_dynamics/ws_console_summary.txt`, `nonlinear_dynamics/ws_direct.csv` |
| Structural survey over material/load parameters | `nonlinear_dynamics/ws_continuation.csv`, `nonlinear_dynamics/ws_fig2.png` |
| Leading-order lobe areas | `nonlinear_dynamics/ws_console_summary.txt`, `nonlinear_dynamics/ws_fig3.png` |
| First-passage and finite-horizon capture labels | `nonlinear_dynamics/ws_maps_0.3.npz`, `nonlinear_dynamics/ws_maps_1.npz`, `nonlinear_dynamics/ws_fig4.png` |
| Thickness, compressibility and continuum comparison | `continuum/finite_thickness_audit.py`, `continuum/finite_thickness_audit_summary.txt`, `continuum/ws_fig5_thickness_audit.png` |
| Detuning, direct tangencies, comparator proof and finite-thickness continuation | [`ws10_13/ws10_to_ws13_summary.txt`](ws10_13/ws10_to_ws13_summary.txt), [`ws10_13/`](ws10_13/) |
| COMSOL mesh/time-step sensitivity | TXT files in [`comsol/exports/`](comsol/exports/) |

### Interpretation and limitations

- WS-10–13 tangencies are finite-time BVP local branch solutions, not certified infinite-time or globally minimal thresholds. The sixth damping case has an unresolved competing phase branch. The all-six scaling fit misses the requested exponent interval; the weakest-three fit supports the asymptotic trend. The extrapolated ratio intercept is descriptive, not proof. The shell homoclinic continuation is an incompressible radial-model prediction, not independent COMSOL global-dynamics verification. The comparator study rules out a claim of Gent-exclusive cancellation or reversal across oscillator families.

- The nominal frequency reversal (about 0.346607) and left forcing zero (about 2.693532) are numerical roots found in bounded search intervals. The second-order square-root damping scaling is a weak-perturbation result, not a validated finite-amplitude threshold at the baseline damping of 0.05. Failed and unresolved direct tests remain in the original records.
- Lobe areas are leading-order integrals rather than exact full-map lobe areas. Capture labels are finite-horizon classifications at 12, 48 and 96 cycles; they do not prove asymptotic capture or fractality. The 4096 primary launches cover two frequencies, two starting wells and 32-by-32 phase/energy grids.
- The continuum audit compares local radial equilibrium and breathing response, not global homoclinic transport. The correct refined right-branch dimensionless frequency is 1.9233090692316537, as recorded in the original COMSOL export.
- Finite thickness and isochoric Gent compressibility explain most of the static/modal discrepancy; the archived independent radial comparison at bulk/shear ratio 1000 has relative residuals below 0.0033% for the four equilibrium/modal quantities. The full nonlinear compressible transient was not verified. Damping sensitivity is a linearized diagnostic, not proof of a COMSOL configuration error.
- The two-level mesh/time-step comparisons are sensitivity checks, not formal convergence-order estimates. Exports do not independently prove model configuration or mesh count; native models are needed to inspect those settings. Some original export headers use the transient model filename even for stationary/eigenfrequency data; these headers have not been edited.

## Data format and provenance

CSV files retain their original headers. The NPZ trajectory maps can be opened using `numpy.load(path, allow_pickle=False)`; arrays are named `times`, `labels`, `horizons`, `omega` and `vac`. First-passage times are measured in forcing cycles, with nonfinite values marking censored crossings. Labels are `-1` unresolved, `0` left and `1` right. Consult the generating script for initial-condition construction and label criteria. COMSOL TXT files use `%` header/comment lines; the remaining columns are whitespace-delimited numerical data. The uploaded TXT exports retain the numerical text and headers; line endings may be normalized during transfer.

## Citation and release

The complete research reproducibility archive corresponding to the V3 manuscript is publicly available as [release v1.2.0](https://github.com/Pavankreative/Gent-Balloon-Nonlinear-Dynamics/releases/tag/v1.2.0), published on 2 December 2026.

The release corresponds to commit `99db45bfe2ac30a90c48fb21f76375d3b810681a` and includes the original archive and the extended detuning, manifold-tangency, comparator and finite-thickness investigations.

For reproducibility, cite release v1.2.0 or its associated commit. Earlier releases are retained for version history; v1.1.0 preserves the pre-extension archive. No DOI or journal acceptance is claimed.

## Licensing

Original Python source code is available under the [MIT License](LICENSE-CODE). Author-owned research data, execution records, scientific figures, showcase assets and author-created COMSOL model content are available under [CC BY 4.0](LICENSE-DATA.md), subject to the rights and third-party exclusions stated there. See the [license scope](LICENSE.md). COMSOL Multiphysics remains proprietary software; a compatible licensed installation is needed to open and recompute the native models.
