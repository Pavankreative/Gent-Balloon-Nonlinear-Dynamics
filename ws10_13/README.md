# WS-10–13: frequency detuning, mechanism isolation and thickness

The original independent verification script and assembled console log are deposited unchanged. The CSVs in this folder are literal tabulations of selected numerical rows in the log (at its printed precision); no simulation was rerun and no missing branch has been imputed. `nan` in the competing-branch field at damping 1e-6 denotes unresolved continuation. The Floquet audit contains 14 distinct parameter combinations. WS-12 comparator results and bounded root searches are retained in full in the log.

## Reproduction

From the repository root, install `requirements.txt`, then run `python ws10_13/ws10_to_ws13_verify.py --out rerun/ws10_13`. This is a computationally demanding run. The original archived summary combines the first full run, a separate continuation retry and a Floquet audit. The `--section retry` option resolves the lower branch of the sixth damping case; the competing branch was unresolved. The assembly option expects original stage logs; those separate logs are not part of this deposit. Do not overwrite the archived outputs.

## Interpretation

The BVP uses finite-time Dirichlet endpoint matching, not an infinite-time manifold certification. The all-six scaling exponent is 0.46900252 (outside 0.48–0.52); the weakest-three exponent is 0.48440977. The ratio intercept 0.99773715 is a descriptive extrapolation. The shell continuation is an incompressible radial prediction, not independent FEM verification. Cubic coupling produces forcing cancellation in the shifted symmetric comparator; threshold reversal is also found in the asymmetric polynomial comparator. The Gent mechanism is not unique across oscillator families.

The four original 1000-dpi scientific PNGs are available in the author's V3 package; binary deposit to this repository is pending. The README showcase uses visualizations derived from the printed numerical results, not replacements for the publication figures.
