# Gent Balloon — V3 research reproducibility archive v1.2.0

This release is the reproducibility snapshot associated with the V3 manuscript prepared for Communications in Nonlinear Science and Numerical Simulation (CNSNS). It retains the complete v1.1.0 baseline and adds WS-10–13.

## Deposited extension

- Original self-contained WS-10–13 Python source and full numerical console summary.
- Five extracted CSV tables: nine detuning cases, six lower/local tangency solutions, fourteen Floquet cases, five shell thicknesses, and two sensitivity refinements.
- Four original 1000-dpi publication figures and SHA-256 checksums; the six original source/log/figure files match their V3 package Git blob hashes.
- Updated README and illustrative data-driven visual sequences.

## Findings and limitations

The simple left-loop forcing zero is numerically resolved near 2.693532170811, with derivative approximately -0.088461187767. Nine finite-time BVP detuning cases test the leading asymptotic envelope. The weakest-three log-log exponent is 0.48440977; the all-six exponent 0.46900252 is outside the specified acceptance interval. The competing phase branch at damping 1e-6 remains unresolved. These are finite-time local branch calculations, not certified infinite-time or globally minimal tangencies.

The comparator analysis demonstrates that cubic electrical coupling can produce forcing cancellation without Gent locking; reversal also occurs in the matched asymmetric polynomial comparator. The five incompressible radial-shell cases exhibit thickness-dependent reversal and second-order splitting, with cancellation sensitivity near -0.3297 at zero thickness. The existing COMSOL comparison supports local static/modal quantities, not global homoclinic dynamics. No new FEM or full nonlinear compressible transient verification is claimed.

## Reproduction and citation

See ws10_13/README.md and the root README. Use this release and its associated commit when citing the V3 research data. No DOI or journal acceptance is claimed. The manuscript and supplementary Word files are intentionally excluded. MIT code and CC BY 4.0 research-material licensing remain in place, subject to third-party exclusions.

No numerical results, original source scripts or scientific figures were changed in preparing this release.
