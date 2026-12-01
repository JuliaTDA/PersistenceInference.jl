# Changelog

## Unreleased — independent JuliaTDA forks (3 October 2026)

* Switch persistence dependencies and imports to TDARipserer / TDAPersistenceDiagrams with independent UUIDs and version series.


Notable changes to PersistenceInference are recorded here.

## Unreleased

- Run permutation replicates with bounded parallel workers while preserving seeded order and results.

- Add simultaneous finite-grid mean landscape/Betti confidence bands with Gaussian
  multiplier and empirical bootstrap calibration, including studentization.
- Add maximum-persistence Monte Carlo significance under an explicit global null
  and paired-sample HSIC independence tests.
- Center owned HSIC Gram matrices in place and sum permutation products in
  bounded panels, retaining the dense reduction order.
- Add worked examples, analytical reference tests, and seeded coverage/type-I-error
  simulations with reported Monte Carlo uncertainty.

- Prepare the package for its first General registry release.
- Add an MIT license and Aqua quality checks.
- Add bootstrap confidence radii, significant-feature selection, and
  permutation tests for persistence diagrams.
