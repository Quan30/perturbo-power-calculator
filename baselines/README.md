# Bundled baselines

Each folder is the app-sized part of one of the **locked canonical manuscript fits**: PerTurbo
**2.0.0rc13, commit `39462f9`** (`LOCK.json` of 29 Nov 2026, shared by Logan), fitted on the full
screen. The app reads them directly (`utils_analysis/perturbo_bundle.py`); it never refits.

| Folder | Screen (LOCK.json id) | Fit | Baseline cells | Genes | Source fitted.h5mu SHA-256 |
|---|---|---|---|---|---|
| `gasperini_atscale_rc13/` | Gasperini et al. 2019 at-scale, high MOI (`gasperini-k562`) | all-cells; covariates `total_umis`, `percent_mito`, batch `prep_batch` | 207,324 | 13,135 | `dff9c8a5…eeb8` |
| `replogle_gwps_rc13/` | Replogle et al. 2022 K562 genome-wide, low MOI (`replogle-k562-gwps`) | control-anchored; batch `gem_group` | 75,328 controls | 8,248 | `dc139c44…dfa0` |
| `replogle_k562_essential_rc13/` | Replogle et al. 2022 K562 essential, low MOI; **labelled comparison only** in Analysis 2 (`replogle-k562-essential`) | as GWPS | 10,691 controls | 8,563 | `9a3390c4…0214` |

Each folder has `metadata.json`, `control_fit.npz` (`beta_0`, `theta`, `covariate_coef`, baseline size
factors), `gene_symbols.csv`, `expression_reference.csv/.json` (each gene's mean UMIs per cell at 1x
depth over the baseline cells, audit H3) and `provenance.json` (version, commit, source file and
SHA-256, the LOCK.json record). How they were made:

- **K562 essential:** from the locked `fitted.h5mu` (checksum verified) with
  `scripts/rc13/fitted_to_calculator_bundle.py`; mean expression computed by the calculator's
  fitted-MuData reader.
- **Gasperini, GWPS:** their `fitted.h5mu` files were not yet on the shared Drive (30 Nov), so they come
  from Logan's compact exports of the same locked fits (`calculator_inputs_39462f9/baselines/*.npz`, tied
  to the fitted file by SHA-256) with `scripts/rc13/compact_to_calculator_bundle.py`. Setup and per-cell
  covariates come from the rc12 fit of the same screen, after checking identical genes and identical
  baseline cells (identical size factors); mean expression by `scripts/rc12/write_expression_reference.py`.

**Relation to the rc12 fits used before 30 Nov** (and by the rc12 simulations, whose provenance
records them): Gasperini is the same baseline (Logan reused the full-data rc12 stage one; beta_0
differs by at most 6e-5, mean expression identical). GWPS and K562 essential differ slightly
(beta_0 r = 0.9996, log theta r = 0.991; mean expression median ratio 1.000, 98 % of genes within ±4 %).
