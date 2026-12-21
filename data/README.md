# Bundled data

Everything the app needs is included, so it runs offline right after installation. Raw single-cell datasets are
**not** included: give your own screen as PerTurbo's `fitted.h5mu`, or a raw `.h5ad`/`.h5mu` to fit (Data Setup).

## `baselines/`: reference fits

PerTurbo 2.0.0rc13 (commit `39462f9`) fits of three public K562 screens, read by Analyses 1–2 and Data Setup. Each
folder holds the control fit (`control_fit.npz`, `metadata.json`: baseline mean `beta_0`, dispersion `theta`, size
factors and covariates), `gene_symbols.csv`, `expression_reference.csv` (each gene's mean UMIs per cell in the screen)
and `provenance.json` (PerTurbo version and commit, command, checksum of the fitted file). See `baselines/README.md`.

| Folder | Screen | Genes |
|---|---|---|
| `gasperini_atscale_rc13/` | Gasperini *et al.* 2019, K562 enhancer screen, high MOI (GEO GSE120861, at-scale; 207,324 cells) | 13,135 |
| `replogle_gwps_rc13/` | Replogle *et al.* 2022, K562 genome-wide Perturb-seq, low MOI | 8,248 |
| `replogle_k562_essential_rc13/` | Replogle *et al.* 2022, K562 essential-gene screen, low MOI (labelled comparison) | 8,563 |

## `artifacts/`: simulation results, power models and reference tables

| File(s) | Used by | Content |
|---|---|---|
| `fig6_rc12_grid_summary.csv`, `fig6_rc12_pair_power.parquet`, `fig6_rc12_provenance.json` | Analysis 3, Figure 5b–d | Repeated PerTurbo 2.0.0rc12 simulations of the screens at every design: Gasperini cis, 42 designs (25–1,000 cells per guide × 5K–100K UMIs per cell), 500 planted true effects among 17,156 tested enhancer–gene pairs, 20 screens per design; Replogle genome-wide trans, 31 designs |
| `fig6_rc12_effect_anchors.csv`, `fig6_rc12_effect_anchor_pairs.csv.gz` | Analysis 3, Figure 5d | The same Gasperini design simulated at 10, 20 and 50 % decreases (the circles in d), overall and per planted pair |
| `fig6_rc12_regulon_*` | Analysis 2, Figure 5 supplement d, h | Regulon simulations in the genome-wide and essential screens: every target of a CollecTRI regulon changed together, 50 screens per design |
| `engine_rc12_gasperini_pairs.parquet`, `engine_rc12_gasperini_provenance.json` | Analysis 1, Figure 5d curves, e–f | Training table of the cis power model: PerTurbo 2.0.0rc13 simulations of every Gasperini gene (one enhancer with 2 guides; 50–2,000 cells per guide, 0.5–2× depth, 10/25/50 % decreases and increases) |
| `engine_rc12_replogle_pairs.parquet`, `engine_rc12_replogle_provenance.json` | Analysis 2, Figure 5g–i | Training table of the gene-set power model (rc12 genome-wide regulon simulations; 50–800 cells per perturbation, 0.5–2× depth) |
| `allgene_rc12_*` | Analysis 1 (context) | Per-gene cis power of every Gasperini gene at a 35 % decrease (all-gene simulations, 50 screens per design) |
| `analysis3_*_like_rc11*` | fallback only | Earlier rc11 design grids, used only if the tables above are missing |
| `GSE120861_gene_gRNAgroup_pair_table.at_scale.txt.gz` | Analysis 1 | Gasperini enhancer (guide group)–gene pairs with coordinates, from GEO GSE120861 |
| `gasperini_gene_models.parquet`, `gasperini_element_coverage.csv` | Analysis 1, Figure 5e–f | Gene models and per-enhancer coverage (cells per guide) for the locus view |
| `gene_detection_summary.parquet` | Analysis 1 | Per gene: number and fraction of Gasperini cells with ≥ 1 count |
| `gasperini_rc13_observed_cis.parquet` (+ rc12) | Analysis 1 | Observed cis results of the real screen (the reference fit), shown beside predicted power |
| `gasperini_rc13_x952_effects.csv.gz` | Analysis 2, Figure 5h–i | Observed effects of the two GATA1-enhancer guide groups (chrX.952) on every tested gene |
| `regulon_observed_*` | Analysis 2 | Observed recovery of each regulon in the real screens |
| `figure5_validation/` | Figure 5 legend (d, g–h) | Summaries of two checks that need the full simulation runs: panel d under one detection rule, and the gene-set model simulated directly on Gasperini (see its README) |

Each `.json` next to a table records how it was made. In the public repository, provenance files name the run
folders of the simulations as `<perturbo_rc12_runs>/...`: those runs are not part of the repository (they are large);
the tables keep their results. `fig6_*` and `engine_rc12_*` are historical file names: the figure is Figure 5 of the
manuscript, and the Gasperini model was rebuilt with rc13.

## `data/`: gene sets for Analysis 2

| File | Content |
|---|---|
| `collectri_programs.tsv` | Human CollecTRI regulons (Müller-Dott *et al.* 2023) from OmniPath: TF–target pairs, self-edges and blank IDs removed, complexes kept, no sign or evidence filter |
| `collectri_raw_2026-10-28.tsv`, `collectri_provenance.json` | The raw OmniPath export (download date 2026-10-28) and its URL and SHA-256 checksum |
| `K562_M2Kb_replogle_programs.parquet` | K562 TF → target programs: genes with a TF ChIP-seq peak (ReMap 2022) within 2 kb of the promoter that are expressed in K562 (ENCODE RNA-seq), for TFs perturbed in Replogle *et al.* 2022 |
| `examples/` (development copy only) | A small Replogle subset for testing fits; the public repository uses `examples/user_screen/` instead |
