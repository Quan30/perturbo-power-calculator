# Frozen Figure 5 source tables

Copies of `source_data/` tables written by `scripts/figure5/make_figure5.py` for the 18 Dec 2026 build
(`Data/perturbo_rc12_runs/figure5_draft_18dec`, calculator commit `6e5892c`). `tests/test_app_vs_figure5.py` runs the
three app pages with the paper's settings and checks that the tables in each page's report equal these
(Luca's 16 Dec review: "check the app against frozen tables").

| file | panel | app page and report table |
|---|---|---|
| b_design_grid.csv | b | Compare screen designs: every simulated design, power and cost |
| c_expression_quintiles.csv | c | Compare screen designs: average power by expression quintile |
| d_power_vs_effect_size.csv | d | Compare screen designs: average power vs assumed effect |
| b_c_d_planted_effects.csv | b–d | Compare screen designs: every true effect, original and recommended design |
| e_f_locus_genes_with_observed.csv | e–f | Estimate cis power: every gene in the window, original and recommended |
| g_gene_set_genes.csv | g | Estimate trans power: every gene of the set, original and recommended |
| i_gene_set_test_power.csv | i | Estimate trans power: gene-set test power curves |
| i_gene_set_test_real_screen.csv | i | Estimate trans power: gene-set test on the real calls |
| i_gene_set_test_reference_sets.csv | i | Estimate trans power: reference sets on the real calls |

If a deliberate change moves a number, rebuild the figure, check the change, and copy the new tables here.
