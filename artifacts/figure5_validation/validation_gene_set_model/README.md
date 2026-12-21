# Gene-set power model checked directly on Gasperini (PerTurbo v2.0.0rc13)

Run: `<perturbo_rc12_runs>/grids/gasperini_geneset_gata1_rc13`. Model predictions: `<perturbo_rc12_runs>/figure5_draft/source_data/g_gene_set_genes.csv`. Detection: BH q < 0.1 within the 65 targets (set rule, the model's own) or over every pair tested in the screen (family rule).

| design | screens | model mean power | simulated, set rule | simulated, family rule | expected calls, model | calls per screen, set rule | targets ≥ 80 %, model / simulated | mean abs error per target (points) | largest (points) |
|---|---|---|---|---|---|---|---|---|---|
| original | 20 | 81.4 % | 95.8 % | 75.5 % | 52.9 | 62.3 | 40 / 61 | 14.9 | 42.7 |
| recommended | 20 | 90.6 % | 98.8 % | 89.9 % | 58.9 | 64.2 | 57 / 64 | 8.9 | 30.9 |

By expression quintile (mean power, set rule): `by_expression.csv`; per target: `per_gene.csv`.
Null elements (50 non-targeting, every gene): p < 0.05 in 5.0 %, 5.0 % of tests.
