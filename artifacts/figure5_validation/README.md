# Figure 5 validation summaries

Small result tables of two checks that need the full simulation runs (not in the repository). `make_figure5.py` writes
their numbers into the Figure 5 legend and copies these folders into its output folder when the output folder does not
already hold a newer run of the check.

- `validation_cis_model_same_rule/`: panel d, direct simulations vs the cis model under one detection rule
  (`scripts/figure5/cis_model_same_rule.py`).
- `validation_gene_set_model/`: panels g–h, the gene-set power model checked by simulating the GATA1 targets directly
  in the Gasperini screen (`scripts/figure5/gene_set_model_check.py`).

Copied from the 18 Dec 2026 Figure 5 build (plots left out; rerun the scripts to draw them).
