#!/usr/bin/env python
"""Vignette 1 (Analysis 1): which genes near an enhancer could a Gasperini-like screen detect?

Default: the PPP2R5A locus of Figure 6g (enhancer chr1.11573_top_two), the web page's defaults
(35 % decrease, 200 cells per guide, the real screen's depth, 80 % target power, 1 Mb window).
Writes the nearby-gene table, the locus view (predicted power + the real screen's measured effects
and hits), power vs cells and vs depth, and summary.json.

    python scripts/vignettes/a1_enhancer_locus.py --out vignette_outputs/a1
    python scripts/vignettes/a1_enhancer_locus.py --config figure5 --out vignette_outputs/figure5/a1   # Figure 5e-f

With --config, every setting comes from configs/<name>.json and the original/recommended designs from
utils_analysis.figure5_example (as the figure and the app); locus_both_designs.csv is Figure 5f's source table.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from _common import REPO, out_dir, report, write_figure, write_summary, write_table

from services import charts  # noqa: E402
from utils_analysis.analysis1 import (  # noqa: E402
    evaluate_cis_element, fraction_powered_vs_cells, fraction_powered_vs_depth, locus_download_table, summarize_cis_power,
)
from utils_analysis.engines import default_engine, power_definition  # noqa: E402
from utils_analysis.observed import standardize_observed_results  # noqa: E402
from utils_analysis.reference_data import (  # noqa: E402
    GASPERINI_GENOME_BUILD, build_gasperini_cis_reference, expression_basis, reference_depth_counts,
)

ARTIFACTS = REPO / "artifacts"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="vignette_outputs/a1_enhancer_locus")
    p.add_argument("--element", default="chr1.11573_top_two")
    p.add_argument("--effect-percent", type=float, default=35)
    p.add_argument("--direction", choices=("decrease", "increase"), default="decrease")
    p.add_argument("--cells-per-guide", type=int, default=200)
    p.add_argument("--depth", type=float, default=1.0, help="multiple of the real screen's depth (0.5-2)")
    p.add_argument("--target-power", type=float, default=0.8)
    p.add_argument("--window-kb", type=float, default=1000)
    p.add_argument("--min-detection-percent", type=float, default=0)
    p.add_argument("--baseline", default=str(REPO / "baselines" / "gasperini_atscale_rc13"))
    p.add_argument("--observed", default=str(ARTIFACTS / "gasperini_rc13_observed_cis.parquet"),
                   help="observed cis results for the colours and stars: a results table or a PerTurbo fitted.h5mu ('' for none)")
    p.add_argument("--observed-q", type=float, default=0.1)
    p.add_argument("--config", default=None,
                   help="named configuration (configs/<name>.json, e.g. figure5): the paper's example, for its original and "
                        "recommended designs; overrides the settings above")
    a = p.parse_args()
    folder = out_dir(a.out)
    designs = None
    if a.config:
        from utils_analysis import figure5_example as fx
        cfg = fx.load(a.config)
        c = cfg["cis"]
        designs = fx.all_designs(cfg)["cis"]
        a.element, a.effect_percent, a.direction = c["element"], float(c["effect_percent"]), c["direction"]
        a.window_kb, a.min_detection_percent = c["window_bp"] / 1000.0, float(c["min_detection_percent"])
        a.target_power, a.baseline = float(cfg["target_power"]), cfg["baseline"]["abs_path"]
        a.observed, a.observed_q = str(REPO / c["observed"]), float(c["observed_q"])
        a.cells_per_guide, a.depth = designs["original"]

    reference = build_gasperini_cis_reference(
        pair_table_path=ARTIFACTS / "GSE120861_gene_gRNAgroup_pair_table.at_scale.txt.gz",
        baseline_path=a.baseline, detection_path=ARTIFACTS / "gene_detection_summary.parquet")
    engine = default_engine("gasperini")
    depth_counts = reference_depth_counts(a.baseline)
    calc = dict(window_bp=a.window_kb * 1000.0, effect_percent=a.effect_percent, depth_multiplier=a.depth,
                target_power=a.target_power, min_detection_fraction=a.min_detection_percent / 100.0, direction=a.direction)
    result = evaluate_cis_element(reference=reference, element=a.element, cells_per_guide=a.cells_per_guide, model=engine, **calc)
    if result.empty:
        raise SystemExit(f"No annotated genes within {a.window_kb:g} kb of {a.element}")
    if designs is not None:          # the figure's table: both designs, observed q-values from the same file
        both = {name: evaluate_cis_element(reference=reference, element=a.element, cells_per_guide=cells, model=engine,
                                           **{**calc, "depth_multiplier": depth}) for name, (cells, depth) in designs.items()}
        obs_raw = pd.read_parquet(a.observed, columns=["element", "gene", "effect_lfc", "q_value"])
        obs_raw = obs_raw.loc[obs_raw["element"].astype(str).eq(a.element)].drop_duplicates("gene")
        write_table(fx.locus_table(both, obs_raw), folder, "locus_both_designs")
    summary = summarize_cis_power(result, a.target_power)

    observed = None
    if a.observed:
        if a.observed.endswith(".h5mu"):        # a PerTurbo fitted.h5mu: its own effects table (q_cis when declared)
            from utils_analysis.perturbo_fitted import read_fitted_effects
            obs = standardize_observed_results(read_fitted_effects(a.observed))
        else:
            obs = standardize_observed_results(pd.read_parquet(a.observed) if a.observed.endswith(".parquet") else pd.read_csv(a.observed))
        obs = obs.loc[obs["element"].eq(a.element)]
        if len(obs):
            observed = pd.DataFrame({"gene": obs["gene"], "effect_log2fc": obs["effect_lfc"] / np.log(2),
                                     "significant": obs["q_value"].lt(a.observed_q)})
            result = result.merge(observed.rename(columns={"significant": f"observed_q_lt_{a.observed_q:g}"}),
                                  on="gene", how="left")

    table = locus_download_table(result, {
        "genome_build": GASPERINI_GENOME_BUILD, "window_bp": calc["window_bp"], "direction": a.direction,
        "target_power": a.target_power, "cells_per_guide": a.cells_per_guide, "depth_multiplier": a.depth,
        "expected_counts_per_cell": a.depth * depth_counts, "baseline": a.baseline,
        "reference_expression_basis": expression_basis(a.baseline),
        "power_definition": power_definition("gasperini")})
    write_table(table, folder, "nearby_genes")
    write_figure(charts.locus_track_chart(result, target_power=a.target_power, element_label=a.element, observed=observed),
                 folder, "locus_view")

    support = engine.support
    cell_grid = np.unique(np.round(np.geomspace(support["cells"][0], support["cells"][1], 12)).astype(int))
    depth_grid = np.unique(np.round(np.geomspace(support["depth"][0], support["depth"][1], 9), 2))
    args = (reference, a.element, calc["window_bp"], a.effect_percent)
    cells = fraction_powered_vs_cells(*args, cell_grid, a.depth, a.target_power, calc["min_detection_fraction"], a.direction, engine)
    depth = fraction_powered_vs_depth(*args, a.cells_per_guide, depth_grid, a.target_power, calc["min_detection_fraction"], a.direction, engine)
    write_table(cells, folder, "power_vs_cells"); write_table(depth, folder, "power_vs_depth")
    write_figure(charts.curve_chart(cells, "cells_per_guide", "Cells per guide", ylabel="Genes reaching the target power",
                                    log_x=True, current_x=a.cells_per_guide, noun="genes"), folder, "power_vs_cells")
    write_figure(charts.curve_chart(depth, "depth_multiplier", "Expected counts per cell", ylabel="Genes reaching the target power",
                                    unit="counts per cell", x_scale=depth_counts, current_x=a.depth * depth_counts, noun="genes"),
                 folder, "power_vs_depth")

    powered = result.loc[result["status"].eq("powered"), "gene_symbol"].tolist()
    hits = observed.loc[observed["significant"], "gene"].map(dict(zip(result["gene"], result["gene_symbol"]))).dropna().tolist() if observed is not None else []
    out = {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in summary.items()}
    out.update({"powered_genes": powered, "observed_hits": hits})
    from _common import baseline_provenance, file_sha256
    from utils_analysis.engines import engine_provenance
    provenance = {"fit": baseline_provenance(a.baseline), "power_model": engine_provenance("gasperini"),
                  "config": fx.provenance(cfg) if a.config else None,
                  "designs": {k: {"cells_per_guide": v[0], "depth": v[1]} for k, v in designs.items()} if designs else None,
                  "observed_results": {"file": Path(a.observed).name, "sha256": file_sha256(a.observed)} if a.observed else None,
                  "denominator": "evaluated genes in the window (absent, filtered and not-estimated genes excluded)"}
    write_summary(out, folder, vignette="a1_enhancer_locus", settings=vars(a), provenance=provenance)
    report(folder, [f"{a.element}: {summary['n_powered']} of {summary['n_evaluable']} evaluated nearby genes reach "
                    f"{a.target_power:.0%} power for a {a.effect_percent:g}% {a.direction} at {a.cells_per_guide} cells per guide.",
                    f"Powered: {', '.join(powered) or 'none'}. Significant in the real screen: {', '.join(hits) or 'none'}."])


if __name__ == "__main__":
    main()
