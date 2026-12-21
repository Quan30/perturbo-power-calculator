#!/usr/bin/env python
"""Vignette 2 (Analysis 2): how much of a transcription factor's regulon could a Replogle-like screen detect?

Default: GATA1's CollecTRI regulon on the genome-wide Replogle (GWPS) baseline, with the web page's
defaults (50 % decrease, 200 cells per target, the real screen's depth, 80 % target power, targets
with at least 0.1 UMIs per cell). Writes the per-target table, power vs cells and depth, the regulon
overview row and per-target simulated power (Figure 6 / S4 simulations), the observed recovery in the
real screens (Figure 6i), and summary.json.

    python scripts/vignettes/a2_target_program.py --out vignette_outputs/a2
    python scripts/vignettes/a2_target_program.py --config figure5 --out vignette_outputs/figure5/a2   # Figure 5g-h

With --config, every setting comes from configs/<name>.json (Figure 5: GATA1 CollecTRI targets on the Gasperini fit,
20 % decrease) and the original/recommended designs from utils_analysis.figure5_example (as the figure and the app);
targets_both_designs.csv and observed_calls.csv are Figure 5g-h's source tables, set_test_power.csv and
set_test_real_screen.csv Figure 5i's (the gene-set test; 20,000 simulated screens per point, about a minute).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _common import REPO, out_dir, report, write_figure, write_summary, write_table

from services import charts  # noqa: E402
from utils_analysis import fig6  # noqa: E402
from utils_analysis.analysis2 import (  # noqa: E402
    evaluate_target_program, fraction_powered_program_vs_cells, fraction_powered_program_vs_depth, match_target_genes,
    summarize_target_program,
)
from utils_analysis.collectri import collectri_targets  # noqa: E402
from utils_analysis.engines import default_engine  # noqa: E402
from utils_analysis.reference_data import load_gene_reference  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="vignette_outputs/a2_target_program")
    p.add_argument("--tf", default="GATA1")
    p.add_argument("--targets", default=None, help="file with one gene per line instead of the CollecTRI regulon")
    p.add_argument("--effect-percent", type=float, default=35)
    p.add_argument("--direction", choices=("decrease", "increase"), default="decrease")
    p.add_argument("--cells-per-target", type=int, default=200)
    p.add_argument("--depth", type=float, default=1.0, help="multiple of the real screen's depth (0.5-2)")
    p.add_argument("--target-power", type=float, default=0.8)
    p.add_argument("--min-expression", type=float, default=0.1, help="mean UMIs per cell")
    p.add_argument("--baseline", default=str(REPO / "baselines" / "replogle_gwps_rc13"))
    p.add_argument("--config", default=None,
                   help="named configuration (configs/<name>.json, e.g. figure5): the paper's example, for its original and "
                        "recommended designs; overrides the settings above")
    a = p.parse_args()
    folder = out_dir(a.out)
    designs, cfg = None, None
    if a.config:
        from utils_analysis import figure5_example as fx
        cfg = fx.load(a.config)
        t = cfg["trans"]
        designs = fx.all_designs(cfg)["trans"]
        a.tf, a.targets, a.effect_percent, a.direction = t["tf"], None, float(t["effect_percent"]), t["direction"]
        a.min_expression, a.target_power = float(t["min_expression"]), float(cfg["target_power"])
        a.baseline = cfg["baseline"]["abs_path"]
        a.cells_per_target, a.depth = designs["original"]

    if a.targets:
        targets = [g.strip() for g in open(a.targets) if g.strip()]
    else:
        targets = collectri_targets(pd.read_csv(REPO / "data" / "collectri_programs.tsv", sep="\t"), a.tf)
    reference = load_gene_reference(a.baseline)
    match = match_target_genes(targets, reference)
    engine = default_engine(cfg["trans"]["power_model"] if cfg else "replogle")
    result = evaluate_target_program(match.matched, effect_percent=a.effect_percent, cells_per_guide=a.cells_per_target,
                                     depth_multiplier=a.depth, target_power=a.target_power,
                                     min_reference_expression=a.min_expression, direction=a.direction, model=engine)
    summary = summarize_target_program(result, a.target_power, n_requested=len(targets),
                                       n_matched_before_filter=len(match.matched), n_unmatched=len(match.unmatched),
                                       n_ambiguous=len(match.ambiguous))
    write_table(result, folder, "targets")
    if designs is not None:          # the figure's tables: per-target power at both designs, observed calls of the guide groups
        both = {name: evaluate_target_program(match.matched, effect_percent=a.effect_percent, cells_per_guide=cells,
                                              depth_multiplier=depth, target_power=a.target_power,
                                              min_reference_expression=a.min_expression, direction=a.direction, model=engine)
                for name, (cells, depth) in designs.items()}
        write_table(pd.concat([r.assign(design=k) for k, r in both.items()]), folder, "targets_both_designs")
        eligible = set(both["original"].loc[both["original"]["power"].notna(), "gene_id"].astype(str))
        effects = pd.read_csv(REPO / cfg["trans"]["observed"])
        write_table(fx.observed_set_calls(effects, cfg["trans"]["guide_groups"], eligible, float(cfg["trans"]["observed_q"])),
                    folder, "observed_calls")
        programs = pd.read_csv(REPO / "data" / "collectri_programs.tsv", sep="\t")
        write_table(fx.simple_set_test(cfg, match, designs, engine, reference), folder, "set_test_simple")   # Figure 5i as drawn
        settest = fx.set_test(cfg, effects, match, designs, engine, programs, reference)   # Figure 5i check on real calls
        write_table(settest["curve"], folder, "set_test_power")
        write_table(settest["real"], folder, "set_test_real_screen")
        write_table(settest["reference"], folder, "set_test_reference_sets")

    support = engine.support
    cell_grid = np.unique(np.round(np.geomspace(support["cells"][0], support["cells"][1], 12)).astype(int))
    depth_grid = np.unique(np.round(np.geomspace(support["depth"][0], support["depth"][1], 9), 2))
    common = dict(effect_percent=a.effect_percent, target_power=a.target_power,
                  min_reference_expression=a.min_expression, direction=a.direction, model=engine)
    cells = fraction_powered_program_vs_cells(match.matched, cells_values=cell_grid, depth_multiplier=a.depth, **common)
    depth = fraction_powered_program_vs_depth(match.matched, cells_per_guide=a.cells_per_target, depth_values=depth_grid, **common)
    write_table(cells, folder, "power_vs_cells"); write_table(depth, folder, "power_vs_depth")
    write_figure(charts.curve_chart(cells, "cells_per_guide", "Cells per target", ylabel="Targets reaching the target power",
                                    unit="cells per target", log_x=True, current_x=a.cells_per_target, noun="targets"),
                 folder, "power_vs_cells")
    write_figure(charts.curve_chart(depth, "depth_multiplier", "Sequencing depth (x the real screen)",
                                    ylabel="Targets reaching the target power", unit="x depth",
                                    current_x=a.depth, noun="targets"), folder, "power_vs_depth")

    extra = {}
    # The built-in regulon simulations and observed recovery describe a CollecTRI regulon in the Replogle screens,
    # so they are added only for that case, not for your own target list.
    if fig6.available(REPO / "artifacts") and not a.targets and not a.config:   # Replogle regulon simulations only
        data = fig6.load(REPO / "artifacts")
        for screen in fig6.REGULON_SCREENS:
            table = fig6.regulon_table(fig6.regulon_overview_rows(data, screen), screen, "median_power")
            if a.tf in table.index:
                extra[f"regulon_median_power_{screen}"] = {int(c): float(v) for c, v in table.loc[a.tf].items()}
                write_table(fig6.regulon_targets(data["regulon_pairs"], screen, a.tf).reset_index(), folder,
                            f"regulon_simulation_{screen}")
            if screen == "gwps":
                write_figure(charts.regulon_heatmap_chart(table, metric_label="median power of the targets", highlight=a.tf,
                                                          n_targets=table.attrs.get("n_targets")), folder, "regulon_overview_gwps")
        observed = fig6.observed_recovery(data.get("regulon_observed", pd.DataFrame()), a.tf)
        if len(observed):
            write_table(observed, folder, "observed_recovery")
            extra["observed_recovery"] = {r["screen"]: f"{int(r['n_called'])}/{int(r['n_eligible'])} at {int(r['cells'])} cells"
                                          for _, r in observed.iterrows()}

    out = {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in summary.items()}
    from _common import baseline_provenance, file_sha256
    from utils_analysis.engines import engine_provenance
    provenance = {"fit": baseline_provenance(a.baseline), "power_model": engine_provenance(cfg["trans"]["power_model"] if cfg else "replogle"),
                  "config": fx.provenance(cfg) if cfg else None,
                  "designs": {k: {"cells_per_guide": v[0], "depth": v[1]} for k, v in designs.items()} if designs else None,
                  "target_list": "CollecTRI regulon" if not a.targets else {"file": a.targets, "sha256": file_sha256(a.targets)},
                  "denominator": "eligible targets: in the fit, >= min expression, inside the simulated designs"}
    if extra:
        provenance["regulon_simulations"] = {"file": "fig6_rc12_regulon_summary.csv",
                                             "sha256": file_sha256(REPO / "artifacts" / "fig6_rc12_regulon_summary.csv")}
    write_summary({**out, **extra}, folder, vignette="a2_target_program", settings=vars(a), provenance=provenance)
    name = "Your target list" if a.targets else a.tf
    report(folder, [f"{name}: {summary['n_powered']} of {summary['n_eligible']} eligible targets reach {a.target_power:.0%} power "
                    f"for a {a.effect_percent:g}% {a.direction} at {a.cells_per_target} cells per target.",
                    *(f"Observed in {k}: {v}" for k, v in extra.get("observed_recovery", {}).items())])


if __name__ == "__main__":
    main()
