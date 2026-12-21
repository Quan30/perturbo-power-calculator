#!/usr/bin/env python
"""Panel-level manifest for Figure 5 and its supplement (Luca's checklist, point 4: the Figure 5 part).

One record per panel: what it shows, the reference fit (path, PerTurbo build, source fitted.h5mu SHA-256), the simulations
behind it (PerTurbo build, run folders, design seeds, replicates), the power model (build, training runs and their seeds),
the settings, other seeds, and SHA-256 checksums of every input file, of the panel's source tables and of the rendered
figure files; plus the calculator commit and the configuration's checksum. Nothing is recomputed; values are read from the
files the figure scripts use and from the run folders' design.json.

    figure5_manifest.py --draft <figure5_draft> --luca <figure5_luca> --out <figure5_draft>/manifest

Writes figure5_manifest.json (full record) and figure5_manifest.csv (one row per panel, short checksums).
Figures 2-4 are not covered (Logan's fits; checklist point 4).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
BASE = ROOT / "baselines"


def sha(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def run_info(folder: str | Path) -> dict:
    """A simulation run folder: its design seed and replicates, from design.json (or spec.json)."""
    folder = Path(folder)
    out = {"folder": str(folder)}
    for name in ("design.json", "spec.json"):
        p = folder / name
        if p.is_file():
            d = json.loads(p.read_text())
            spec = d.get("spec", d)
            out["design_seed"] = spec.get("design_seed", d.get("design_seed", spec.get("seed")))
            out["replicates"] = spec.get("replicates", d.get("replicates"))
            if "p_cutoff" in d:
                out["p_cutoff"] = d["p_cutoff"]
            break
    else:
        # regulon runs (scripts/rc12/regulon_native) keep no design.json: they ran with regulon_native.py's default seed
        # (neither run_regulon.sbatch nor submit_lfc_sweep.sh passes --seed), 50 simulated screens per design
        if any(k in folder.name for k in ("regulon", "gwps_lfc", "essential_lfc")) or "regulon" in str(folder.parent):
            src = (ROOT / "scripts" / "rc12" / "regulon_native" / "regulon_native.py").read_text()
            m = re.search(r'"--seed", type=int, default=(\d+)', src)
            out["design_seed"] = f"{m.group(1)} (regulon_native.py default)" if m else "not recorded"
            out["replicates"] = 50
        else:
            out["design_seed"] = "not recorded"
    return out


def fit(name: str) -> dict:
    prov = json.loads((BASE / name / "provenance.json").read_text())
    return {"baseline": f"baselines/{name}", "perturbo": f"{prov.get('perturbo_version')} ({str(prov.get('perturbo_commit'))[:7]})",
            "source_fitted_h5mu_sha256": (prov.get("source") or {}).get("sha256"),
            "bundle_files_sha256": {f.name: sha(f) for f in sorted((BASE / name).iterdir()) if f.is_file()}}


def files(names: list[str], base: Path = ART) -> dict:
    return {n: sha(base / n) for n in names}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--draft", type=Path, required=True)
    p.add_argument("--luca", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    src = a.draft / "source_data"
    cfg_path = ROOT / "configs" / "figure5.json"
    cfg = json.loads(cfg_path.read_text())
    num = json.loads((a.draft / "numbers.json").read_text())
    nums = json.loads((a.draft / "numbers_supplement.json").read_text())
    fig6p = json.loads((ART / "fig6_rc12_provenance.json").read_text())
    cis_eng = json.loads((ART / "engine_rc12_gasperini_provenance.json").read_text())
    set_eng = json.loads((ART / "engine_rc12_replogle_provenance.json").read_text())

    def grid(screen: str) -> dict:
        g = fig6p["grids"][screen]
        return {"perturbo": f"{g.get('perturbo_version')} (503a97a; fits, simulator, CLI)", "label": g.get("label"),
                "designs": g.get("grid_points"), "planted_pairs": g.get("planted_pairs"),
                "runs": [run_info(r) for r in g.get("run_folders", [g.get("run_folder")])]}

    anchors = {"perturbo": "2.0.0rc12 (503a97a)", "runs": [run_info(r) for r in fig6p["effect_anchors"]["runs"]]}
    cis_model = {"perturbo": cis_eng["perturbo"], "decision": cis_eng["decision"],
                 "training_runs": [run_info(r["run"]) for r in cis_eng["runs"]], "inputs": files(["engine_rc12_gasperini_pairs.parquet",
                                                                                                    "engine_rc12_gasperini_provenance.json"])}
    set_model = {"perturbo": set_eng["perturbo"], "decision": set_eng.get("decision"),
                 "training_runs": [run_info(r) for r in set_eng["runs"]],
                 "inputs": files(["engine_rc12_replogle_pairs.parquet", "engine_rc12_replogle_provenance.json"])}
    regulon_sims = {"perturbo": "2.0.0rc12 (503a97a)", "runs": [run_info(r["run_folder"]) for r in fig6p["regulons"].values()
                                                                   if isinstance(r, dict) and r.get("run_folder")]}
    gas, gwps, ess = fit("gasperini_atscale_rc13"), fit("replogle_gwps_rc13"), fit("replogle_k562_essential_rc13")
    st = cfg["trans"]["set_test"]
    main_settings = {"cis effect": cfg["cis"]["effect_percent"], "trans effect": cfg["trans"]["effect_percent"],
                     "target power": cfg["target_power"], "budget USD": cfg["screen_design"]["budget_usd"],
                     "screen designs": {"original": num["screen_design"]["original_grid_design"],
                                        "recommended": [num["screen_design"]["recommended"]["cells"], num["screen_design"]["recommended"]["depth"]]},
                     "locus designs": num["locus"]["designs"], "gene-set designs": num["gene_set"]["designs"]}
    grid_inputs = files(["fig6_rc12_grid_summary.csv", "fig6_rc12_pair_power.parquet", "fig6_rc12_provenance.json"])

    P = []   # (figure, panel, content, fit, simulations, model, settings, seeds, inputs, source tables)
    P.append(("Figure 5", "b", "Power and cost of every simulated design (Gasperini, 500 planted pairs, 35%)", gas,
              {"screen-design grid": grid("gasperini_cis")}, None, main_settings, {}, grid_inputs, ["b_design_grid.csv", "b_c_d_planted_effects.csv"]))
    P.append(("Figure 5", "c", "Average power by expression quintile, original vs recommended", gas,
              {"screen-design grid": grid("gasperini_cis")}, None, main_settings, {}, grid_inputs, ["c_expression_quintiles.csv"]))
    P.append(("Figure 5", "d", "Power vs effect size: cis model curves; screens simulated at 10/20/35/50% (circles)", gas,
              {"screen-design grid": grid("gasperini_cis"), "effect-size anchors": anchors}, cis_model, main_settings, {},
              {**grid_inputs, **files(["fig6_rc12_effect_anchors.csv"])}, ["d_power_vs_effect_size.csv"]))
    P.append(("Figure 5", "e", "IGV view of the PPP2R5A enhancer locus, genes coloured by predicted power", gas, {}, cis_model,
              main_settings, {}, files(["GSE120861_gene_gRNAgroup_pair_table.at_scale.txt.gz", "gene_detection_summary.parquet",
                                       "gasperini_element_coverage.csv", "gasperini_gene_models.parquet"]),
              ["e_elements_in_window.csv", "e_f_all_genes_in_window.csv"]))
    P.append(("Figure 5", "f", "Nearby genes: fitted baseline mean UMIs per cell and predicted power at both designs", gas, {}, cis_model,
              main_settings, {}, files(["GSE120861_gene_gRNAgroup_pair_table.at_scale.txt.gz", "gasperini_element_coverage.csv",
                                       "gasperini_rc13_observed_cis.parquet"]), ["e_f_locus_genes_with_observed.csv"]))
    for panel, content, tables in (("g", "Predicted power per CollecTRI GATA1 target", ["g_gene_set_genes.csv", "g_eligibility_all_targets.csv"]),
                                   ("h", "Predicted vs observed GATA1 targets called", ["h_observed_guide_groups.csv"])):
        P.append(("Figure 5", panel, content, gas, {}, set_model, main_settings, {},
                  {**files(["gasperini_element_coverage.csv", "gasperini_rc13_x952_effects.csv.gz"]),
                   **files(["collectri_programs.tsv"], ROOT / "data")}, tables))
    P.append(("Figure 5", "i", "Power of the matched-set gene-set test at the original design, and unrelated sets on the real calls",
              gas, {}, set_model, main_settings,
              {"set test": {"rule": st.get("rule", "matched"), "matched random sets": st.get("n_matched", 100),
                            "minimum eligible targets of a reference regulon": st.get("min_set", 10), "seed": st["seed"],
                            "simulated screens per point": st["n_sim"]}},
              {**files(["gasperini_rc13_x952_effects.csv.gz"]), **files(["collectri_programs.tsv"], ROOT / "data")},
              ["i_gene_set_power_simple.csv", "i_gene_set_test_power.csv", "i_gene_set_test_real_screen.csv", "i_gene_set_test_reference_sets.csv"]))
    sup_settings = {"screen-design effect": 35, "trans effect": cfg["trans"]["effect_percent"], "budget USD": nums["gwps_budget"],
                    "recommended": [nums["gwps_recommended"]["cells"], nums["gwps_recommended"]["depth"]],
                    "GATA1 designs (e-f)": nums["gata1_gwps_designs"], "design names (e-f)": nums.get("gata1_gwps_design_names")}
    sgrid = files(["fig6_rc12_grid_summary.csv", "fig6_rc12_pair_power.parquet", "fig6_rc12_provenance.json"])
    P.append(("Supplement", "a", "Power and cost per design, Replogle genome-wide", gwps, {"screen-design grid": grid("gwps_trans")}, None,
              sup_settings, {}, sgrid, ["S_a_design_grid_gwps.csv"]))
    P.append(("Supplement", "b", "Power by expression quintile, genome-wide", gwps, {"screen-design grid": grid("gwps_trans")}, None,
              sup_settings, {}, sgrid, ["S_b_expression_quintiles_gwps.csv"]))
    P.append(("Supplement", "c", "Screen designs compared (Gasperini vs genome-wide, 1x depth)", gas,
              {"Gasperini grid": grid("gasperini_cis"), "genome-wide grid": grid("gwps_trans")}, None, sup_settings, {}, sgrid,
              ["S_i_screen_curves.csv"]))
    P.append(("Supplement", "d", "GATA1: simulated effect size x cells (genome-wide regulon simulations)", gwps,
              {"regulon simulations": regulon_sims}, None, sup_settings, {}, files(["fig6_rc12_regulon_effects.csv"]),
              ["S_d_gata1_effect_sizes_gwps.csv"]))
    for panel, content, tables in (("e", "Predicted power per GATA1 target, genome-wide", ["S_e_gata1_genes_gwps.csv"]),
                                   ("f", "Predicted vs observed GATA1 targets called, genome-wide", ["S_f_gata1_predicted_observed_calls_gwps.csv"])):
        P.append(("Supplement", panel, content, gwps, {}, set_model, sup_settings, {},
                  {**files(["regulon_observed_rc13.csv"]), **files(["collectri_programs.tsv"], ROOT / "data")}, tables))
    P.append(("Supplement", "g", "GATA1 across screens: called vs predicted, eligibility", {"genome-wide": gwps, "essential": ess, "Gasperini": gas},
              {}, set_model, sup_settings, {}, {**files(["regulon_observed_rc13.csv", "gasperini_element_coverage.csv",
                                                         "gasperini_rc13_x952_effects.csv.gz"]), **files(["collectri_programs.tsv"], ROOT / "data")},
              ["S_g_gata1_across_screens.csv", "S_g_gata1_eligibility_by_screen.csv", "S_g_gata1_eligibility_summary.csv"]))
    P.append(("Supplement", "h", "Every simulated regulon: genome-wide vs essential", {"genome-wide": gwps, "essential": ess},
              {"regulon simulations": regulon_sims}, None, sup_settings, {}, files(["fig6_rc12_regulon_summary.csv"]),
              ["S_h_regulons_gwps_vs_essential.csv"]))

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    rendered = {"Figure 5": {str(x.relative_to(a.draft.parent)): sha(x) for x in (a.draft / "figure5_draft.pdf", a.luca / "Figure5_Letter_luca.pdf")},
                "Supplement": {str(x.relative_to(a.draft.parent)): sha(x) for x in (a.draft / "figure5_supplement_draft.pdf",
                                                                                     a.luca / "Figure5_Supplement_Letter_luca.pdf")}}
    record = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "calculator": {"commit": commit, "uncommitted_changes": dirty},
              "configuration": {"file": "configs/figure5.json", "sha256": sha(cfg_path)},
              "rendered_figures": rendered, "panels": []}
    rows = []
    short = lambda d: "; ".join(f"{k} {str(v)[:12]}" for k, v in d.items())
    for figure, panel, content, f, sims, model, settings, seeds, inputs, tables in P:
        tabs = {t: sha(src / t) for t in tables}
        fits = f if "baseline" not in f else {"fit": f}
        rec = {"figure": figure, "panel": panel, "content": content, "reference_fits": fits, "simulations": sims,
               "power_model": model, "settings": settings, "other_seeds": seeds, "inputs_sha256": inputs, "source_tables_sha256": tabs}
        record["panels"].append(rec)
        sim_txt = "; ".join(f"{k}: PerTurbo {v['perturbo']}; seeds {sorted({str(r.get('design_seed')) for r in v['runs']})}; "
                            f"replicates {sorted({str(r.get('replicates')) for r in v['runs']})}" for k, v in sims.items())
        rows.append({"figure": figure, "panel": panel, "content": content,
                     "reference fit(s)": "; ".join(f"{v['baseline']} (PerTurbo {v['perturbo']}, fitted.h5mu {str(v['source_fitted_h5mu_sha256'])[:12]})"
                                                    for v in fits.values()),
                     "simulations": sim_txt or "none (power model only)",
                     "power model": "" if model is None else f"{model['perturbo']}; training seeds "
                                    f"{sorted({str(r.get('design_seed')) for r in model['training_runs']})}",
                     "other seeds": json.dumps(seeds) if seeds else "", "inputs (sha256, first 12)": short(inputs),
                     "source tables (sha256, first 12)": short(tabs), "missing files": ", ".join(k for k, v in {**inputs, **tabs}.items() if v is None)})
    (a.out / "figure5_manifest.json").write_text(json.dumps(record, indent=1, default=str))
    table = pd.DataFrame(rows)
    table.to_csv(a.out / "figure5_manifest.csv", index=False)
    print(f"[manifest] {len(rows)} panels; calculator {commit[:7]}{' (uncommitted changes)' if dirty else ''}; "
          f"missing files: {sum(bool(r['missing files']) for r in rows)} panels")
    print(table[["figure", "panel", "simulations", "power model"]].to_string(index=False, max_colwidth=90))


if __name__ == "__main__":
    main()
