#!/usr/bin/env python
"""Matched Figure 6 power grid (Logan, 25 Nov 2026): one fixed effect, the same planted pairs everywhere.

Question, for both screens: how often is a true 35 % decrease detected as coverage and depth change?

* Effect: a fixed effective lnFC (default ln(0.65) = -0.431), applied once: every guide has
  efficiency 1 and PerTurbo's shared-effect simulator applies the element effect once per cell,
  however many of its guides the cell carries.
* Grid points are separate simulated screens of the *same* elements, planted pairs and genes
  (fixed by ``design_seed``); replicates differ only in cells, guide assignment and counts.
* Library size: the CRT's offset column is the source cell's total (``total_umis`` /
  ``UMI_count``) times the depth factor, i.e. the totals the fitted size factors came from,
  not the sum over the simulated genes.

Gene set in trans (high MOI, spec "gene_set" with "n_planted": 0): the same screen plus one enhancer that lowers a
whole gene set (e.g. the GATA1 targets of Figure 5g) by the fixed lnFC; its set pairs join the tested family. Used to
check the gene-set power model on Gasperini (scripts/figure5/gene_set_model_check.py).

Gasperini cis (high MOI): real enhancer elements from the at-scale cis candidate map, 2 guides
per enhancer (coverage = cells per guide), one planted gene per element drawn from its own
candidates (planted genes distinct); every other candidate pair of those elements is an
unplanted (null) candidate pair. The CRT gets total_umis offset, total_umis + percent_mito
continuous covariates and prep_batch, and ``--pairs-to-test`` = all candidate pairs of the
chosen elements, so BH (q < 0.1) runs across the tested candidate pairs
(``element_effects_requested_pairs.parquet``). NTC-like elements give a null check.

Replogle trans (low MOI, GWPS): real targets with significant trans pairs in the rc12 GWPS CRT
(q < 0.1; the target's own gene excluded); each simulated target carries its real target's trans
gene set at the fixed lnFC (coverage = cells per construct). CRT: UMI_count offset, gem_group
batch, control-anchored; BH screen-wide over every tested pair. Null pseudo-targets give a null check.

Options added 28 Dec (Luca's 23 Dec review): "gene_set": {..., "test_all_genes": true[, "test_only_set_element": true]}
tests every fitted gene for the gene-set enhancer (set genes planted, the rest null); "random_effects": {"fraction": f}
(low MOI) plants the effect on a random fraction f of each sampled perturbation's nonself genes and tests all of them;
"bh_family": "per_element" applies BH within each perturbation's tested genes; collect also records the realized FDP.

Subcommands: design | simulate | collect | summarize (same run layout as fixed_design_grid.py).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fixed_design_grid", HERE / "fixed_design_grid.py")
fdg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fdg)

EXCLUDED_GROUPS = {"NTC", "TSS", "positive_ctrl"}
NTC_PREFIX = "random_"
NULL_PREFIX = fdg.NULL_PREFIX
CONTROL_LABEL = fdg.CONTROL_LABEL


def objects_of(spec: dict) -> list[dict]:
    return [{"index": k, "name": f"c{int(p['cells'])}_d{float(p['depth']):g}", "cells": int(p["cells"]), "depth": float(p["depth"])}
            for k, p in enumerate(spec["grid"])]


def run_dir_of(out: Path, obj: dict, replicate: int) -> Path:
    return out / "runs" / f"obj{obj['index']:02d}_{obj['name']}" / f"rep{replicate:03d}"


# --------------------------------------------------------------------------- design
def cmd_design(args) -> None:
    spec = fdg.read_spec(args.spec)
    harness_high, _ = fdg.load_harness(args.harness_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, meta, _ = fdg.load_model(spec, harness_high)
    rna = model.adata[model.setup.rna_modality]
    gene_ids = [str(g) for g in rna.var_names]
    in_baseline = set(gene_ids)
    beta_0 = np.asarray(model.control_fit.beta_0, dtype=float)
    theta = np.asarray(model.control_fit.theta, dtype=float)
    pop = fdg.population_means(Path(spec["bundle"]), gene_ids)
    index = {g: i for i, g in enumerate(gene_ids)}
    rng = np.random.default_rng(int(spec["design_seed"]))
    lfc = float(spec["lfc"])

    if spec["mode"] == "high_moi":
        table = pd.read_csv(spec["pair_table"], sep="\t", usecols=["gRNAgroup", "general_group", "ENSG.targetgene"])
        table = table.loc[~table["general_group"].isin(EXCLUDED_GROUPS)].rename(columns={"gRNAgroup": "element", "ENSG.targetgene": "gene_id"})
        table = table.loc[table["gene_id"].isin(in_baseline)].drop_duplicates(["element", "gene_id"])
        candidates = {e: g["gene_id"].tolist() for e, g in table.groupby("element")}
        # n_planted enhancers carry one planted gene each. With "n_elements": "all" every enhancer of
        # the candidate map is in the screen and the rest stay unplanted, so the BH family is the
        # screen's full candidate map (realistic share of true signals); otherwise only planted ones.
        n_planted = int(spec.get("n_planted", spec["n_elements"]))
        planted, used = {}, set()
        for element in rng.permutation(sorted(candidates)):
            if len(planted) == n_planted:          # n_planted 0: no single-gene effects (a gene_set screen)
                break
            free = [g for g in candidates[element] if g not in used]
            if not free:
                continue
            gene = free[int(rng.integers(len(free)))]
            planted[element] = gene
            used.add(gene)
        if len(planted) < n_planted:
            raise SystemExit(f"only {len(planted)} elements with a plantable candidate gene")
        if spec["n_elements"] == "all":
            elements = sorted(candidates)
        else:
            # Planted enhancers plus unplanted ones from the map up to n_elements, so a smaller
            # screen keeps a realistic planted share of the candidate family.
            n_total = int(spec["n_elements"])
            unplanted = [e for e in rng.permutation(sorted(candidates)) if e not in planted]
            elements = sorted(list(planted) + unplanted[: max(n_total - len(planted), 0)])
        rows = [{"element": e, "gene_id": g, "planted": g == planted.get(e)} for e in elements for g in candidates[e]]
        gene_set = spec.get("gene_set")
        if gene_set:
            # One more enhancer (same guides per element) that changes a whole gene set in trans, e.g. the eligible
            # CollecTRI GATA1 targets of Figure 5g: its pairs join the tested family, every one of them planted.
            set_ids = [str(g) for g in gene_set["gene_ids"]]
            missing = [g for g in set_ids if g not in in_baseline]
            if missing:
                raise SystemExit(f"gene_set genes not in the fit: {missing[:5]} ({len(missing)})")
            if gene_set["element"] in candidates:
                raise SystemExit(f"gene_set element {gene_set['element']!r} is also a real element of the map")
            elements = elements + [gene_set["element"]]
            if gene_set.get("test_all_genes"):
                # Luca, 23 Dec: test every fitted gene for this perturbation; the set's genes are planted, the rest null.
                # With "test_only_set_element" the other enhancers stay in the screen (same MOI) but are not tested.
                if gene_set.get("test_only_set_element"):
                    rows = []
                    planted = {}
                set_lookup = set(set_ids)
                rows += [{"element": gene_set["element"], "gene_id": g, "planted": g in set_lookup} for g in gene_ids]
            else:
                rows += [{"element": gene_set["element"], "gene_id": g, "planted": True} for g in dict.fromkeys(set_ids)]
        truth = pd.DataFrame(rows)
        truth[["element", "gene_id"]].rename(columns={"gene_id": "gene"}).to_csv(out / "pairs_to_test.csv", index=False)
        n_ntc = int(spec.get("n_ntc", 50))
        extra = {"elements": elements + [f"{NTC_PREFIX}{i}" for i in range(n_ntc)], "n_ntc": n_ntc,
                 "guides_per_element": int(spec["guides_per_element"]), "moi": float(spec["moi"]),
                 "candidate_family_size": int(len(truth))}
    elif spec.get("random_effects"):
        # Luca, 23 Dec (S21 pilot): sample real perturbations, plant the effect on a random fraction of each one's eligible
        # nonself genes (every fitted gene except the perturbation's own target), keep every other gene in testing.
        re_spec = spec["random_effects"]
        key = re_spec.get("perturbation_obs_key", "gene_transcript")
        labels = pd.Series(rna.obs[key].astype(str).unique())
        labels = labels.loc[~labels.str.contains(re_spec.get("control_substring", "non-targeting"))]
        targets = sorted(rng.choice(sorted(labels), size=int(spec["n_targets"]), replace=False).tolist())
        fraction = float(re_spec["fraction"])
        gene_arr = np.asarray(gene_ids, dtype=object)
        rows = []
        for i, target in enumerate(targets):
            own = target.rsplit("_", 1)[-1]
            eligible = gene_arr[gene_arr != own]
            n_resp = int(round(fraction * len(eligible)))
            responders = set(rng.choice(eligible, size=n_resp, replace=False).tolist())
            rows += [{"element": f"sim{i:03d}_{target}", "source_target": target, "gene_id": g, "planted": g in responders}
                     for g in eligible]
        truth = pd.DataFrame(rows)
        truth[["element", "gene_id"]].rename(columns={"gene_id": "gene"}).to_csv(out / "pairs_to_test.csv", index=False)
        n_null = int(spec["n_null_targets"])
        elements = pd.unique(truth["element"]).tolist()
        extra = {"elements": elements + [f"{NULL_PREFIX}{i:02d}" for i in range(n_null)], "n_null_targets": n_null,
                 "n_controls": int(spec["n_controls"]), "random_effects": re_spec,
                 "responders_per_target": int(truth.groupby("element")["planted"].sum().iloc[0]),
                 "eligible_genes_per_target": int(truth.groupby("element").size().iloc[0])}
    else:
        import pyarrow.dataset as ds

        q_col = spec.get("effect_sets_q_column", "crt_saddlepoint_q_value")
        frame = ds.dataset(spec["effect_sets_from"]).to_table(
            columns=["element", "gene", q_col], filter=ds.field(q_col) < float(spec["effect_sets_q"])).to_pandas()
        frame["own_gene"] = frame["element"].astype(str).str.rsplit("_", n=1).str[-1]
        frame = frame.loc[(frame["gene"].astype(str) != frame["own_gene"]) & frame["gene"].astype(str).isin(in_baseline)]
        sets = {t: g["gene"].astype(str).tolist() for t, g in frame.groupby("element")}
        chosen = sorted(rng.choice(sorted(sets), size=int(spec["n_targets"]), replace=False).tolist())
        rows = []
        for i, target in enumerate(chosen):
            for gene in sets[target]:
                rows.append({"element": f"sim{i:03d}_{target}", "source_target": target, "gene_id": gene, "planted": True})
        truth = pd.DataFrame(rows)
        n_null = int(spec["n_null_targets"])
        elements = pd.unique(truth["element"]).tolist()
        sizes = truth.groupby("element").size()
        extra = {"elements": elements + [f"{NULL_PREFIX}{i:02d}" for i in range(n_null)], "n_null_targets": n_null,
                 "n_controls": int(spec["n_controls"]), "n_real_targets_with_trans_pairs": len(sets),
                 "trans_genes_per_target": {"median": float(sizes.median()), "min": int(sizes.min()), "max": int(sizes.max())}}

    idx = truth["gene_id"].map(index).to_numpy()
    truth["lfc"] = np.where(truth["planted"], lfc, 0.0)
    truth["baseline_log_mean"] = beta_0[idx]
    truth["baseline_theta"] = theta[idx]
    truth["population_mean_umis"] = pop[idx]
    truth.to_parquet(out / "truth.parquet", index=False)
    objects = objects_of(spec)
    replicates = int(spec["replicates"])
    pd.DataFrame([{"task": i, "object": o["index"], "object_name": o["name"], "replicate": r}
                  for i, (o, r) in enumerate((o, r) for o in objects for r in range(replicates))]).to_csv(out / "tasks.tsv", sep="\t", index=False)
    design = {"spec": spec, "spec_file": str(args.spec), "harness_dir": str(args.harness_dir), "objects": objects,
              "n_pairs": int(len(truth)), "n_planted": int(truth["planted"].sum()), "lfc": lfc, **extra,
              "library_size_key": meta["setup"]["library_size_key"]}
    (out / "design.json").write_text(json.dumps(design, indent=1))
    print(f"[matched] design: {len(design['elements'])} elements, {design['n_planted']} planted pairs of {len(truth)} "
          f"listed pairs; {len(objects)} grid points x {replicates} replicates", flush=True)


# --------------------------------------------------------------------------- simulate
def cmd_simulate(args) -> None:
    import anndata as ad
    import mudata as md
    import scipy.sparse as sp
    from perturbo.simulation.fitted import simulate_data_from_trained_model

    out = Path(args.out_dir)
    design = json.loads((out / "design.json").read_text())
    spec = design["spec"]
    harness_high, _ = fdg.load_harness(design["harness_dir"])
    truth = pd.read_parquet(out / "truth.parquet")
    obj = design["objects"][args.object]
    run_dir = run_dir_of(out, obj, args.replicate)
    run_dir.mkdir(parents=True, exist_ok=True)
    model, meta, _ = fdg.load_model(spec, harness_high)
    setup = meta["setup"]
    rna = model.adata[model.setup.rna_modality]
    gene_index = {g: i for i, g in enumerate(rna.var_names.astype(str))}
    seed_cells, seed_counts = fdg.replicate_seed(spec["design_seed"], obj["index"], args.replicate)
    rng = np.random.default_rng(seed_cells)
    names = design["elements"]
    n_el = len(names)
    row_of = {e: i for i, e in enumerate(names)}
    lfc = np.zeros((n_el, rna.n_vars), dtype=np.float32)
    planted = truth.loc[truth["planted"]]
    lfc[[row_of[e] for e in planted["element"]], [gene_index[g] for g in planted["gene_id"]]] = float(design["lfc"])
    depth, level = float(obj["depth"]), int(obj["cells"])
    library_key = design["library_size_key"]
    t0 = time.perf_counter()
    record = {"object": obj["name"], "replicate": args.replicate, "cells_level": level, "depth": depth,
              "seed_cells": seed_cells, "seed_counts": seed_counts}

    if spec["mode"] == "high_moi":
        gpe, moi = design["guides_per_element"], design["moi"]
        n_targeting = n_el - design["n_ntc"]
        guide_by_element = np.zeros((n_el * gpe, n_el), dtype=np.float32)
        guide_by_element[np.arange(n_el * gpe), np.repeat(np.arange(n_el), gpe)] = 1.0
        mu = np.full(n_el * gpe, float(level))
        n_cells = max(int(round(mu.sum() / moi)), int(spec.get("min_cells", 500)))
        guide_x = model.adata[model.setup.perturbation_modality].X
        if hasattr(guide_x, "to_memory"):          # rc13 fitted.h5mu opens assays backed
            guide_x = guide_x.to_memory()
        real_cpg = np.asarray((guide_x > 0).sum(axis=0)).ravel().astype(float)
        cpg = harness_high.sample_cells_per_guide(real_cpg, mu, n_el * gpe, rng)
        guide_obs = (rng.random((n_cells, n_el * gpe)) < np.clip(cpg / n_cells, 0, 1)[None, :]).astype(np.float32)
        cells = rng.choice(rna.n_obs, size=n_cells, replace=True).astype(np.int32)
        sim = simulate_data_from_trained_model(
            model, guide_obs=guide_obs, guide_by_element=guide_by_element, element_by_gene_lfc=lfc,
            guide_efficacy=np.ones(n_el * gpe, dtype=np.float32), read_depth_adjust_factor=depth,
            cell_indices=cells, seed=seed_counts)
        counts = np.asarray(sim[setup["rna_modality"]].X, dtype=np.int32)
        obs = sim[setup["rna_modality"]].obs.copy()
        obs.index = pd.Index([f"cell_{i}" for i in range(n_cells)])
        obs[f"{library_key}_source"] = obs[library_key].to_numpy()
        obs[library_key] = np.rint(obs[f"{library_key}_source"].to_numpy(float) * depth)   # source totals x depth
        obs["simulated_umis"] = counts.sum(axis=1)
        rna_out = ad.AnnData(X=sp.csr_matrix(counts), obs=obs, var=sim[setup["rna_modality"]].var.copy())
        guide_var = pd.DataFrame({"element": np.repeat(np.asarray(names, dtype=object), gpe),
                                  "is_non_targeting": np.repeat(np.arange(n_el) >= n_targeting, gpe)},
                                 index=pd.Index([f"{e}_g{k}" for e in names for k in range(gpe)]))
        guide_out = ad.AnnData(X=sp.csr_matrix(guide_obs), obs=obs.copy(), var=guide_var)
        guide_out.varm[harness_high.GUIDE_BY_ELEMENT_KEY] = guide_by_element
        guide_out.uns[harness_high.ELEMENT_UNS_KEY] = np.asarray(names, dtype=object)
        mdata = md.MuData({"gene": rna_out, "guide": guide_out})
        mdata.uns["selection"] = {"guide_by_element_key": harness_high.GUIDE_BY_ELEMENT_KEY,
                                  "guide_element_uns_key": harness_high.ELEMENT_UNS_KEY}
        mdata.write_h5mu(run_dir / "sim.h5mu")
        (run_dir / "pairs_to_test.csv").write_text((out / "pairs_to_test.csv").read_text())
        per_guide = guide_obs.sum(axis=0)[: n_targeting * gpe]
        per_element = ((guide_obs @ guide_by_element) > 0).sum(axis=0)[:n_targeting]
        record.update({"n_cells": n_cells, "guides_per_cell_mean": float(guide_obs.sum(axis=1).mean()),
                       "cells_per_guide_mean": float(per_guide.mean()), "cells_per_guide_median": float(np.median(per_guide)),
                       "unique_cells_per_enhancer_mean": float(per_element.mean()),
                       "unique_cells_per_enhancer_median": float(np.median(per_element)),
                       "library_offset_mean": float(obs[library_key].mean()), "simulated_umis_mean": float(counts.sum(axis=1).mean())})
    else:
        per_element = np.full(n_el, level, dtype=np.int64)
        n_controls = design["n_controls"]
        n_cells = int(per_element.sum()) + n_controls
        labels = np.concatenate([np.repeat(np.arange(n_el), per_element), np.full(n_controls, -1)])
        rng.shuffle(labels)
        guide_obs = np.zeros((n_cells, n_el), dtype=np.float32)
        carrying = labels >= 0
        guide_obs[np.flatnonzero(carrying), labels[carrying]] = 1.0
        cells = rng.choice(rna.n_obs, size=n_cells, replace=True).astype(np.int32)
        sim = simulate_data_from_trained_model(
            model, guide_obs=guide_obs, guide_by_element=np.eye(n_el, dtype=np.float32), element_by_gene_lfc=lfc,
            guide_efficacy=np.ones(n_el, dtype=np.float32), read_depth_adjust_factor=depth, cell_indices=cells, seed=seed_counts)
        counts = np.asarray(sim[model.setup.rna_modality].X, dtype=np.int32)
        obs = sim[model.setup.rna_modality].obs.copy()
        obs.index = pd.Index([f"cell_{i}" for i in range(n_cells)])
        obs[f"{library_key}_source"] = obs[library_key].to_numpy()
        obs[library_key] = np.rint(obs[f"{library_key}_source"].to_numpy(float) * depth)
        obs["simulated_umis"] = counts.sum(axis=1)
        obs["gene_transcript"] = pd.Categorical(np.where(carrying, np.asarray(names, dtype=object)[np.maximum(labels, 0)], CONTROL_LABEL))
        obs["gene"] = obs["gene_transcript"]
        ad.AnnData(X=sp.csr_matrix(counts), obs=obs, var=sim[model.setup.rna_modality].var.copy()).write_h5ad(run_dir / "sim.h5ad")
        realised = np.bincount(labels[carrying], minlength=n_el)
        record.update({"n_cells": n_cells, "n_controls": n_controls,
                       "cells_per_construct_mean": float(realised[: n_el - design["n_null_targets"]].mean()),
                       "library_offset_mean": float(obs[library_key].mean()), "simulated_umis_mean": float(counts.sum(axis=1).mean())})
    record["simulate_seconds"] = time.perf_counter() - t0
    (run_dir / "simulation.json").write_text(json.dumps(record, indent=1))
    print(f"[matched] {obj['name']} rep {args.replicate}: {record['n_cells']} cells ({record['simulate_seconds']:.0f}s)", flush=True)


# --------------------------------------------------------------------------- collect
def _resolved_covariates(result_dir: Path) -> dict:
    out = {}
    path = result_dir / "covariate_metadata.json"
    if path.exists():
        meta = json.loads(path.read_text())
        out = {k: meta.get(k) for k in ("continuous_covariates", "batch_covariate", "covariate_names", "dropped_features",
                                        "batch_level_counts")}
    crt = result_dir / "crt_metadata.json"
    if crt.exists():
        meta = json.loads(crt.read_text())
        out.update({"crt_pool": meta.get("pool"), "crt_two_sided": meta.get("two_sided"),
                    "crt_low_information_pairs": meta.get("low_information_pairs")})
    log = result_dir / "perturbo.log"
    if log.exists():
        lines = [l.strip() for l in log.read_text(errors="replace").splitlines() if "size factor" in l.lower() or "library" in l.lower()]
        out["log_size_factor_lines"] = lines[:5]
    return out


def cmd_collect(args) -> None:
    out = Path(args.out_dir)
    design = json.loads((out / "design.json").read_text())
    harness_high, _ = fdg.load_harness(design["harness_dir"])
    obj = design["objects"][args.object]
    run_dir = run_dir_of(out, obj, args.replicate)
    result_dir = run_dir / "perturbo"
    full = harness_high._read_point_results(result_dir)
    if full is None:
        raise SystemExit(f"no CLI results in {result_dir}")
    p_col = harness_high._p_column(full, "crt_saddlepoint_p")
    q_col = next(c for c in ("crt_saddlepoint_q", "crt_q") if c in full.columns)
    full["element"], full["gene_id"] = full["element"].astype(str), full["gene_id"].astype(str)
    truth = pd.read_parquet(out / "truth.parquet")
    if design["spec"]["mode"] == "high_moi":
        requested =pd.read_parquet(result_dir / "element_effects_requested_pairs.parquet").rename(
            columns={"gene": "gene_id", **{c: c[: -len("_value")] for c in ["crt_saddlepoint_p_value", "crt_saddlepoint_q_value", "crt_p_value", "crt_q_value"]}})
        requested["element"], requested["gene_id"] = requested["element"].astype(str), requested["gene_id"].astype(str)
        family = requested
        family_name = "cis candidate pairs (--pairs-to-test, BH within the family)"
    else:
        family = full
        family_name = "every pair the run tested (screen-wide BH)"
    if design["spec"].get("bh_family") == "per_element":
        # Luca, 23 Dec: BH q < 0.1 within each perturbation's own test family (its pairs in truth.parquet), not pooled
        keys = truth[["element", "gene_id"]]
        family = family.merge(keys, on=["element", "gene_id"], how="inner").copy()
        family[q_col] = np.nan
        for _, idx in family.groupby("element").groups.items():
            pv = family.loc[idx, p_col].to_numpy(float)
            ok = np.isfinite(pv)
            qv = np.full(pv.shape, np.nan)
            qv[ok] = harness_high.benjamini_hochberg(pv[ok])
            family.loc[idx, q_col] = qv
        family_name = "each perturbation's own tested genes (BH within the perturbation)"
    fam_p = family[p_col].to_numpy(float)
    pairs = truth[["element", "gene_id", "planted"]].merge(family[["element", "gene_id", p_col, q_col]], on=["element", "gene_id"], how="left")
    pairs = pairs.rename(columns={p_col: "p_value", q_col: "q_family"})
    planted = pairs.loc[pairs.planted]
    nulls = pairs.loc[~pairs.planted]
    null_elements = full["element"].str.startswith((NTC_PREFIX, NULL_PREFIX))
    p_null_el = full.loc[null_elements, p_col].to_numpy(float)
    p_null_el = p_null_el[np.isfinite(p_null_el)]
    q = float(args.q_threshold)
    summary = {
        "object": obj["name"], "replicate": args.replicate, "cells_level": obj["cells"], "depth": obj["depth"],
        "bh_family": family_name, "bh_denominator": int(np.isfinite(fam_p).sum()),
        "n_planted": int(len(planted)), "n_planted_untested": int(planted["p_value"].isna().sum()),
        "planted_recovered_q": int((planted["q_family"] < q).sum()),
        "planted_recovery": float((planted["q_family"] < q).mean()),
        "planted_p05": float((planted["p_value"] < 0.05).mean()),
        "unplanted_in_family": int(len(nulls)),
        "unplanted_called_q": int((nulls["q_family"] < q).sum()),
        "unplanted_fpr_p05": float((nulls["p_value"] < 0.05).mean()) if len(nulls) else float("nan"),
        # realized false discovery proportion: unplanted calls among all calls of the screen (0 if nothing is called)
        "realized_fdp": (lambda c, f: float(f / c) if c else 0.0)(int((pairs["q_family"] < q).sum()), int((nulls["q_family"] < q).sum())),
        "null_element_pairs": int(p_null_el.size),
        "null_element_fpr_p05": float(np.mean(p_null_el < 0.05)) if p_null_el.size else float("nan"),
        "covariates": _resolved_covariates(result_dir),
        **{k: v for k, v in json.loads((run_dir / "simulation.json").read_text()).items() if k not in {"object", "replicate"}},
    }
    pairs.assign(object=obj["index"], replicate=args.replicate).to_parquet(run_dir / "pairs.parquet", index=False)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"[matched] {obj['name']} rep {args.replicate}: recovered {summary['planted_recovered_q']}/{summary['n_planted']} planted "
          f"(q<{q:g}, BH over {summary['bh_denominator']:,} pairs); null FPR p<0.05 {summary['null_element_fpr_p05']:.4f}", flush=True)
    if args.drop_large:
        for name in ("sim.h5mu", "sim.h5ad"):
            (run_dir / name).unlink(missing_ok=True)
        (result_dir / "element_effects.parquet").unlink(missing_ok=True)


# --------------------------------------------------------------------------- summarize
def cmd_summarize(args) -> None:
    out = Path(args.out_dir)
    runs = sorted((out / "runs").glob("obj*/rep*/summary.json"))
    if not runs:
        raise SystemExit("no collected runs")
    rows = [json.loads(p.read_text()) for p in runs]
    table = pd.DataFrame([{k: v for k, v in r.items() if k != "covariates"} for r in rows])
    table.to_csv(out / "runs_summary.csv", index=False)
    pairs = pd.concat([pd.read_parquet(p.with_name("pairs.parquet")) for p in runs], ignore_index=True)
    pairs["detected"] = pairs["q_family"] < float(args.q_threshold)
    design = json.loads((out / "design.json").read_text())
    name_of = {o["index"]: o["name"] for o in design["objects"]}
    truth = pd.read_parquet(out / "truth.parquet")
    planted_truth = truth.loc[truth.planted].copy()
    # Expression tertiles of the planted pairs (mean UMIs/cell when known, else exp(beta_0)), fixed across grid points.
    expression = planted_truth["population_mean_umis"].where(planted_truth["population_mean_umis"].notna(),
                                                             np.exp(planted_truth["baseline_log_mean"]))
    planted_truth["expression_tertile"] = pd.qcut(expression, 3, labels=["low", "mid", "high"])
    per_pair = (pairs.loc[pairs.planted].groupby(["object", "element", "gene_id"], as_index=False)["detected"].mean()
                .rename(columns={"detected": "pair_power"})
                .merge(planted_truth[["element", "gene_id", "expression_tertile", "population_mean_umis", "baseline_log_mean"]],
                       on=["element", "gene_id"], how="left"))
    per_pair["object_name"] = per_pair["object"].map(name_of)
    target = float(args.target_power)
    rng = np.random.default_rng(0)
    agg = []
    for name, group in table.groupby("object", sort=False):
        rec = group["planted_recovery"].to_numpy(float)
        k = next(i for i, n in name_of.items() if n == name)
        pp = per_pair.loc[per_pair.object == k]
        wide = pairs.loc[pairs.planted & (pairs.object == k)].pivot_table(
            index=["element", "gene_id"], columns="replicate", values="detected", aggfunc="first").to_numpy(float)
        boot = [np.mean(np.nanmean(wide[:, rng.integers(0, wide.shape[1], wide.shape[1])], axis=1) >= target)
                for _ in range(int(args.bootstrap))] if wide.shape[1] > 1 else []
        row = {"object": name, "replicates": len(group),
               "cells_level": int(group["cells_level"].iloc[0]), "depth": float(group["depth"].iloc[0]),
               "planted_recovery_mean": float(rec.mean()),
               "planted_recovery_mc_se": float(rec.std(ddof=1) / np.sqrt(len(rec))) if len(rec) > 1 else float("nan"),
               "median_pair_power": float(pp["pair_power"].median()),
               "fraction_pairs_ge_target": float((pp["pair_power"] >= target).mean()),
               "fraction_pairs_ge_target_lo": float(np.quantile(boot, 0.025)) if boot else float("nan"),
               "fraction_pairs_ge_target_hi": float(np.quantile(boot, 0.975)) if boot else float("nan"),
               "bh_denominator": int(group["bh_denominator"].iloc[0]),
               "null_element_fpr_p05": float(group["null_element_fpr_p05"].mean()),
               "unplanted_fpr_p05": float(group["unplanted_fpr_p05"].mean())}
        for tertile in ("low", "mid", "high"):
            row[f"recovery_{tertile}_expression"] = float(pp.loc[pp.expression_tertile == tertile, "pair_power"].mean())
        for key in ("cells_per_guide_mean", "unique_cells_per_enhancer_mean", "cells_per_construct_mean", "n_cells"):
            if key in group:
                row[key] = float(group[key].mean())
        agg.append(row)
    agg = pd.DataFrame(agg).sort_values(["depth", "cells_level"])
    agg["target_power"] = target
    agg["q_threshold"] = float(args.q_threshold)
    agg.to_csv(out / "grid_summary.csv", index=False)
    per_pair.to_parquet(out / "pair_power.parquet", index=False)
    (out / "covariates_resolved.json").write_text(json.dumps(rows[0]["covariates"], indent=1, default=str))
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        print(agg.to_string(index=False))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("design"); d.add_argument("--spec", type=Path, required=True)
    d.add_argument("--harness-dir", type=Path, required=True); d.add_argument("--out-dir", type=Path, required=True)
    d.set_defaults(func=cmd_design)
    s = sub.add_parser("simulate"); s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--object", type=int, required=True); s.add_argument("--replicate", type=int, required=True)
    s.set_defaults(func=cmd_simulate)
    c = sub.add_parser("collect"); c.add_argument("--out-dir", type=Path, required=True)
    c.add_argument("--object", type=int, required=True); c.add_argument("--replicate", type=int, required=True)
    c.add_argument("--q-threshold", type=float, default=0.10); c.add_argument("--drop-large", action="store_true")
    c.set_defaults(func=cmd_collect)
    m = sub.add_parser("summarize"); m.add_argument("--out-dir", type=Path, required=True)
    m.add_argument("--q-threshold", type=float, default=0.10)
    m.add_argument("--target-power", type=float, default=0.80)
    m.add_argument("--bootstrap", type=int, default=500)
    m.set_defaults(func=cmd_summarize)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
