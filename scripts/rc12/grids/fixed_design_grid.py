#!/usr/bin/env python
"""Repeated-simulation design grids with a fixed design (Phase 4; completion plan C5).

Logan's Figure 6 harness (cortado2 ``analysis/figures/figure6_power_grid.py`` and
``figure6_low_moi_grid.py``, ``--design-grid``) draws the targeted genes, their effects and the
guide efficacies from the same ``--seed`` that draws cells and counts, so two seeds give two
different sets of pairs. Per-pair power over repeated simulations needs the opposite: one design,
many screens. This wrapper keeps the harness's simulation recipe and its helper functions
(imported from a pinned copy, never edited) and separates the seeds:

* ``design_seed`` fixes the genes, targets, effects (LFC per design point), guide efficacies;
* replicate ``r`` of object ``k`` draws cells per guide, guide assignment, source cells and
  counts from its own seed ``[design_seed, 7, k, r]`` (counts: ``design_seed*10**6 + k*10**3 + r``).

Objects: one at ``cells_sweep_depth`` holding every cells level, plus one per other depth holding
only ``depth_sweep_cells``; the same pairs appear in every object they belong to, so the depth
sweep follows the same pairs.

Subcommands
  design     load bundle + source once, fix the design: truth.parquet, design.json, tasks.tsv
  simulate   one (object, replicate): write the simulated screen (h5mu high MOI, h5ad low MOI)
  collect    after the PerTurbo CLI ran on it: keep positive and null pairs' p-values (compact)
  summarize  per-pair power over replicates, per design point: mean / median power, fraction of
             pairs >= target with bootstrap-over-replicates uncertainty, for two BH families
             (positives + equal-size null sample, as the harness; and every pair the run tested)

The simulator is rc12's public ``perturbo.simulation.fitted.simulate_data_from_trained_model``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CONTROL_LABEL = "non-targeting"
NULL_PREFIX = "nullpseudo_"


# --------------------------------------------------------------------------- helpers
def load_harness(harness_dir: Path):
    """Import Logan's two harness modules from a pinned, unmodified copy, or the built-in helpers.

    ``harness_dir`` "builtin" (or a folder without the harness files) returns ``sim_helpers`` for both,
    so the drivers run without the cortado2 checkout (completion plan S1).
    """
    harness_dir = Path(str(harness_dir))
    if str(harness_dir) == "builtin" or not (harness_dir / "figure6_power_grid.py").exists():
        spec = importlib.util.spec_from_file_location("sim_helpers", Path(__file__).resolve().parent / "sim_helpers.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, module
    modules = {}
    for name in ("figure6_power_grid", "figure6_low_moi_grid"):
        spec = importlib.util.spec_from_file_location(name, Path(harness_dir) / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[name] = module
    return modules["figure6_power_grid"], modules["figure6_low_moi_grid"]


def effect_lfc(effect_percent: float, direction: str) -> float:
    if direction not in {"decrease", "increase"}:
        raise ValueError(f"direction must be decrease or increase, got {direction!r}")
    return math.log(1.0 - effect_percent / 100.0) if direction == "decrease" else math.log(1.0 + effect_percent / 100.0)


def design_points(spec: dict) -> list[dict]:
    points = []
    for effect in spec["effects"]:
        for level in spec["cells_levels"]:
            e, d = float(effect["effect_percent"]), str(effect["direction"])
            points.append({"key": f"{d[:3]}{e:g}_c{int(level)}", "effect_percent": e, "direction": d,
                           "lfc": effect_lfc(e, d), "cells_level": int(level)})
    return points


def objects_of(spec: dict, points: list[dict]) -> list[dict]:
    """Cells sweep at one depth; depth sweep (same pairs) at one cells level."""
    sweep_depth = float(spec["cells_sweep_depth"])
    fixed_cells = int(spec["depth_sweep_cells"])
    if fixed_cells not in spec["cells_levels"]:
        raise ValueError("depth_sweep_cells must be one of cells_levels")
    objects = [{"index": 0, "name": f"depth{sweep_depth:g}_cells_sweep", "depth": sweep_depth,
                "points": [p["key"] for p in points]}]
    for depth in spec["depths"]:
        if float(depth) == sweep_depth:
            continue
        objects.append({"index": len(objects), "name": f"depth{float(depth):g}_c{fixed_cells}", "depth": float(depth),
                        "points": [p["key"] for p in points if p["cells_level"] == fixed_cells]})
    return objects


def replicate_seed(design_seed: int, k: int, r: int) -> tuple[list[int], int]:
    return [int(design_seed), 7, int(k), int(r)], int(design_seed) * 10**6 + int(k) * 10**3 + int(r)


def read_spec(path: Path) -> dict:
    spec = json.loads(Path(path).read_text())
    if spec["mode"] not in {"high_moi", "low_moi"}:
        raise ValueError("mode must be high_moi or low_moi")
    return spec


def population_means(bundle: Path, gene_ids: list[str]) -> np.ndarray:
    """Mean UMIs/cell per gene from expression_reference.csv (H3), or from a fitted.h5mu; NaN when absent."""
    if Path(bundle).is_file() and Path(bundle).suffix == ".h5mu":
        import sys
        repo = Path(__file__).resolve().parents[3]
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from utils_analysis.perturbo_fitted import read_fitted
        fit = read_fitted(bundle)
        return pd.Series(fit.population_mean_umis, index=fit.gene_ids).reindex(gene_ids).to_numpy(float)
    table = Path(bundle) / "expression_reference.csv"
    if not table.exists():
        return np.full(len(gene_ids), np.nan)
    frame = pd.read_csv(table, dtype={"gene_id": str}).set_index("gene_id")["population_mean_umis"]
    return frame.reindex(gene_ids).to_numpy(float)


# --------------------------------------------------------------------------- model loading
def load_model(spec: dict, harness_high):
    """Bundle + source exactly as the harness loads them (gene subset for high MOI)."""
    import anndata as ad
    import mudata as md
    from perturbo.inference import PerTurboModel

    bundle = Path(spec["bundle"])
    meta = harness_high.require_perturbo_bundle(bundle)
    if bundle.is_file() and bundle.suffix == ".h5mu":
        # PerTurbo >= rc13 fitted.h5mu: the file holds the assays and the fit; PerTurbo restores both.
        t0 = time.perf_counter()
        model = PerTurboModel.load(bundle)
        meta.setdefault("setup", dict(model.setup.to_json_dict()) if hasattr(model.setup, "to_json_dict") else {})
        print(f"[grid] loaded {bundle.name} (fitted MuData, {time.perf_counter() - t0:.0f}s)", flush=True)
        return model, meta, model.adata
    source_path = Path(spec["source"])
    setup = meta["setup"]
    gene_names = [str(g) for g in meta["gene_names"]]
    t0 = time.perf_counter()
    if spec["mode"] == "high_moi":
        source = md.read_h5mu(source_path)
        rna = source[setup["rna_modality"]][:, gene_names].copy()
        guides = source[setup["perturbation_modality"]].copy()
        source = md.MuData({setup["rna_modality"]: rna, setup["perturbation_modality"]: guides})
    else:
        source = ad.read_h5ad(source_path)
        if list(source.var_names.astype(str)) != gene_names:
            source = source[:, gene_names].copy()
    model = PerTurboModel.load(bundle, adata=source)
    if getattr(model, "library_size_center_log_mean", None) is None:
        raise SystemExit("bundle has no library_size_center_log_mean")
    print(f"[grid] loaded {bundle.name} with {source_path.name} ({time.perf_counter() - t0:.0f}s)", flush=True)
    return model, meta, source


# --------------------------------------------------------------------------- design
def cmd_design(args) -> None:
    spec = read_spec(args.spec)
    harness_high, _ = load_harness(args.harness_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, meta, source = load_model(spec, harness_high)
    setup = meta["setup"]
    rna = model.adata[model.setup.rna_modality]
    points = design_points(spec)
    objects = objects_of(spec, points)
    rng = np.random.default_rng(int(spec["design_seed"]))
    n_per_point = int(spec["elements_per_point"])
    beta_0 = np.asarray(model.control_fit.beta_0, dtype=np.float64)
    theta = np.asarray(model.control_fit.theta, dtype=np.float64)
    gene_ids = [str(g) for g in rna.var_names]
    pop_mean = population_means(Path(spec["bundle"]), gene_ids)
    symbol_key = spec.get("gene_symbol_key", "symbol" if spec["mode"] == "high_moi" else "gene_name")
    symbols = (rna.var[symbol_key].astype(object).fillna("").astype(str).to_numpy()
               if symbol_key in rna.var.columns else np.asarray(gene_ids, dtype=object))
    counts = pd.Series(symbols).value_counts()

    if spec["mode"] == "high_moi":
        n_genes_model = rna.n_vars
        n_genes = int(spec.get("n_genes", 2000)) or n_genes_model
        # Same draw order as the harness: genes, then eligible targets, then efficacies.
        gene_idx = np.sort(rng.choice(n_genes_model, size=n_genes, replace=False)) if n_genes < n_genes_model else np.arange(n_genes_model)
        eligible = [g for g in rng.permutation(gene_idx) if counts[symbols[g]] == 1 and symbols[g] not in {"", "nan"}]
        n_pos = n_per_point * len(points)
        if len(eligible) < n_pos:
            raise SystemExit(f"{len(eligible)} genes with unique symbols < {n_pos} positive elements")
        target = np.asarray(eligible[:n_pos], dtype=np.int64)
        point_of = np.repeat(np.arange(len(points)), n_per_point)
        n_ntc, gpe = int(spec["n_ntc"]), int(spec["guides_per_element"])
        if spec.get("efficacy", "unit") == "unit":
            pool = np.ones(1)
        else:
            pool = np.clip(np.load(spec["efficacy"]), 0, 1)
        efficacy = harness_high.draw_guide_efficacy(pool, n_elements=n_pos + n_ntc, guides_per_element=gpe, rng=rng,
                                                    best_guide_per_element=bool(spec.get("best_guide_per_element", False)))
        elements = [f"{symbols[g]}_TSS" for g in target] + [f"random_{i}" for i in range(n_ntc)]
        truth = pd.DataFrame({
            "element": elements[:n_pos], "gene_id": [gene_ids[g] for g in target], "gene_symbol": symbols[target],
            "design_point": [points[k]["key"] for k in point_of],
            "effect_percent": [points[k]["effect_percent"] for k in point_of],
            "direction": [points[k]["direction"] for k in point_of],
            "lfc": [points[k]["lfc"] for k in point_of],
            "cells_level": [points[k]["cells_level"] for k in point_of],
            "mean_guide_efficacy": efficacy[: n_pos * gpe].reshape(n_pos, gpe).mean(axis=1),
            "baseline_log_mean": beta_0[target], "baseline_theta": theta[target],
            "population_mean_umis": pop_mean[target],
        })
        np.save(out / "guide_efficacy.npy", efficacy)
        np.save(out / "gene_indices.npy", gene_idx)
        extra = {"n_genes_simulated": int(len(gene_idx)), "n_ntc": n_ntc, "guides_per_element": gpe, "moi": float(spec["moi"]),
                 "elements": elements}
    else:
        eligible = np.asarray([i for i, s in enumerate(symbols) if counts[s] == 1 and s not in {"", "nan"}])
        gpt = int(spec["genes_per_target"])
        pool, cursor, rows, elements = rng.permutation(eligible), 0, [], []
        for k, point in enumerate(points):
            for j in range(n_per_point):
                if cursor + gpt > pool.size:
                    pool, cursor = rng.permutation(eligible), 0
                genes = pool[cursor: cursor + gpt]
                cursor += gpt
                name = f"sim_{len(elements):04d}_{point['key']}"
                elements.append(name)
                for g in genes:
                    rows.append({"element": name, "gene_id": gene_ids[g], "gene_symbol": symbols[g], "design_point": point["key"],
                                 "effect_percent": point["effect_percent"], "direction": point["direction"], "lfc": point["lfc"],
                                 "cells_level": point["cells_level"], "baseline_log_mean": beta_0[g], "baseline_theta": theta[g],
                                 "population_mean_umis": pop_mean[g]})
        truth = pd.DataFrame(rows)
        n_null = int(spec["n_null_targets"])
        elements += [f"{NULL_PREFIX}{i:02d}" for i in range(n_null)]
        extra = {"n_null_targets": n_null, "n_controls": int(spec["n_controls"]), "elements": elements}

    truth.to_parquet(out / "truth.parquet", index=False)
    replicates = int(spec["replicates"])
    tasks = pd.DataFrame([{"task": i, "object": o["index"], "object_name": o["name"], "replicate": r}
                          for i, (o, r) in enumerate((o, r) for o in objects for r in range(replicates))])
    tasks.to_csv(out / "tasks.tsv", sep="\t", index=False)
    design = {"spec": spec, "spec_file": str(args.spec), "harness_dir": str(args.harness_dir), "points": points,
              "objects": objects, "n_pairs": int(len(truth)), **extra,
              "real_mean_umis": float(np.mean(rna.obs[setup["library_size_key"]].to_numpy(dtype=np.float64))),
              "library_size_center_log_mean": float(model.library_size_center_log_mean)}
    (out / "design.json").write_text(json.dumps(design, indent=1))
    print(f"[grid] design: {len(points)} design points x {n_per_point} elements, {len(truth)} true pairs, "
          f"{len(objects)} objects x {replicates} replicates = {len(tasks)} tasks", flush=True)


# --------------------------------------------------------------------------- simulate
def cmd_simulate(args) -> None:
    import anndata as ad
    import mudata as md
    import scipy.sparse as sp
    from perturbo.simulation.fitted import simulate_data_from_trained_model

    out = Path(args.out_dir)
    design = json.loads((out / "design.json").read_text())
    spec = design["spec"]
    harness_high, _ = load_harness(design["harness_dir"])
    truth = pd.read_parquet(out / "truth.parquet")
    obj = design["objects"][args.object]
    run_dir = out / "runs" / f"obj{obj['index']:02d}_{obj['name']}" / f"rep{args.replicate:03d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.source:
        spec = {**spec, "source": str(args.source)}
    suffix = f"_{args.tag}" if args.tag else ""
    model, meta, _ = load_model(spec, harness_high)
    setup = meta["setup"]
    rna = model.adata[model.setup.rna_modality]
    rng_seed, count_seed = replicate_seed(spec["design_seed"], obj["index"], args.replicate)
    rng = np.random.default_rng(rng_seed)
    level_of = {p["key"]: p["cells_level"] for p in design["points"]}
    in_object = truth["design_point"].isin(obj["points"]).to_numpy()
    t0 = time.perf_counter()
    elements_all = design["elements"]
    gene_index = {g: i for i, g in enumerate(rna.var_names.astype(str))}
    record = {"object": obj["name"], "object_index": obj["index"], "replicate": args.replicate,
              "depth": obj["depth"], "seed_cells": rng_seed, "seed_counts": count_seed}

    if spec["mode"] == "high_moi":
        gpe, n_ntc, moi = design["guides_per_element"], design["n_ntc"], design["moi"]
        n_pos_all = len(elements_all) - n_ntc
        pos = np.flatnonzero(in_object)                       # truth rows = positive elements, in order
        elems = np.concatenate([pos, np.arange(n_pos_all, n_pos_all + n_ntc)])
        efficacy_all = np.load(out / "guide_efficacy.npy")
        gene_idx = np.load(out / "gene_indices.npy")
        n_el = elems.size
        guide_cols = (elems[:, None] * gpe + np.arange(gpe)[None, :]).ravel()
        efficacy = efficacy_all[guide_cols].astype(np.float32)
        guide_by_element = np.zeros((n_el * gpe, n_el), dtype=np.float32)
        guide_by_element[np.arange(n_el * gpe), np.repeat(np.arange(n_el), gpe)] = 1.0
        lfc = np.zeros((n_el, rna.n_vars), dtype=np.float32)
        lfc[np.arange(pos.size), [gene_index[g] for g in truth["gene_id"].to_numpy()[pos]]] = truth["lfc"].to_numpy()[pos]
        levels = np.asarray([level_of[k] for k in truth["design_point"].to_numpy()[pos]], dtype=np.float64)
        mu_per_guide = np.repeat(np.concatenate([levels, np.full(n_ntc, float(np.median(levels)))]), gpe)
        n_cells = max(int(round(mu_per_guide.sum() / moi)), int(spec.get("min_cells", 500)))
        guides_real = model.adata[model.setup.perturbation_modality].X
        real_cpg = np.asarray((guides_real > 0).sum(axis=0)).ravel().astype(np.float64)
        cpg = harness_high.sample_cells_per_guide(real_cpg, mu_per_guide, n_el * gpe, rng)
        rate = np.clip(cpg / n_cells, 0.0, 1.0)
        guide_obs = (rng.random((n_cells, n_el * gpe)) < rate[None, :]).astype(np.float32)
        cell_indices = rng.choice(rna.n_obs, size=n_cells, replace=True).astype(np.int32)
        sim = simulate_data_from_trained_model(
            model, guide_obs=guide_obs, guide_by_element=guide_by_element, element_by_gene_lfc=lfc,
            guide_efficacy=efficacy, read_depth_adjust_factor=float(obj["depth"]), gene_indices=gene_idx,
            cell_indices=cell_indices, seed=count_seed)
        counts = np.asarray(sim[setup["rna_modality"]].X, dtype=np.int32)
        obs = sim[setup["rna_modality"]].obs.copy()
        obs.index = pd.Index([f"cell_{i}" for i in range(n_cells)])
        obs["total_umis_source"] = obs[setup["library_size_key"]].to_numpy()
        obs["total_umis"] = counts.sum(axis=1)
        obs["guide_count"] = guide_obs.sum(axis=1).astype(np.int64)
        names = np.asarray(elements_all, dtype=object)[elems]
        rna_out = ad.AnnData(X=sp.csr_matrix(counts), obs=obs, var=sim[setup["rna_modality"]].var.copy())
        guide_var = pd.DataFrame({"element": np.repeat(names, gpe), "is_non_targeting": np.repeat(elems >= n_pos_all, gpe),
                                  "efficacy": efficacy, "cells_per_guide_target": cpg},
                                 index=pd.Index([f"{names[e]}_g{k}" for e in range(n_el) for k in range(gpe)]))
        guide_out = ad.AnnData(X=sp.csr_matrix(guide_obs), obs=obs.copy(), var=guide_var)
        guide_out.varm[harness_high.GUIDE_BY_ELEMENT_KEY] = guide_by_element
        guide_out.uns[harness_high.ELEMENT_UNS_KEY] = names
        mdata = md.MuData({"gene": rna_out, "guide": guide_out})
        mdata.uns["selection"] = {"guide_by_element_key": harness_high.GUIDE_BY_ELEMENT_KEY,
                                  "guide_element_uns_key": harness_high.ELEMENT_UNS_KEY}
        mdata.write_h5mu(run_dir / f"sim{suffix}.h5mu")
        membership = (guide_obs @ guide_by_element) > 0
        realised = pd.DataFrame({"design_point": truth["design_point"].to_numpy()[pos], "cells": membership[:, : pos.size].sum(axis=0)})
        record.update({"n_cells": n_cells, "n_elements": int(n_el), "guides_per_cell": float(guide_obs.sum(axis=1).mean()),
                       "simulated_mean_umis": float(counts.sum(axis=1).mean()),
                       "realised_cells_per_element": realised.groupby("design_point")["cells"].mean().to_dict()})
    else:
        n_null, n_controls = design["n_null_targets"], design["n_controls"]
        element_names = pd.unique(truth.loc[in_object, "element"]).tolist()
        n_pos = len(element_names)
        names = element_names + [e for e in elements_all if e.startswith(NULL_PREFIX)]
        n_el = len(names)
        lfc = np.zeros((n_el, rna.n_vars), dtype=np.float32)
        sub = truth.loc[in_object]
        row_of = {e: i for i, e in enumerate(names)}
        lfc[[row_of[e] for e in sub["element"]], [gene_index[g] for g in sub["gene_id"]]] = sub["lfc"].to_numpy()
        level_by_element = sub.drop_duplicates("element").set_index("element")["design_point"].map(level_of)
        levels = np.asarray([level_by_element[e] for e in element_names], dtype=np.int64)
        per_element = np.concatenate([levels, np.full(n_null, int(np.median(levels)))]).astype(np.int64)
        n_cells = int(per_element.sum()) + n_controls
        labels = np.concatenate([np.repeat(np.arange(n_el), per_element), np.full(n_controls, -1)])
        rng.shuffle(labels)
        guide_obs = np.zeros((n_cells, n_el), dtype=np.float32)
        carrying = labels >= 0
        guide_obs[np.flatnonzero(carrying), labels[carrying]] = 1.0
        cell_indices = rng.choice(rna.n_obs, size=n_cells, replace=True).astype(np.int32)
        sim = simulate_data_from_trained_model(
            model, guide_obs=guide_obs, guide_by_element=np.eye(n_el, dtype=np.float32), element_by_gene_lfc=lfc,
            guide_efficacy=np.ones(n_el, dtype=np.float32), read_depth_adjust_factor=float(obj["depth"]),
            cell_indices=cell_indices, seed=count_seed)
        counts = np.asarray(sim[model.setup.rna_modality].X, dtype=np.int32)
        obs = sim[model.setup.rna_modality].obs.copy()
        obs.index = pd.Index([f"cell_{i}" for i in range(n_cells)])
        library_key = setup["library_size_key"]   # metadata, not model.setup (rc12 load sets it to None)
        obs["UMI_count_source"] = obs[library_key].to_numpy()
        obs["UMI_count"] = counts.sum(axis=1)
        obs["gene_transcript"] = pd.Categorical(np.where(carrying, np.asarray(names, dtype=object)[np.maximum(labels, 0)], CONTROL_LABEL))
        obs["gene"] = obs["gene_transcript"]
        ad.AnnData(X=sp.csr_matrix(counts), obs=obs, var=sim[model.setup.rna_modality].var.copy()).write_h5ad(run_dir / f"sim{suffix}.h5ad")
        record.update({"n_cells": n_cells, "n_elements": int(n_el), "n_controls": n_controls,
                       "simulated_mean_umis": float(counts.sum(axis=1).mean())})
    record["simulate_seconds"] = time.perf_counter() - t0
    (run_dir / f"simulation{suffix}.json").write_text(json.dumps(record, indent=1))
    print(f"[grid] {obj['name']} rep {args.replicate}: {record['n_cells']} cells, {record['n_elements']} elements "
          f"({record['simulate_seconds']:.0f}s)", flush=True)


# --------------------------------------------------------------------------- collect
def cmd_collect(args) -> None:
    """Keep the p-values of true pairs and null pairs from one CLI run, then optionally drop the big files."""
    out = Path(args.out_dir)
    design = json.loads((out / "design.json").read_text())
    harness_high, _ = load_harness(design["harness_dir"])
    obj = design["objects"][args.object]
    run_dir = out / "runs" / f"obj{obj['index']:02d}_{obj['name']}" / f"rep{args.replicate:03d}"
    frame = harness_high._read_point_results(run_dir / "perturbo")
    if frame is None:
        raise SystemExit(f"no CLI results in {run_dir / 'perturbo'}")
    p_col = harness_high._p_column(frame, "crt_saddlepoint_p")
    q_col = next((c for c in ("crt_saddlepoint_q", "crt_q") if c in frame.columns), None)
    truth = pd.read_parquet(out / "truth.parquet")
    truth = truth.loc[truth["design_point"].isin(obj["points"])]
    frame["element"] = frame["element"].astype(str)
    frame["gene_id"] = frame["gene_id"].astype(str)
    q_all = frame[q_col].to_numpy(float) if q_col else harness_high.benjamini_hochberg(frame[p_col].to_numpy(float))
    frame = frame.assign(q_all_tested=q_all, n_tested=int(np.isfinite(frame[p_col]).sum()))
    keep = ["element", "gene_id", p_col, "q_all_tested"]
    positives = truth[["element", "gene_id"]].merge(frame[keep], on=["element", "gene_id"], how="left")
    null_mask = frame["element"].str.startswith(("random_", NULL_PREFIX))
    nulls = frame.loc[null_mask, keep]
    compact = pd.concat([positives.assign(is_null=False), nulls.assign(is_null=True)], ignore_index=True)
    compact = compact.rename(columns={p_col: "p_value"}).assign(
        object=obj["index"], replicate=args.replicate, p_column=p_col, q_all_source=q_col or "BH over finite p")
    compact.to_parquet(run_dir / "pairs.parquet", index=False)
    print(f"[grid] collected {obj['name']} rep {args.replicate}: {int((~compact.is_null).sum())} true pairs "
          f"({int(compact.loc[~compact.is_null, 'p_value'].isna().sum())} untested), {int(compact.is_null.sum())} null pairs", flush=True)
    if args.drop_large:
        for name in ("sim.h5mu", "sim.h5ad"):
            (run_dir / name).unlink(missing_ok=True)
        (run_dir / "perturbo" / "element_effects.parquet").unlink(missing_ok=True)


# --------------------------------------------------------------------------- summarize
def ntc_sample_q(p_pos: np.ndarray, p_null: np.ndarray, seed: int, bh) -> np.ndarray:
    """The harness's family: the true pairs plus an equal-size random sample of null pairs, BH over both."""
    finite = np.isfinite(p_pos)
    q = np.full(p_pos.shape, np.nan)
    p_null = p_null[np.isfinite(p_null)]
    take = np.random.default_rng(seed).choice(p_null.size, size=min(p_null.size, max(int(finite.sum()), 1)), replace=False)
    tested = np.concatenate([p_pos[finite], p_null[take]])
    q[finite] = bh(tested)[: int(finite.sum())]
    return q


def cmd_summarize(args) -> None:
    out = Path(args.out_dir)
    design = json.loads((out / "design.json").read_text())
    harness_high, _ = load_harness(design["harness_dir"])
    truth = pd.read_parquet(out / "truth.parquet")
    runs = sorted((out / "runs").glob("obj*/rep*/pairs.parquet"))
    if not runs:
        raise SystemExit("no collected runs")
    q = float(args.q_threshold)
    detections, calibration = [], []
    for path in runs:
        frame = pd.read_parquet(path)
        k, r = int(frame["object"].iloc[0]), int(frame["replicate"].iloc[0])
        pos, null = frame.loc[~frame.is_null].copy(), frame.loc[frame.is_null]
        p_null = null["p_value"].to_numpy(float)
        pos["q_ntc_sample"] = ntc_sample_q(pos["p_value"].to_numpy(float), p_null, 10_000 * k + r, harness_high.benjamini_hochberg)
        pos["detected_ntc_sample"] = pos["q_ntc_sample"] < q
        pos["detected_all_tested"] = pos["q_all_tested"] < q
        pos["detected_p05"] = pos["p_value"] < 0.05
        detections.append(pos)
        calibration.append({"object": k, "replicate": r, "n_null_pairs": int(np.isfinite(p_null).sum()),
                            "null_fpr_p05": float(np.mean(p_null[np.isfinite(p_null)] < 0.05)),
                            "null_fpr_p01": float(np.mean(p_null[np.isfinite(p_null)] < 0.01)),
                            "null_called_all_tested": int((null["q_all_tested"] < q).sum())})
    det = pd.concat(detections, ignore_index=True)
    det["detected_ntc_sample"] = det["detected_ntc_sample"].fillna(False)
    objects = {o["index"]: o for o in design["objects"]}
    det["depth"] = det["object"].map(lambda k: objects[k]["depth"])
    det = det.merge(truth, on=["element", "gene_id"], how="left")
    families = ["ntc_sample", "all_tested", "p05"]
    pair_power = det.groupby(["object", "depth", "design_point", "element", "gene_id"], as_index=False).agg(
        n_replicates=("replicate", "nunique"),
        **{f"power_{f}": (f"detected_{f}", "mean") for f in families})
    pair_power = pair_power.merge(truth, on=["element", "gene_id", "design_point"], how="left")
    pair_power.to_parquet(out / "pair_power.parquet", index=False)

    target = float(args.target_power)
    rng = np.random.default_rng(0)
    rows = []
    for (k, point), group in det.groupby(["object", "design_point"]):
        reps = np.sort(group["replicate"].unique())
        row = {"object": int(k), "object_name": objects[k]["name"], "depth": objects[k]["depth"], "design_point": point,
               "n_pairs": int(group[["element", "gene_id"]].drop_duplicates().shape[0]), "n_replicates": int(reps.size)}
        meta = truth.loc[truth.design_point == point].iloc[0]
        row.update({c: meta[c] for c in ("effect_percent", "direction", "lfc", "cells_level")})
        for family in families:
            wide = group.pivot_table(index=["element", "gene_id"], columns="replicate", values=f"detected_{family}", aggfunc="first").reindex(columns=reps)
            values = wide.to_numpy(float)
            power = np.nanmean(values, axis=1)
            boot = []
            for _ in range(int(args.bootstrap)):
                pick = rng.integers(0, reps.size, reps.size)
                boot.append(np.mean(np.nanmean(values[:, pick], axis=1) >= target))
            row.update({f"{family}_mean_power": float(np.mean(power)), f"{family}_median_power": float(np.median(power)),
                        f"{family}_fraction_ge_target": float(np.mean(power >= target)),
                        f"{family}_fraction_ge_target_se": float(np.std(boot, ddof=1)) if len(boot) > 1 else np.nan,
                        f"{family}_fraction_ge_target_lo": float(np.quantile(boot, 0.025)) if boot else np.nan,
                        f"{family}_fraction_ge_target_hi": float(np.quantile(boot, 0.975)) if boot else np.nan})
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values(["object", "direction", "effect_percent", "cells_level"])
    summary["target_power"] = target
    summary["q_threshold"] = q
    summary.to_csv(out / "design_summary.csv", index=False)
    pd.DataFrame(calibration).to_csv(out / "null_calibration.csv", index=False)
    cal = pd.DataFrame(calibration)
    print(f"[grid] {len(runs)} runs; null FPR p<0.05 mean {cal.null_fpr_p05.mean():.4f} "
          f"(range {cal.null_fpr_p05.min():.4f}-{cal.null_fpr_p05.max():.4f})")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(summary[["object_name", "design_point", "n_pairs", "n_replicates", "ntc_sample_mean_power",
                       "ntc_sample_fraction_ge_target", "ntc_sample_fraction_ge_target_se",
                       "all_tested_mean_power", "all_tested_fraction_ge_target"]].to_string(index=False))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("design")
    d.add_argument("--spec", type=Path, required=True)
    d.add_argument("--harness-dir", type=Path, required=True)
    d.add_argument("--out-dir", type=Path, required=True)
    d.set_defaults(func=cmd_design)
    s = sub.add_parser("simulate")
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--object", type=int, required=True)
    s.add_argument("--replicate", type=int, required=True)
    s.add_argument("--source", type=Path, default=None, help="use this source instead of the spec's (verification)")
    s.add_argument("--tag", default="", help="suffix for the output files (verification)")
    s.set_defaults(func=cmd_simulate)
    c = sub.add_parser("collect")
    c.add_argument("--out-dir", type=Path, required=True)
    c.add_argument("--object", type=int, required=True)
    c.add_argument("--replicate", type=int, required=True)
    c.add_argument("--drop-large", action="store_true", help="delete the simulated screen and element_effects after collecting")
    c.set_defaults(func=cmd_collect)
    m = sub.add_parser("summarize")
    m.add_argument("--out-dir", type=Path, required=True)
    m.add_argument("--q-threshold", type=float, default=0.10)
    m.add_argument("--target-power", type=float, default=0.80)
    m.add_argument("--bootstrap", type=int, default=500)
    m.set_defaults(func=cmd_summarize)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
