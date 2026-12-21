"""Power to detect a gene set as a whole: the matched-set test of Figure 5i and of the app page "Estimate trans power for a
perturbation on a gene set" (one implementation for both: ``matched_set_test``).

The test (Jiaqi Lu, 10 Dec 2026; replaces the chi-square proposed by Matthias Heinig on 7 Dec). For one perturbation,
genes are called at q < 0.1 (BH over every test of the screen), and:
  statistic  -log10 one-sided Fisher p of the set vs the background (every other tested gene not among the set's
             matched targets);
  reference  N_MATCHED random gene sets matched to the set in size and expression, and every other CollecTRI regulon
             with >= min_set eligible targets, on the same perturbation's calls;
  detected   the statistic is above the reference's top ALPHA (p_matched < ALPHA) and the set's call rate is higher.
On real calls the chi-square passed unrelated sets far too often when genes respond together (~15 % of random sets and
~50 % of unexpressed-TF regulons on the GATA1-enhancer guide groups; scripts/figure5/set_test_calibration.py); the
matched-set rule keeps false positives near or below 5 % and still detects GATA1 (scripts/figure5/
set_test_matched_calibration.py; Gasperini and K562 essential).

Power is estimated by simulating screens from the per-gene powers of the calculator's gene-set model: a random share of
the targets respond and are called with their predicted power, every other gene at the guide group's background rate,
and the set must beat that guide group's real threshold. Genes are independent in the simulation; the dependence
between genes is in the threshold, which is measured on real calls. The reference exists only on real calls, so power is
given at the real screen's design (the original design) only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

CALL_Q = 0.1
ALPHA = 0.05


N_MATCHED = 100


def fisher_stat(k, n, b, m) -> np.ndarray:
    """-log10 one-sided Fisher p: k of n set genes called vs b of m background genes (integer counts; arrays allowed).

    The same values as -hypergeom.logsf(k - 1, n + m, k + b, n) / ln 10, but fast: scipy's logsf loops in Python over every
    entry with k >= 1, so each distinct (k, n, b, m) is computed once, with Boost's sf, and with the exact logsf only where
    sf underflows (error < 1e-13 against exact integer arithmetic)."""
    k, n, b, m = np.broadcast_arrays(*(np.rint(np.asarray(x, float)).astype(np.int64) for x in (k, n, b, m)))
    if k.size == 0:
        return np.zeros(k.shape)
    assert min(k.min(), b.min()) >= 0 and max(n.max(), k.max()) < 2 ** 14 and max(b.max(), m.max()) < 2 ** 17
    key = (k << 48) | (n << 34) | (b << 17) | m
    uk, inv = np.unique(key.ravel(), return_inverse=True)
    kk, nn, bb, mm = uk >> 48, (uk >> 34) & 0x3FFF, (uk >> 17) & 0x1FFFF, uk & 0x1FFFF
    sf = hypergeom.sf(kk - 1, nn + mm, kk + bb, nn)
    out = np.empty(uk.size)
    ok = sf > 1e-250
    out[ok] = -np.log10(sf[ok])
    if (~ok).any():
        out[~ok] = -hypergeom.logsf(kk[~ok] - 1, nn[~ok] + mm[~ok], kk[~ok] + bb[~ok], nn[~ok]) / np.log(10)
    return out[inv].reshape(k.shape)


def matched_random_sets(set_idx, pool_idx, log_expr: np.ndarray, n_sets: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Random gene sets of the same size, one gene from the same expression decile (of the pool) per set gene."""
    pool_idx = np.asarray(pool_idx)
    edges = np.quantile(log_expr[pool_idx], np.linspace(0, 1, 11))
    pool_dec = np.clip(np.searchsorted(edges, log_expr[pool_idx], side="right") - 1, 0, 9)
    set_dec = np.clip(np.searchsorted(edges, log_expr[np.asarray(set_idx)], side="right") - 1, 0, 9)
    by_dec = {d: pool_idx[pool_dec == d] for d in range(10)}
    out = []
    sizes = {d: len(c) for d, c in by_dec.items()}
    for _ in range(n_sets):
        pick: set[int] = set()
        for d in set_dec:
            cand, size = by_dec[d], sizes[d]
            g = int(cand[rng.integers(0, size)])            # the draw of rng.choice(cand), without its overhead
            tries = 0
            while g in pick and tries < 50:
                g, tries = int(cand[rng.integers(0, size)]), tries + 1
            pick.add(g)
        out.append(np.array(sorted(pick)))
    return out


def set_stat(called: np.ndarray, member, exclude) -> tuple[float, bool, dict]:
    """Statistic of one set on one perturbation's calls (bool over all tested genes): the set's genes ``member``, its
    matched targets ``exclude`` (left out of the background). Returns (statistic, higher call rate, counts)."""
    called = np.asarray(called, bool)
    member, exclude = np.asarray(member, int), np.asarray(exclude, int)
    k, n = int(called[member].sum()), len(member)
    m = called.size - len(np.unique(exclude))
    b = int(called.sum() - called[np.unique(exclude)].sum())
    return float(fisher_stat(k, n, b, m)), k / n > b / m, {"k": k, "n": n, "b": b, "m": m}


def random_set_stats(called: np.ndarray, sets: list[np.ndarray]) -> np.ndarray:
    """set_stat(called, r, r)[0] for every set r (distinct gene indices; the set is also what is left out of the
    background), in one call of fisher_stat: the same values, without one call per set."""
    called = np.asarray(called, bool)
    n = np.array([len(r) for r in sets])
    k = np.array([int(called[r].sum()) for r in sets])
    return fisher_stat(k, n, int(called.sum()) - k, called.size - n)


def matched_threshold(reference: np.ndarray, alpha: float = ALPHA) -> float:
    """The statistic a set must exceed for p_matched = (1 + #reference >= s) / (1 + N) < alpha (inf if impossible)."""
    ref = np.sort(np.asarray(reference, float))[::-1]
    allowed = int(np.ceil(alpha * (1 + ref.size) - 1)) - 1        # largest count of reference sets >= s still allowed
    return float(ref[allowed]) if 0 <= allowed < ref.size else float("inf")


def matched_p(stat: float, reference: np.ndarray) -> float:
    reference = np.asarray(reference, float)
    return float((1 + (reference >= stat).sum()) / (1 + reference.size))


def matched_set_power(power: np.ndarray, share: float, p0: float, m: int, threshold: float, n_sim: int,
                      rng: np.random.Generator) -> float:
    """Share of simulated screens in which the set beats the matched threshold: a random ``share`` of its targets respond
    and are called with their predicted power, every other gene at the background rate (independent genes; the
    dependence is in the threshold, measured on real calls)."""
    power = np.asarray(power, float)
    n = len(power)
    responds = np.argsort(rng.random((n_sim, n)), axis=1) < int(round(share * n))
    k = (rng.random((n_sim, n)) < np.where(responds, power[None, :], p0)).sum(axis=1)
    b = rng.binomial(m, p0, n_sim)
    return float(((fisher_stat(k, n, b, m) > threshold) & (k / n > b / m)).mean())


def regulon_sets(programs: pd.DataFrame, gene_reference: pd.DataFrame, floor: float, min_set: int,
                 keep=()) -> dict[str, tuple[list[str], list[str]]]:
    """{TF: (eligible gene ids, all matched gene ids)} for every CollecTRI regulon with >= min_set eligible targets
    (reference expression >= floor), and for the TFs in ``keep`` whatever their size. The same genes as
    utils_analysis.analysis2.match_target_genes on each regulon (Ensembl ID first, then symbol; ambiguous symbols left
    out; the first row of the reference per key; each gene once), but every target identifier is resolved once for all
    regulons instead of once per regulon (about 1,200 calls, minutes)."""
    from utils_analysis.analysis2 import parse_target_gene_text
    gid = gene_reference["gene_id"].astype(str).to_numpy()
    sym = gene_reference["gene_symbol"].astype(str).to_numpy()
    expr = pd.to_numeric(gene_reference["reference_expression"], errors="coerce").to_numpy(float)
    id_first: dict[str, int] = {}
    sym_first: dict[str, int] = {}
    sym_genes: dict[str, set[str]] = {}
    for i, (g, s) in enumerate(zip(gid, sym)):
        id_first.setdefault(g.upper(), i)
        sym_first.setdefault(s.upper(), i)
        sym_genes.setdefault(s.upper(), set()).add(g)

    def resolve(token: str) -> int | None:
        key = token.upper()
        if key in id_first:
            return id_first[key]
        if key in sym_first and len(sym_genes[key]) == 1:
            return sym_first[key]
        return None

    tf_col = next(c for c in programs.columns if c.lower() in ("source", "tf", "regulator"))
    targets = programs.groupby(programs[tf_col].astype(str))["target_gene"].agg(lambda x: sorted(x.astype(str).unique()))
    keep = set(keep)
    out = {}
    for name in sorted(targets.index):
        rows, seen = [], set()
        for token in parse_target_gene_text("\n".join(targets[name])):
            r = resolve(token)
            if r is not None and gid[r] not in seen:
                seen.add(gid[r])
                rows.append(r)
        ids = [gid[r] for r in rows]
        elig = [gid[r] for r in rows if expr[r] >= floor]
        if len(elig) >= min_set or name in keep:
            out[name] = (elig, ids)
    return out


def matched_set_test(effects: pd.DataFrame, set_name: str, matched_targets: pd.DataFrame, programs: pd.DataFrame,
                     gene_reference: pd.DataFrame, guide_groups, original_design: tuple[float, float], engine, *,
                     floor: float, lfcs, shares, n_sim: int, seed: int, target_power: float = 0.8,
                     n_matched: int = N_MATCHED, min_set: int = 10, negative_set: str | None = None,
                     set_ids: tuple[list[str], list[str]] | None = None, set_scope: str = "with_estimate",
                     curves: bool = True) -> dict:
    """The matched-set test for one perturbation and one gene set, on the real screen's calls and simulated at the
    original design (Figure 5i and the app's gene-set page).

    effects: the screen's tests for the perturbation's guide groups (columns element, gene, q_global); set_name: the gene
    set (a CollecTRI TF, or any name with ``set_ids``); matched_targets: its targets matched to the fit (for the gene-set
    model's per-gene powers); programs: CollecTRI (the reference regulons); guide_groups: the perturbation's guide groups
    in ``effects``; original_design: (cells per guide, depth multiplier) of the real screen; floor: minimum reference
    expression of an eligible target; lfcs: lnFC of every target; shares: shares of the targets that respond;
    negative_set: a regulon shown on the real calls next to the set (e.g. MYOD1); set_ids: (eligible ids, all matched
    ids) of the set when it is not (only) a CollecTRI regulon.

    On each guide group: the set's statistic and its reference (n_matched random sets matched in size and expression +
    every other regulon with >= min_set eligible targets), the threshold (top ALPHA of the reference) and the real result.
    Power: simulated screens must beat each guide group's real threshold; the curve is the mean of the guide groups.
    False positives: regulons of TFs not in the fit (not expressed), each judged against its own matched reference on
    the real guide groups. Deterministic: one random stream from ``seed`` (a negative set that is not among those
    regulons is judged on a second stream, so the main results do not depend on it).

    set_scope: "with_estimate" (default; the set = targets with a gene-set-model power, as panels g-h) or "expressed" (every
    target in the fit at >= floor, also those outside the model's range: the sensitivity analysis of Luca's 16 Dec review,
    67 GATA1 targets instead of 65). curves=False skips the power curves (needed for "expressed": genes without a model
    power have no simulated calls) and returns an empty curve table."""
    from utils_analysis.analysis2 import evaluate_target_program
    rng = np.random.default_rng(int(seed))
    extra_rng = np.random.default_rng(int(seed) + 1)
    expr_all = pd.to_numeric(gene_reference.set_index("gene_id")["reference_expression"], errors="coerce")
    fitted_symbols = set(gene_reference["gene_symbol"].astype(str))
    regulons = regulon_sets(programs, gene_reference, floor, min_set, keep=(set_name,))
    if set_ids is not None:
        regulons[set_name] = (list(set_ids[0]), list(set_ids[1]))
    if set_name not in regulons:
        raise ValueError(f"gene set {set_name!r} is not a CollecTRI regulon; pass set_ids")
    # The set's genes are the targets the gene-set model gives a power for (panel g's eligible targets): genes outside
    # the model's simulated range have no simulated calls, so they stay out of the set (and, as matched targets, out of
    # the background). Same list in the real-screen test, the reference sets' size and the power curves.
    probe = evaluate_target_program(matched_targets, effect_percent=100 * (1 - np.exp(float(np.asarray(lfcs)[0]))),
                                    cells_per_guide=original_design[0], depth_multiplier=original_design[1],
                                    target_power=target_power, min_reference_expression=floor, direction="decrease",
                                    model=engine)
    if set_scope not in ("with_estimate", "expressed"):
        raise ValueError(f"set_scope must be 'with_estimate' or 'expressed', not {set_scope!r}")
    if set_scope == "expressed" and curves:
        raise ValueError("set_scope='expressed' has genes without a model power: use curves=False")
    with_estimate = set(probe.loc[probe["power"].notna(), "gene_id"].astype(str))
    eligible, all_ids = regulons[set_name]
    if set_scope == "with_estimate":
        regulons[set_name] = ([g for g in eligible if g in with_estimate], all_ids)
    set_genes = list(regulons[set_name][0])
    negatives = [r for r in regulons if r not in fitted_symbols and r != set_name]

    per_group, reference_rows, real_rows = {}, [], []
    for g in guide_groups:
        e = effects.loc[effects["element"].eq(g)]
        genes = e["gene"].astype(str).to_numpy()
        gi = {x: i for i, x in enumerate(genes)}
        called = (e["q_global"] < CALL_Q).to_numpy()
        expr = expr_all.reindex(genes).to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_expr = np.log(expr)
        eligible = np.isfinite(log_expr) & (expr >= floor)
        idx = lambda ids: np.array(sorted({gi[x] for x in ids if x in gi}), int)
        stats = {name: set_stat(called, idx(el), idx(ids)) for name, (el, ids) in regulons.items() if len(idx(el))}
        if set_name not in stats:
            raise ValueError(f"none of the eligible genes of {set_name!r} was tested for guide group {g!r}")

        def judge(name: str, gen: np.random.Generator) -> dict:
            el, ids = regulons[name]
            excl = idx(ids)
            pool = np.flatnonzero(eligible & ~np.isin(np.arange(len(genes)), excl))
            randoms = matched_random_sets(idx(el), pool, log_expr, n_matched, gen)
            ref_rand = random_set_stats(called, randoms)
            ref_reg = np.array([v[0] for k, v in stats.items() if k != name])
            ref = np.concatenate([ref_rand, ref_reg])
            stat, up, cnt = stats[name]
            thr = matched_threshold(ref)
            return {"stat": stat, "up": up, "counts": cnt, "ref_random": ref_rand, "ref_regulons": ref_reg, "threshold": thr,
                    "p_matched": matched_p(stat, ref), "detected": bool(stat > thr and up)}

        main = judge(set_name, rng)
        negs = {name: judge(name, rng) for name in negatives if name in stats}
        shown = negs.get(negative_set) if negative_set else None
        if negative_set and shown is None and negative_set in stats and negative_set != set_name:
            shown = judge(negative_set, extra_rng)
        per_group[g] = {"main": main, "negatives": negs, "shown": shown}
        for kind, vals in (("matched random sets", main["ref_random"]), ("other CollecTRI regulons", main["ref_regulons"])):
            reference_rows += [{"guide_group": g, "reference": kind, "fisher_mlog10p": float(v)} for v in vals]
        for name, res in [(set_name, main)] + ([(negative_set, shown)] if shown is not None else []):
            c = res["counts"]
            real_rows.append({"guide_group": g, "set": name, "set_called": c["k"], "set_size": c["n"], "background_called": c["b"],
                              "background_size": c["m"], "fisher_mlog10p": res["stat"],
                              "reference_sets": len(res["ref_random"]) + len(res["ref_regulons"]),
                              "threshold_mlog10p": res["threshold"], "p_matched": res["p_matched"], "detected": res["detected"]})
        real_rows.append({"guide_group": g, "set": f"all {len(negs)} regulons of TFs not in the fit",
                          "detected": float(np.mean([v["detected"] for v in negs.values()])) if negs else float("nan")})

    cells, depth = original_design
    rows = []
    for lfc in (lfcs if curves else []):
        pct = 100 * (1 - np.exp(lfc))
        r = evaluate_target_program(matched_targets, effect_percent=pct, cells_per_guide=cells, depth_multiplier=depth,
                                    target_power=target_power, min_reference_expression=floor, direction="decrease", model=engine)
        pw = r["power"].dropna().to_numpy(float)
        for share in shares:
            powers = []
            for g in guide_groups:
                mg = per_group[g]["main"]
                p0, m = mg["counts"]["b"] / mg["counts"]["m"], mg["counts"]["m"]
                pg = matched_set_power(pw, share, p0, m, mg["threshold"], n_sim, rng)
                powers.append(pg)
                rows.append({"set": set_name, "design": "original", "guide_group": g, "responding": share,
                             "n_responding": int(round(share * len(pw))), "lfc": float(lfc), "effect_percent": pct, "n_set": len(pw),
                             "n_background": m, "background_rate": p0, "threshold_mlog10p": mg["threshold"],
                             "mean_gene_power": float(pw.mean()), "power": pg})
            rows.append({"set": set_name, "design": "original", "guide_group": "mean of the guide groups", "responding": share,
                         "n_responding": int(round(share * len(pw))), "lfc": float(lfc), "effect_percent": pct, "n_set": len(pw),
                         "mean_gene_power": float(pw.mean()), "power": float(np.mean(powers))})
    fp_groups = [np.mean([v["detected"] for v in per_group[g]["negatives"].values()]) for g in guide_groups
                 if per_group[g]["negatives"]]
    fp = float(np.mean(fp_groups)) if fp_groups else float("nan")
    for lfc in (lfcs if curves else []):
        rows.append({"set": "unrelated sets (regulons of TFs not in the fit)", "design": "real screen", "guide_group": "mean of the guide groups",
                     "responding": 0.0, "n_responding": 0, "lfc": float(lfc), "effect_percent": 100 * (1 - np.exp(lfc)),
                     "n_set": len(negatives), "power": fp})
    p0s = [per_group[g]["main"]["counts"]["b"] / per_group[g]["main"]["counts"]["m"] for g in guide_groups]
    return {"curve": pd.DataFrame(rows), "real": pd.DataFrame(real_rows), "reference": pd.DataFrame(reference_rows),
            "set_genes": set_genes, "without_estimate": sorted(set(set_genes) - with_estimate),
            "background_rate": float(np.mean(p0s)),
            "n_background": int(np.mean([per_group[g]["main"]["counts"]["m"] for g in guide_groups])),
            "n_neg": len(negatives), "false_positive": fp, "n_reference": int(n_matched + len(regulons) - 1),
            "thresholds": {g: per_group[g]["main"]["threshold"] for g in guide_groups},
            "p_matched": {g: per_group[g]["main"]["p_matched"] for g in guide_groups},
            "neg_tf_p_matched": {g: (per_group[g]["shown"] or {}).get("p_matched") for g in guide_groups}}


# ---- simple model (Matthias, 18 Dec 2026): assumed background fraction, one-sided Fisher test --------------------------
def fisher_critical_calls(n_set: int, n_background: int, background_fraction: float, alpha: float = 0.05) -> int:
    """Smallest number of called set genes whose one-sided Fisher p (set vs background, background calls fixed at
    round(background_fraction * n_background)) is below alpha."""
    from scipy.stats import hypergeom
    b = int(round(background_fraction * n_background))
    for k in range(n_set + 1):
        if hypergeom.sf(k - 1, n_set + n_background, k + b, n_set) < alpha:
            return k
    return n_set + 1


def poisson_binomial_tail(probs, k: int) -> float:
    """P(at least k successes) for independent Bernoulli trials with the given probabilities (exact)."""
    dist = np.zeros(len(probs) + 1)
    dist[0] = 1.0
    for q in np.asarray(probs, float):
        dist[1:] = dist[1:] * (1 - q) + dist[:-1] * q
        dist[0] *= 1 - q
    return float(dist[k:].sum()) if k <= len(probs) else 0.0


def simple_set_curve(powers: dict, background_fraction: float, n_background: int, alpha: float = 0.05,
                     shares=None) -> pd.DataFrame:
    """Gene-set power from two proportions (Matthias, 18 Dec 2026): the proportion of the set of interest that is DE
    against the proportion of the background that is DE (assumed), one-sided Fisher test at alpha.

    powers: design name -> per-target powers (panel g / the app's per-gene powers at the assumed effect). For each share of
    targets that respond, a responding target is called with its power and the others at the background proportion, so the
    set's DE proportion = share x power + (1 - share) x background (mean over targets); power = P(the set's calls pass the
    Fisher test), exact. One extra row, design 'unrelated set': nothing responds (odds ratio 1), the chance rate."""
    bf = float(background_fraction)
    shares = np.round(np.arange(0.0, 0.4 + 1e-9, 0.02), 4) if shares is None else np.asarray(shares, float)
    odds = lambda q: q / (1 - q)
    rows = []
    for name, pw in powers.items():
        pw = np.asarray(pw, float)
        pw = pw[np.isfinite(pw)]
        k = fisher_critical_calls(len(pw), int(n_background), bf, alpha)
        for share in shares:
            q = share * pw + (1 - share) * bf
            prop = float(q.mean())
            rows.append({"design": name, "share_responding": float(share), "n_set": len(pw), "n_responding": float(share * len(pw)),
                         "set_proportion": prop, "odds_ratio": odds(prop) / odds(bf), "critical_calls": k,
                         "power": poisson_binomial_tail(q, k)})
    n = rows[0]["n_set"] if rows else 0
    k = fisher_critical_calls(n, int(n_background), bf, alpha)
    rows.append({"design": "unrelated set", "share_responding": 0.0, "n_set": n, "n_responding": 0.0, "set_proportion": bf,
                 "odds_ratio": 1.0, "critical_calls": k, "power": poisson_binomial_tail(np.full(n, bf), k)})
    out = pd.DataFrame(rows)
    out["background_proportion"], out["n_background"], out["alpha"] = bf, int(n_background), float(alpha)
    return out


def simple_set_power(gene_powers, share: float, background_fraction: float, n_background: int, alpha: float = 0.05) -> float:
    """Power of the simple gene-set test: each target responds with probability ``share`` and is then called with its
    predicted power, otherwise at the background fraction; detected when the one-sided Fisher p < alpha.
    share = 0 gives the false-positive rate of an unrelated set (odds ratio 1)."""
    pw = np.asarray(gene_powers, float)
    k = fisher_critical_calls(len(pw), n_background, background_fraction, alpha)
    return poisson_binomial_tail(share * pw + (1 - share) * background_fraction, k)
