# Figure 5d: direct simulations vs the cis model under the same detection rule

Same 500 cells per guide designs (1x and 2x), same 500 planted pairs, same saved simulated screens (20 per design). Direct = PerTurbo 2.0.0rc12 simulations; model = the calculator's cis model (trained on rc13 simulations). Powers in %, gaps in percentage points. Model rule: p ≤ 0.000839 (largest CRT p called at BH q < 0.1 among the real screen's cis pairs, rc12 fit). Pairs outside the model's expression range (no estimate): 0 of 500.

## Overall

| decrease | depth | direct, BH q < 0.1 (circles) | direct, p ≤ cutoff | model | rule gap (BH − fixed p) | model − direct, same rule |
|---|---|---|---|---|---|---|
| 10% | 1x | 13.9 | 15.9 | 15.7 | -2.0 | -0.2 |
| 20% | 1x | 48.4 | 45.6 | 44.1 | +2.8 | -1.5 |
| 35% | 1x | 73.4 | 70.3 | 69.6 | +3.1 | -0.7 |
| 50% | 1x | 83.5 | 81.0 | 81.0 | +2.4 | -0.0 |
| 10% | 2x | 25.3 | 25.3 | 25.1 | +0.0 | -0.2 |
| 20% | 2x | 62.5 | 59.0 | 59.0 | +3.5 | -0.1 |
| 35% | 2x | 82.1 | 79.4 | 79.1 | +2.7 | -0.3 |
| 50% | 2x | 90.2 | 87.8 | 87.5 | +2.4 | -0.3 |

## By expression quintile: model − direct, same rule (points)

| decrease | depth | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|---|
| 10% | 1x | -0.1 | +0.1 | -0.0 | +0.2 | -1.4 |
| 20% | 1x | +0.0 | +0.8 | -3.4 | -3.7 | -1.0 |
| 35% | 1x | +0.9 | -3.6 | -0.5 | -0.1 | -0.0 |
| 50% | 1x | +2.3 | -1.8 | -0.6 | -0.1 | -0.0 |
| 10% | 2x | +0.3 | +1.0 | +1.5 | +0.1 | -3.8 |
| 20% | 2x | +1.1 | +2.5 | -0.5 | -2.9 | -0.4 |
| 35% | 2x | +2.7 | -3.9 | -0.3 | -0.0 | -0.0 |
| 50% | 2x | +1.9 | -3.2 | -0.1 | -0.0 | -0.0 |

Rule gap by quintile (direct BH − direct fixed p, points):

| decrease | depth | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|---|
| 10% | 1x | -0.1 | -0.6 | -1.6 | -3.2 | -4.7 |
| 20% | 1x | +0.4 | +3.4 | +5.6 | +4.2 | +0.5 |
| 35% | 1x | +2.7 | +10.4 | +2.3 | +0.3 | +0.0 |
| 50% | 1x | +7.8 | +4.4 | +0.0 | +0.0 | +0.0 |
| 10% | 2x | +0.0 | -0.1 | +0.0 | +0.0 | +0.2 |
| 20% | 2x | +1.2 | +8.4 | +6.6 | +1.4 | +0.0 |
| 35% | 2x | +7.6 | +5.3 | +0.4 | +0.0 | +0.0 |
| 50% | 2x | +11.5 | +0.3 | +0.0 | +0.0 | +0.0 |

Quintiles (panel c's, fitted baseline mean UMIs per cell): Q1 0.0052–0.045 (median 0.017); Q2 0.046–0.17 (median 0.093); Q3 0.17–0.35 (median 0.26); Q4 0.35–0.95 (median 0.55); Q5 0.96–1.7e+02 (median 2).

**Largest discrepancy, model − direct under the same rule:** -3.9 points in Q2 at 35% and 2x (model 80.1% vs direct 84.0%); over all 500 pairs, -1.5 points at 20% and 1x.

Files: by_design.csv, by_design_and_quintile.csv, per_pair.csv.gz (every pair, run and design), quintile_ranges.csv, same_rule.pdf/png. Made by scripts/figure5/cis_model_same_rule.py from the saved simulated screens (no new simulation).
