# 200- vs 500-planted-pair Gasperini grids

| | 200-pair grid | 500-pair grid |
|---|---|---|
| elements simulated | 1250 | 1250 |
| non targeting controls | 50 | 50 |
| tested pairs | 17494 | 17156 |
| planted pairs | 200 | 500 |
| null pairs | 17294 | 16656 |
| planted share percent | 1.14 | 2.91 |
| distinct genes tested | 7469 | 7353 |
| distinct planted genes | 200 | 500 |
| elements with planted pair | 200 | 500 |
| replicates | 20 | 20 |
| lfc | -0.4307829160924542 | -0.4307829160924542 |
| design seed | 20261125 | 20261125 |

Planted pairs shared: 200 (the 200-pair grid's pairs are the first 200 of the 500).

| design | 200-pair grid (200) | 500-pair grid, same 200 | 500-pair grid, all 500 | testing-family effect | sampling effect | total | Monte Carlo SE (200 / 500 run) |
|---|---|---|---|---|---|---|---|
| 200 cells/guide, 1× | 49.6% (44.1–55.2) | 52.9% (46.8–58.4) | 54.2% (50.8–57.9) | +3.4 (+1.9 to +4.7) | +1.3 | +4.7 | 0.43 / 0.26 |
| 200 cells/guide, 2× | 63.5% (57.9–69.1) | 68.2% (62.7–73.6) | 68.6% (65.2–71.9) | +4.7 (+3.4 to +6.2) | +0.3 | +5.1 | 0.43 / 0.31 |
| 500 cells/guide, 1× | 70.8% (65.3–76.2) | 73.0% (67.6–78.1) | 73.4% (69.9–76.6) | +2.2 (+1.2 to +3.4) | +0.4 | +2.6 | 0.46 / 0.25 |
| 500 cells/guide, 2× | 79.9% (75.0–84.5) | 82.4% (77.7–86.9) | 82.1% (79.0–84.9) | +2.5 (+1.4 to +3.6) | -0.3 | +2.2 | 0.24 / 0.22 |

Average power in % with its 95 % bootstrap interval over pairs (which true effects were drawn). Testing-family effect: the same 200 pairs, 500-pair run minus 200-pair run (paired). Sampling effect: all 500 minus the same 200, inside the 500-pair run. Monte Carlo SE: standard error of the run's average over its 20 simulated screens, in points (the simulation's own error for the planted effects; much smaller than the bootstrap over pairs).
