#!/bin/bash
# End-to-end example: power for YOUR OWN screen, through all three analyses.
#
# The "user screen" is PerTurbo's own teaching screen (8,000 cells of the Gasperini K562 enhancer screen,
# 256 genes, 100 enhancers; PerTurbo docs/tutorials/inputs/gasperini.h5mu), so every input is public.
#
#   1. Fit the screen with PerTurbo                -> run/fit/fitted.h5mu          (CPU, ~5 min)
#   2. Analysis 1 (cis power at a locus) and 2 (target program) on that fit       (seconds)
#   3. Analysis 3: simulate the screen at several designs with PerTurbo, locally  (CPU 1.5-4 min per simulated
#      screen; 15 here: 5 designs x 3 copies, ~50 min; use --device gpu for real screens)
#   4. Screen-wide power and best design for a budget from those simulations
# Every step writes tables, interactive figures and a summary.json (settings, results, provenance).
# Open the same results in the web app: Data Setup -> Import a PerTurbo fit -> run/fit/fitted.h5mu, and
# Analysis 3 -> Simulation results -> Your own screen -> run/simulation/calculator.
#
#   bash examples/user_screen/run_example.sh [output folder]      # needs: pip install -r requirements.txt
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd -- "$HERE/../.." && pwd)
OUT=$(mkdir -p "${1:-$REPO/example_user_screen}" && cd -- "${1:-$REPO/example_user_screen}" && pwd)
PY=${PYTHON:-python}
PERTURBO=${PERTURBO:-perturbo}
DEVICE=${DEVICE:-cpu}
COMMIT=39462f979dec11e6b4bdfbb63e079ea0e1d7fc80          # the PerTurbo build requirements.txt pins
RAW=https://raw.githubusercontent.com/pinellolab/PerTurbo/$COMMIT
mkdir -p "$OUT/inputs" "$OUT/fit"

echo "== 0. Inputs (public, PerTurbo $COMMIT)"
[[ -s $OUT/inputs/gasperini.h5mu ]] || curl -fsSL "$RAW/docs/tutorials/inputs/gasperini.h5mu" -o "$OUT/inputs/gasperini.h5mu"
[[ -s $OUT/inputs/cis_candidates.parquet ]] || curl -fsSL "$RAW/examples/manuscript/gasperini-cis-candidates.parquet" -o "$OUT/inputs/cis_candidates.parquet"
"$PY" - "$OUT" <<'EOF'
import sys, pandas as pd
out = sys.argv[1]
pairs = pd.read_parquet(f"{out}/inputs/cis_candidates.parquet")[["element", "gene"]]
pairs.to_csv(f"{out}/inputs/cis_candidates.csv", index=False)
print(f"   {len(pairs):,} declared cis candidate pairs (Gasperini, manuscript Figure 3 family)")
EOF

echo "== 1. Fit the screen with PerTurbo (the teaching command of PerTurbo's Gasperini tutorial)"
if [[ ! -s $OUT/fit/fitted.h5mu ]]; then
  "$PERTURBO" --input "$OUT/inputs/gasperini.h5mu" --out-dir "$OUT/fit" \
    --modality-key gene --perturbation-modality-key guide \
    --perturbation-element-varm-key guide_intended_target_pairs --perturbation-element-names-uns-key intended_targets \
    --library-size-key total_umis --continuous-covariates total_umis percent_mito --batch-covariate prep_batch \
    --crt-pool all-cells --cis-pairs "$OUT/inputs/cis_candidates.parquet" --size-factor-mode observed \
    --num-steps-control 500 --num-steps-betas 500 --minibatch-size-control 512 --minibatch-size-betas 512 \
    --max-control-cells 8000 --crt --crt-mechanism propensity --crt-tail-families saddlepoint --crt-saddlepoint-only \
    --crt-two-sided equal-tail --crt-polish-baseline --crt-gene-chunk-size 32 --crt-seed 0 \
    --device "$DEVICE" --no-progress-bar > "$OUT/fit/perturbo.log" 2>&1
fi
echo "   $OUT/fit/fitted.h5mu"

echo "== 2. Analyses 1 and 2 on your fit"
# The LMO2 enhancer: the one locus this small teaching subset calls significant (q_cis < 0.1).
"$PY" "$REPO/scripts/vignettes/a1_enhancer_locus.py" --baseline "$OUT/fit/fitted.h5mu" --observed "$OUT/fit/fitted.h5mu" \
    --element chr11.1735_top_two --out "$OUT/a1_locus"
"$PY" - "$OUT" "$REPO" <<'EOF'
import sys
sys.path.insert(0, sys.argv[2])
from utils_analysis.perturbo_fitted import read_fitted
fit = read_fitted(f"{sys.argv[1]}/fit/fitted.h5mu")
# A target list for the example: 40 genes spread over the screen's expression range (every 6th gene by expression).
order = fit.population_mean_umis.argsort()[::-1][::6][:40]
open(f"{sys.argv[1]}/inputs/example_targets.txt", "w").write("\n".join(fit.gene_ids[order]) + "\n")
EOF
"$PY" "$REPO/scripts/vignettes/a2_target_program.py" --baseline "$OUT/fit/fitted.h5mu" \
    --targets "$OUT/inputs/example_targets.txt" --out "$OUT/a2_program"

echo "== 3. Analysis 3: simulate your screen at several designs (PerTurbo on $DEVICE)"
"$PY" "$REPO/scripts/simulate_screen.py" --fitted "$OUT/fit/fitted.h5mu" --pairs "$OUT/inputs/cis_candidates.csv" \
    --out "$OUT/simulation" --cells 50 200 500 --depths 0.5 1 2 --replicates 3 --n-elements 100 --n-planted 30 \
    --device "$DEVICE" --perturbo "$PERTURBO" --label "Example screen (PerTurbo teaching subset of Gasperini)"

echo "== 4. Screen-wide power and the best design for a budget"
"$PY" "$REPO/scripts/vignettes/a3_screen_design.py" --simulation "$OUT/simulation/calculator" --out "$OUT/a3_screen"

echo
echo "Done. Results: $OUT/{a1_locus,a2_program,a3_screen}/summary.json and their .csv/.html files."
echo "In the app: Data Setup -> Import a PerTurbo fit -> $OUT/fit/fitted.h5mu"
echo "            Analysis 3 -> Simulation results -> Your own screen -> $OUT/simulation/calculator"
