#!/bin/bash
# The three paper examples of Figure 5 (panels b-i) from one configuration (configs/figure5.json), and the check that their tables equal
# the figure's source data. One command (Luca's checklist, point 7):
#
#   run_figure5.sh [out_dir] [figure_source_data]
#
# Writes out_dir/a1, a2, a3 (vignettes with --config figure5). Without figure_source_data it also runs
# scripts/figure5/make_figure5.py into out_dir/figure (a few minutes) and checks against that. Run on a compute node.
# out_dir must be new or empty, so the check never reads tables left by an earlier run (Luca's 16 Dec review).
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ! -f "$HERE/a1_enhancer_locus.py" && -n "${SLURM_JOB_ID:-}" ]]; then   # sbatch runs a copy from its spool folder
    HERE="$(dirname -- "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")"
fi
REPO=$(cd -- "$HERE/../.." && pwd)
OUT=${1:-vignette_outputs/figure5}
FIG=${2:-}
PY=${PYTHON:-python}
if [[ -e "$OUT" && -n "$(ls -A "$OUT")" ]]; then
    echo "run_figure5.sh: $OUT is not empty; give a new folder so no table from an earlier run is checked" >&2
    exit 2
fi
"$PY" "$HERE/a1_enhancer_locus.py" --config figure5 --out "$OUT/a1"
"$PY" "$HERE/a2_target_program.py" --config figure5 --out "$OUT/a2"
"$PY" "$HERE/a3_screen_design.py" --config figure5 --out "$OUT/a3"
if [[ -z "$FIG" ]]; then
    "$PY" "$REPO/scripts/figure5/make_figure5.py" --out "$OUT/figure" > "$OUT/figure_numbers.json"
    FIG="$OUT/figure/source_data"
fi
"$PY" "$REPO/scripts/figure5/check_figure5_example.py" --vignettes "$OUT" --figure "$FIG"
