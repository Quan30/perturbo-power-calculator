#!/bin/bash
# Run the three vignettes with the web page's defaults; outputs in ${1:-vignette_outputs}/a1, a2, a3.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OUT=${1:-vignette_outputs}
PY=${PYTHON:-python}
"$PY" "$HERE/a1_enhancer_locus.py" --out "$OUT/a1_enhancer_locus"
"$PY" "$HERE/a2_target_program.py" --out "$OUT/a2_target_program"
"$PY" "$HERE/a3_screen_design.py" --out "$OUT/a3_screen_design"
