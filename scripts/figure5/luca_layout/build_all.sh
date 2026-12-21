#!/usr/bin/env bash
# Figure 5 and its supplement in Luca's Letter layout, from the current figure5_draft (see README.md).
# Run on a compute node, e.g.  sbatch -p cpu_p --qos=cpu_normal -n 1 -c 4 --mem=16G -t 00:30:00 build_all.sh <draft> <out>
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$here/app_screenshot.py" && -n "${SLURM_JOB_ID:-}" ]]; then   # sbatch runs a copy from its spool folder
    here="$(dirname -- "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")"
fi
draft="${1:?figure5_draft directory}"
out="${2:?output directory}"
if [[ -e "$out" && -n "$(ls -A "$out")" ]]; then   # the build removes its work files: never in a folder with other files
    echo "build_all.sh: $out is not empty; give a new folder" >&2; exit 2
fi
# Settings (environment): RC12_PYTHON = the calculator's Python (default: python); LAYOUT_PYTHON = a Python with
# pymupdf + reportlab (default: the same); LAYOUT_FONTS = a folder with Arial (ARIAL.TTF, ARIALBD.TTF, ARIALI.TTF; a
# licensed copy, not shipped) or Liberation Sans (free, same metrics). LUCA_LAYOUT_DATA = a folder holding
# tools/luca_layout/{venv,fonts/arial,fonts/liberation-fonts-ttf-*} sets all three at once (the authors' setup).
data="${LUCA_LAYOUT_DATA:-}"
rc12="${RC12_PYTHON:-python}"
layout="${LAYOUT_PYTHON:-}"
[[ -z "$layout" && -n "$data" ]] && layout="$data/tools/luca_layout/venv/bin/python"
layout="${layout:-$rc12}"
fonts="${LAYOUT_FONTS:-}"
if [[ -z "$fonts" && -n "$data" ]]; then
    fonts="$data/tools/luca_layout/fonts/arial"
    [[ -f "$fonts/ARIAL.TTF" || -f "$fonts/arial.ttf" ]] || fonts="$(ls -d "$data"/tools/luca_layout/fonts/liberation-fonts-ttf-* | head -1)"
fi
[[ -n "$fonts" ]] || { echo "build_all.sh: set LAYOUT_FONTS to a folder with Arial or Liberation Sans (see README)" >&2; exit 2; }
symbols="$("$rc12" -c 'import matplotlib, pathlib; print(pathlib.Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf")')"
mkdir -p "$out/screenshot"

"$rc12" "$here/app_screenshot.py" --out "$out/screenshot"
args=(--draft "$draft" --out "$out" --fonts "$fonts" --symbols "$symbols")
"$rc12" "$here/legend_luca.py" --comparison "$draft/comparison_200_500" --out "$out/Figure5_legend_luca.md"
"$layout" -W ignore "$here/build_letter_luca.py" "${args[@]}" --screenshot "$out/screenshot/app_home.png"
"$layout" -W ignore "$here/build_supplement_luca.py" "${args[@]}"
"$layout" -W ignore - "$out" <<'PY'
import sys, pathlib, fitz
out = pathlib.Path(sys.argv[1]); merged = fitz.open()
for name in ("Figure5_Letter_luca", "Figure5_Supplement_Letter_luca"):
    merged.insert_pdf(fitz.open(out / f"{name}.pdf"))
merged.save(out / "Figure5_Main_and_Supplement_Letter_luca.pdf")
PY
"$layout" -W ignore "$here/source_data_package.py" --draft "$draft" --luca "$out" --out "$out/source_data_package"   # checks numbers
"$layout" -W ignore "$here/print_size_check.py" --min 5 "$out/Figure5_Letter_luca.pdf" "$out/Figure5_Supplement_Letter_luca.pdf"   # >= 5 pt printed
rm -f "$out/framework_main.pdf"
rm -rf "$out/work_supplement"
echo "[luca layout] $out/Figure5_Main_and_Supplement_Letter_luca.pdf"
