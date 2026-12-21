# Figure 5 in Luca's Letter layout

Luca's layout for Figure 5 and its supplement (Slack, 7–8 Dec 2026: `build_letter.py`, `build_supplement.py`,
`cartoon_assets.py`), filled with the figure that `make_figure5.py` and `make_figure5_supplement.py` draw. Outputs get
the suffix `_luca`. Nothing in the figure5_draft folder is changed.

| File | What |
|---|---|
| `build_letter_luca.py` | Main figure. Crops `figure5_draft.pdf` into Luca's slots and re-typesets its text in Arial (or Liberation Sans if Arial isn't available). Reads the panel f table from `source_data/e_f_locus_genes_with_observed.csv` and every other number from `numbers.json`. `--screenshot` fills the "Web interface" box. |
| `build_supplement_luca.py` | Supplement. Luca's script on `figure5_supplement_draft.pdf`, with the same arguments. |
| `cartoon_assets.py` | Luca's cartoons (unchanged). |
| `app_screenshot.py` | Starts the app headless and saves two screenshots. The home page with the three applications goes in the figure (Luca, 9 Dec). The screen-design grid is the earlier version. |
| `legend_luca.py` | Writes `Figure5_legend_luca.md` from the same data (`make_figure5.write_legend`). Also writes `source_data/d_anchors_vs_model.csv`: the direct simulations of panel d next to the model curve. Needs the 200 vs 500 comparison folder (`compare_200_500.py`). |
| `source_data_package.py` | The source-data package: `Figure5_source_data.xlsx` (panels b–i) and `Figure5_supplement_source_data.xlsx` (a–h), one sheet per panel with plain column names and units, and a README sheet with the versions. Built from the figure scripts' tables only; checks that numbers printed in the figures are in it. |
| `print_size_check.py` | Reads every text span of both Letter pages as printed and fails if any is below 5 pt (run by `build_all.sh`). |
| `build_all.sh` | Runs all of the above and merges both pages into `Figure5_Main_and_Supplement_Letter_luca.pdf`. Reads `<draft>/comparison_200_500/`. The output folder must be new or empty (the build removes its work files). The source-data package also holds both legends. |

Run it (on a compute node, if on a cluster) with a new, empty output folder:

    RC12_PYTHON=python LAYOUT_PYTHON=python LAYOUT_FONTS=<fonts folder> \
        bash scripts/figure5/luca_layout/build_all.sh <figure5_draft> <new folder>

Settings:
- **`RC12_PYTHON`** (default `python`): the calculator's environment, with Streamlit and Playwright + Chromium for the
  app screenshot (`pip install playwright && playwright install chromium`).
- **`LAYOUT_PYTHON`** (default: the same): a Python with `pymupdf` and `reportlab`; they are not app requirements.
- **`LAYOUT_FONTS`**: a folder with Arial (`ARIAL.TTF`, `ARIALBD.TTF`, `ARIALI.TTF`; licensed, not shipped) or the
  free Liberation Sans (`LiberationSans-Regular.ttf`, `-Bold`, `-Italic`; Arial's letter widths). Matplotlib's DejaVu
  Sans supplies symbols Arial lacks (e.g. ✓).
- **`LUCA_LAYOUT_DATA`**: a folder with `tools/luca_layout/{venv, fonts/arial, fonts/liberation-fonts-ttf-*}` sets
  all three at once (the authors' setup on the cluster).

Limits:
- **Crop boxes:** the boxes in `build_letter_luca.py` are in the points of the current `figure5_draft.pdf`. Check them
  whenever `make_figure5.py` changes its layout.
- **Screenshot crops:** the crops in `app_screenshot.py` are in pixels of the page at 1440 x 1300 and 2x. Check them if
  a page changes.
