#!/usr/bin/env python
"""Figure 5e with IGV.js (Luca, 4 Dec 2026): the selected enhancer, the other perturbed elements and every annotated gene
within ±1 Mb, each gene coloured by its predicted power at the original design (viridis, the scale of panel b; grey = no
estimate; ✓ = at least 80 %). Rendered headless with Playwright/Chromium and saved as SVG (vector, for the artwork) and PNG
(for the draft figure).

    igv_locus.py --source <figure5_draft>/source_data --igv-js <dir>/igv.min.js --out <figure5_draft>/igv

Needs the figure's source tables (make_figure5.py writes them), igv.js (3.x) and Playwright with Chromium in the env. The
genome sequence (hg19 2bit, UCSC) is only read for the reference; no sequence is shown at this zoom.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import re

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.colors import to_hex

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from services.charts import _pack_rows  # noqa: E402
TARGET = 0.80
NO_ESTIMATE = "#c4c7cf"
SELECTED, OTHER = "#E69F00", "#9aa0a6"
LABEL = "#31333f"
MIN_ELEMENT_BP = 6_000            # the selected enhancer is drawn at least this wide (its real size is ~1 kb)
NAME_PX, RULER_PX = 26, 26        # label sizes after export (IGV draws 10 px); ~5.3 pt printed in the Letter layout
ROW_PX = 52                       # height of each track row
NAME_SHIFT = 12                   # move the larger names down so they clear the gene boxes

PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<style>body {{ margin: 0; font-family: 'DejaVu Sans', Arial, sans-serif; background: white; }}
#igv {{ width: {width}px; }}</style>
<script src="{igv_js}"></script></head>
<body><div id="igv"></div>
<script>
const powerColour = {colours};
const elementColour = {element_colours};
const options = {{
  reference: {{ id: "hg19", name: "GRCh37/hg19",
               twoBitURL: "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.2bit",
               chromSizesURL: "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.chrom.sizes" }},
  locus: "{locus}",
  showControls: false, showIdeogram: false, showRuler: true, showCenterGuide: false, showCursorGuide: false,
  showTrackLabels: false, showSequence: false,
  tracks: {tracks}
}};
for (const t of options.tracks) {{
  t.color = t.name === "elements" ? ((f) => elementColour[f.name] || "{other}") : ((f) => powerColour[f.name] || "{no_estimate}");
}}
igv.createBrowser(document.getElementById("igv"), options).then(b => {{ window.igvBrowser = b; window.igvReady = true; }});
</script></body></html>
"""


def features(source: Path, models: pd.DataFrame) -> tuple[list, dict, list, dict, str]:
    genes = pd.read_csv(source / "e_f_all_genes_in_window.csv")
    est = pd.read_csv(source / "e_f_locus_genes_with_observed.csv")[["gene", "original"]]
    genes = genes.merge(est, on="gene", how="left")
    mod = models.drop_duplicates("gene").set_index("gene")
    cmap = colormaps["viridis"]
    feats, colours = [], {}
    for g in genes.itertuples():
        if g.gene not in mod.index:
            continue
        m = mod.loc[g.gene]
        name = str(g.gene_symbol) + (" ✓" if pd.notna(g.original) and g.original >= TARGET else "")
        feats.append({"chr": str(m["chrom"]), "start": int(m["start"]) - 1, "end": int(m["end"]), "name": name,
                      "strand": str(m["strand"]),
                      "exons": [{"start": int(s) - 1, "end": int(e)} for s, e in zip(m["exon_starts"], m["exon_ends"])]})
        colours[name] = to_hex(cmap(float(np.clip(g.original, 0, 1)))) if pd.notna(g.original) else NO_ESTIMATE
    el = pd.read_csv(source / "e_elements_in_window.csv")
    elements, el_colours = [], {}
    for e in el.itertuples():
        name = e.label if e.selected else ""
        end = int(max(e.end, e.start + (MIN_ELEMENT_BP if e.selected else 1)))
        if e.selected:                                   # widen around its centre so it is visible at 2 Mb
            c = (int(e.start) + int(e.end)) // 2
            start, end = c - MIN_ELEMENT_BP // 2, c + MIN_ELEMENT_BP // 2
        else:
            start = int(e.start)
        elements.append({"chr": e.chrom, "start": start, "end": end, "name": name})
        if e.selected:
            el_colours[name] = SELECTED
    lo = int(min(min(f["start"] for f in feats), el["start"].min())) - 130_000     # room for the outermost names
    hi = int(max(max(f["end"] for f in feats), el["end"].max())) + 130_000
    locus = f"{feats[0]['chr']}:{lo:,}-{hi:,}"
    return feats, colours, elements, el_colours, locus, lo, hi


def gene_tracks(feats: list, lo: int, hi: int, width_px: int) -> list:
    """Genes packed into rows so that neither the genes nor their names overlap (one IGV track per row)."""
    bp_per_px = (hi - lo) / width_px
    char_bp = 0.72 * NAME_PX * bp_per_px                # one character of the enlarged names (✓ is wide)
    start = np.array([f["start"] for f in feats], float)
    end = np.array([f["end"] for f in feats], float)
    mid = (start + end) / 2
    half = np.array([len(f["name"]) for f in feats]) * char_bp / 2 + 4 * bp_per_px
    rows = _pack_rows(np.minimum(start, mid - half), np.maximum(end, mid + half), gap=14 * bp_per_px)
    tracks = []
    for r in range(int(rows.max()) + 1):
        tracks.append({"name": f"genes{r}", "type": "annotation", "displayMode": "EXPANDED", "height": ROW_PX,
                       "expandedRowHeight": ROW_PX - 2,
                       "features": [f for f, k in zip(feats, rows) if k == r]})
    return tracks


def enlarge_labels(svg: str) -> str:
    """Names at NAME_PX (moved down by NAME_SHIFT) and ruler labels at RULER_PX, so they read at ~5 pt in the figure."""
    def one(m: re.Match) -> str:
        tag, text = m.group(1), m.group(2)
        ruler = text.strip().endswith("kb")
        tag = re.sub(r'font-size="[^"]*"', f'font-size="{RULER_PX if ruler else NAME_PX}px"', tag)
        if not ruler:
            tag = re.sub(r' y="([-0-9.]+)"', lambda y: f' y="{float(y.group(1)) + NAME_SHIFT:g}"', tag)
        return f"{tag}{text}</text>"
    svg = re.sub(r'(<text[^>]*>)([^<]*)</text>', one, svg)
    # a ruler label that no longer fits before the track's right edge would be cut ("213,"): leave it out
    m = re.search(r'ruler_[^"]*_clip_rect"><rect x="0" y="0" width="([0-9.]+)"', svg)
    if m:
        edge = float(m.group(1))

        def fits(t: re.Match) -> str:
            text = t.group(2)
            if not text.strip().endswith("kb"):
                return t.group(0)
            x = float(re.search(r' x="([-0-9.]+)"', t.group(1)).group(1))
            return t.group(0) if x + 0.62 * RULER_PX * len(text.strip()) <= edge else ""
        svg = re.sub(r'(<text[^>]*>)([^<]*)</text>', fits, svg)
    return svg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--igv-js", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=900, help="page width in CSS pixels")
    parser.add_argument("--scale", type=float, default=4.0, help="PNG pixels per CSS pixel")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models = pd.read_parquet(ROOT / "artifacts" / "gasperini_gene_models.parquet")
    feats, colours, elements, el_colours, locus, lo, hi = features(args.source, models)
    tracks = [{"name": "elements", "type": "annotation", "displayMode": "EXPANDED", "height": ROW_PX,
               "expandedRowHeight": ROW_PX - 2, "features": elements}]
    tracks += gene_tracks(feats, lo, hi, args.width)
    html = PAGE.format(width=args.width, igv_js=args.igv_js.resolve().as_uri(), colours=json.dumps(colours),
                       element_colours=json.dumps(el_colours), locus=locus, tracks=json.dumps(tracks),
                       other=OTHER, no_estimate=NO_ESTIMATE)
    page_path = args.out / "locus_igv.html"
    page_path.write_text(html)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": args.width, "height": 600}, device_scale_factor=args.scale)
        page.on("console", lambda m: print("[igv]", m.text, file=sys.stderr))
        page.goto(page_path.resolve().as_uri())
        page.wait_for_function("window.igvReady === true", timeout=120_000)
        page.wait_for_timeout(3000)                      # let the tracks draw
        svg = page.evaluate("window.igvBrowser.toSVG()")
        svg = re.sub(r'(<text[^>]*?)fill="[^"]*"', rf'\1fill="{LABEL}"', svg)          # names in dark grey, not the power colour
        svg = re.sub(r'(<text[^>]*?)style="fill:[^;"]*;?', r'\1style="', svg)
        svg = re.sub(r'(<text)(?![^>]*fill=)', rf'\1 fill="{LABEL}"', svg)
        svg = re.sub(r'font-family="[^"]*"', 'font-family="DejaVu Sans, Arial, sans-serif"', svg)   # a font with the ✓ glyph
        svg = re.sub(r'(<text)(?![^>]*font-family=)', r'\1 font-family="DejaVu Sans, Arial, sans-serif"', svg)
        svg = enlarge_labels(svg)
        (args.out / "locus_igv.svg").write_text(svg)
        import matplotlib
        font = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"   # the nodes have no system font with ✓
        page.set_content(f'<html><head><style>@font-face {{ font-family: "DejaVu Sans"; src: url("{font.as_uri()}"); }}</style>'
                         f'</head><body style="margin:0;background:white">{svg}</body></html>')   # the clean SVG, no buttons
        page.wait_for_timeout(500)
        page.locator("svg").first.screenshot(path=str(args.out / "locus_igv.png"))
        browser.close()
    (args.out / "locus_igv.json").write_text(json.dumps({"locus": locus, "genes": len(feats), "elements": len(elements),
                                                         "colours": colours}, indent=1))
    print(f"[igv] {locus}: {len(feats)} genes, {len(elements)} elements -> {args.out}")


if __name__ == "__main__":
    main()
