"""Luca's Letter layout (build_letter.py, 8 Dec 2026) filled with the current rc12 Figure 5 (500-pair Gasperini grid,
5K-100K UMIs/cell, effect-size anchors, panel f expression). Changes to Luca's script:
  * the source is our current figure5_draft.pdf, with crop boxes for its layout (c and d: clipped labels re-typeset);
  * panel f table and all hard-coded numbers come from figure5_draft/source_data and numbers.json (no TBD);
  * fonts: Arial when --fonts holds it (ARIAL.TTF, ARIALBD.TTF, ARIALI.TTF; Jiaqi's licensed copy, 9 Dec), else
    Liberation Sans (Arial metrics); DejaVu Sans for symbols Arial lacks (e.g. ✓), from local paths;
  * outputs get the suffix _luca, in figure5_luca/; nothing in figure5_draft/ is written.

    build_letter_luca.py --draft <figure5_draft> --out <figure5_luca> --fonts <arial or liberation dir> --symbols <DejaVuSans.ttf>
"""
from pathlib import Path
import argparse, json, math, re, sys
import fitz
import csv
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor, white

sys.path.insert(0, str(Path(__file__).parent))
import cartoon_assets as ca

ap = argparse.ArgumentParser()
ap.add_argument('--draft', type=Path, required=True)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--fonts', type=Path, required=True)
ap.add_argument('--symbols', type=Path, required=True)
ap.add_argument('--screenshot', type=Path, help='app screenshot for the web-interface box')
ARGS, _ = ap.parse_known_args()

DRAFT = ARGS.draft
OUT = ARGS.out; OUT.mkdir(parents=True, exist_ok=True)
SRC = DRAFT / 'figure5_draft.pdf'
NUM = json.loads((DRAFT / 'numbers.json').read_text())
FONT_SETS = {"Arial": ("ARIAL.TTF", "ARIALBD.TTF", "ARIALI.TTF"),            # Windows names, any case
             "Liberation Sans": ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSans-Italic.ttf")}


def _font_files(folder: Path) -> tuple[str, Path, Path, Path]:
    """The font family in ``folder``: Arial if its three files are there (case-insensitive), else Liberation Sans."""
    present = {p.name.lower(): p for p in folder.iterdir() if p.is_file()}
    for family, names in FONT_SETS.items():
        if all(n.lower() in present for n in names):
            return (family, *(present[n.lower()] for n in names))
    raise SystemExit(f"{folder} has neither Arial ({', '.join(FONT_SETS['Arial'])}) nor Liberation Sans")


FAMILY, REG, BOLD, ITAL = _font_files(ARGS.fonts)
SYM = ARGS.symbols
pdfmetrics.registerFont(TTFont('Arial', str(REG))); pdfmetrics.registerFont(TTFont('Arial-Bold', str(BOLD)))
INK = '#111111'; BLUE = '#087BA8'; GREEN = '#20733D'; ORANGE = '#D98932'
ca.INK = HexColor(INK); ca.MUTED = HexColor(INK)
NAME = 'Figure5_Letter_luca'
W, H = 1100, 1705

# labels removed from the source and re-typeset after placement (they cross into the neighbouring crop): (text, panel)
MOVED = {('Average power (%)', 'c'), ('Target-gene expression quintile', 'c'), ('Average power (%)', 'd')}
moved_spans = []   # (panel, text, origin, size, font, rotate)


KEEP_COLOUR = {0xC2410C}   # text colours kept from the draft figure (all other text is set near-black)


def k_fmt(umis):
    return f"{umis / 1000:.1f}K"


def source_panels():
    d = fitz.open(SRC); p = d[0]
    lines = [l for b in p.get_text('dict')['blocks'] for l in b.get('lines', [])]
    for l in lines:
        for s in l['spans']: p.add_redact_annot(fitz.Rect(s['bbox']), fill=False)
    p.apply_redactions(images=0, graphics=0)
    for nm, fp in [('Arial', REG), ('ArialBold', BOLD), ('ArialItalic', ITAL), ('Symbols', SYM)]: p.insert_font(fontname=nm, fontfile=str(fp))
    ar = fitz.Font(fontfile=str(REG))
    for l in lines:
        dr = l['dir']; rot = 90 if dr[1] < -.5 else 270 if dr[1] > .5 else 180 if dr[0] < -.5 else 0
        for s in l['spans']:
            txt = s['text']; x, y = s['origin']
            if txt == '213,50': continue   # cut at the panel edge in the source
            if x > 110 and 44 < s['bbox'][1] < 54 and txt != '100': continue   # panel titles (re-typeset by the layout)
            nm = 'ArialBold' if 'Bold' in s['font'] else 'ArialItalic' if 'Oblique' in s['font'] else 'Arial'
            if any(not ar.has_glyph(ord(ch)) and not ch.isspace() for ch in txt): nm = 'Symbols'
            col = s['color']; rgb = ((col >> 16 & 255) / 255, (col >> 8 & 255) / 255, (col & 255) / 255)
            color = (1, 1, 1) if min(rgb) > .85 else (0.05, 0.05, 0.05)
            if col in KEEP_COLOUR: color = rgb          # i: the red label of the unrelated-sets line keeps its colour
            size = s['size']
            if 130 < x < 380 and 275 < y < 378: size = max(size, 4.8)
            elif size >= 5.0: size = max(size, 6.0)
            if txt.startswith('Expected: all 65'): txt = 'Predicted: all 65 targets change by 20%'
            if txt == 'Target-gene expression (mean UMIs per cell)': continue   # g: re-typeset below the plot
            if txt in ('Average power (%)', 'Target-gene expression quintile') and 50 < y < 200:
                panel = 'd' if x > 404 else 'c'
                if (txt, panel) in MOVED:
                    moved_spans.append((panel, txt, (x, y), size, nm, rot)); continue
            p.insert_text(s['origin'], txt, fontsize=size, fontname=nm, color=color, rotate=rot)
    return d


class Figure:
    def __init__(self):
        self.c = canvas.Canvas(str(OUT / 'framework_main.pdf'), pagesize=(W, H)); self.panels = {}
        self.c.setTitle('PerTurbo power calculator - Figure 5 (Letter layout, rc12 results)')
        self.c.setFillColor(white); self.c.rect(0, 0, W, H, fill=1, stroke=0)
    def text(self, x, y, s, size=15, bold=False, color=INK):
        self.c.setFont('Arial-Bold' if bold else 'Arial', size); self.c.setFillColor(HexColor(color)); self.c.drawString(x, H - y - size, s)
    def lines(self, x, y, ss, size=15, leading=22, bold=False):
        for j, s in enumerate(ss): self.text(x, y + j * leading, s, size, bold)
    def box(self, x, y, w, h, stroke='#555555', dash=None, radius=0):
        c = self.c; c.saveState(); c.setStrokeColor(HexColor(stroke)); c.setLineWidth(.9)
        if dash: c.setDash(*dash)
        if radius: c.roundRect(x, H - y - h, w, h, radius, fill=0, stroke=1)
        else: c.rect(x, H - y - h, w, h, fill=0, stroke=1)
        c.restoreState()
    def line(self, x1, y1, x2, y2, color=INK, width=1):
        c = self.c; c.setStrokeColor(HexColor(color)); c.setLineWidth(width); c.line(x1, H - y1, x2, H - y2)
    def arrow(self, x1, y1, x2, y2):
        self.line(x1, y1, x2, y2, width=1.4)
        a = math.atan2(y2 - y1, x2 - x1)
        self.line(x2, y2, x2 - 7 * math.cos(a - .45), y2 - 7 * math.sin(a - .45), width=1.4)
        self.line(x2, y2, x2 - 7 * math.cos(a + .45), y2 - 7 * math.sin(a + .45), width=1.4)
    def cartoon(self, fn, x, y, w, h): fn(self.c, x, H - y - h, w, h)
    def panel(self, k, x, y, w, h, title, clip):
        self.text(x, y, k, 18, True); self.text(x + 25, y + 2, title, 15.5, True)
        self.panels[k] = (fitz.Rect(x, y + 29, x + w, y + 29 + h), fitz.Rect(clip))
    def dot(self, x, y, color, filled=True):
        c = self.c; c.setStrokeColor(HexColor(color)); c.setFillColor(HexColor(color) if filled else white); c.setLineWidth(1.2); c.circle(x, H - y, 3.5, fill=1, stroke=1)
    def row_header(self, n, y, title):
        self.box(25, y, 1050, [457, 485, 459][n - 1], stroke='#444444', radius=15)
        self.c.setFillColor(HexColor(INK)); self.c.circle(50, H - y - 29, 13, fill=1, stroke=0)
        self.text(45.6, y + 18, str(n), 17, True, '#FFFFFF')
        self.text(75, y + 17, title, 20, True)


def data_icon(f, x, y):
    c = f.c
    for dx, dy, col in [(0, 0, '#DCEAF1'), (10, 7, '#BED8E7'), (20, 14, '#92BDD4')]:
        c.setFillColor(HexColor(col)); c.setStrokeColor(HexColor('#344F60')); c.setLineWidth(.8)
        c.rect(x + dx, H - y - dy - 32, 44, 32, fill=1, stroke=1)
        for j in range(1, 4): f.line(x + dx + j * 11, y + dy, x + dx + j * 11, y + dy + 32, color='#63899E', width=.35)
    f.text(x - 9, y + 49, 'Fitted MuData', 13.5, True)


def screen_matrix(f, x, y, w, h):
    cols = ['#6B91A9', '#C4D7E2', '#EEF1F2', '#D8C7BC', '#AB7967']
    gx = x + 39; gy = y + 16; cw = (w - 49) / 12; ch = (h - 39) / 7
    f.text(x + 105, y - 3, 'Genes', 15, True)
    for i in range(7):
        for j in range(12):
            idx = (i // 2 + j // 3) % 5
            c = f.c; c.setFillColor(HexColor(cols[idx])); c.rect(gx + j * cw, H - gy - (i + 1) * ch, cw + .1, ch + .1, fill=1, stroke=0)
    f.c.saveState(); f.c.translate(x + 17, H - (gy + 7 * ch / 2)); f.c.rotate(90)
    f.c.setFillColor(HexColor(INK)); f.c.setFont('Arial-Bold', 13.5); f.c.drawCentredString(0, 0, 'Perturbations'); f.c.restoreState()
    f.text(gx, y + h - 15, 'Genome-wide response matrix', 12.8)


def workflow(f):
    f.text(25, 12, 'a', 18, True); f.text(50, 13, 'Inputs', 21, True)
    f.text(42, 47, 'Your screen', 18, True); f.text(42, 76, 'Fit with PerTurbo', 15)
    data_icon(f, 312, 42)
    f.text(42, 142, 'Precomputed reference fit', 17, True)
    f.text(42, 171, 'Enhancer or genome-wide screen', 14.5)
    data_icon(f, 312, 137)
    f.arrow(407, 75, 450, 75); f.arrow(407, 170, 450, 170)
    f.box(460, 15, 615, 175, stroke='#111111')
    f.text(480, 26, 'PerTurbo Power Calculator', 23, True)
    labels = ['Cells per guide', 'Sequencing depth', 'Assumed decrease', 'Target power']
    vals = ['25–1,000', '5K–100K UMIs/cell', '35% cis; 20% trans', f"{NUM['target_power']:.0%}"]
    for k, (lab, val) in enumerate(zip(labels, vals)):
        f.text(480, 69 + 27 * k, lab, 15); f.text(631, 68 + 27 * k, val, 16, True)
    if ARGS.screenshot is None:
        f.box(845, 66, 210, 105, stroke='#444444', dash=(4, 3))
        f.text(866, 97, 'Web interface', 18, True)
        f.text(864, 125, 'Insert screenshot here', 14)
    f.arrow(767, 191, 767, 231)
    f.text(475, 205, 'Outputs', 17, True)


def locus_rows():
    with open(DRAFT / 'source_data' / 'e_f_locus_genes_with_observed.csv') as fh:
        t = [r for r in csv.DictReader(fh) if r['original'] not in ('', 'nan')]
    t.sort(key=lambda r: float(r['distance_bp']))
    return [(r['gene_symbol'], f"{float(r['mean_umis_per_cell']):.2f}", round(float(r['distance_bp']) / 1000),
             round(100 * float(r['original'])), round(100 * float(r['recommended']))) for r in t]


def nearby_table(f, x, y):
    f.text(x, y, 'f', 18, True); f.text(x + 25, y + 2, 'Expression and predicted power', 15.5, True)
    xs = [x, x + 74, x + 190, x + 235, x + 318]
    for xx, label in zip(xs, ['Gene', 'mean UMIs/cell', 'kb', 'Original', 'Recommended']): f.text(xx, y + 38, label, 12.5, True)
    f.text(xs[1], y + 24, 'Fitted baseline', 12.5, True)                 # panel f column (Luca's checklist, point 8)
    f.line(x, y + 56, x + 425, y + 56, color='#444444', width=.7)
    for i, (g, umis, dist, p, q) in enumerate(locus_rows()):
        yy = y + 62 + i * 14.5
        for j, val in enumerate([g, umis, str(dist), f'{p}%', f'{q}%']):
            f.text(xs[j], yy, val, 13, j >= 3 and int(val[:-1]) >= 80, GREEN if j >= 3 and int(val[:-1]) >= 80 else INK)
    lo, re_ = NUM['locus']['designs']['original'], NUM['locus']['designs']['recommended']
    f.text(x, y + 315, f'Green: at least 80%. Cells/guide: {lo[0]} original, {re_[0]} recommended.', 12)


def draw():
    sd = NUM['screen_design']; sim = NUM['simulation']; gs = NUM['gene_set']
    base_umis = sd['recommended']['umis_per_cell'] / sd['recommended']['depth']
    f = Figure(); workflow(f)
    f.row_header(1, 245, 'Compare screen designs for power and cost')
    screen_matrix(f, 45, 287, 264, 100)
    f.lines(340, 292, [f"Input: screen and library design; budget ${NUM['budget_usd'] / 1000:.0f}K",
                       f"b–c: {sim['planted_pairs']} planted pairs / {sim['tested_pairs']:,} candidate tests; 35% decrease",
                       'd: lines: model (triangles: effects it was simulated at); circles: simulated screens'], 15, 24)
    f.panel('b', 45, 393, 324, 278, 'Power and cost per design', (119, 52, 300.5, 216))
    f.panel('c', 396, 393, 305, 278, 'Power by expression', (300.5, 52, 409, 202))
    f.panel('d', 729, 393, 325, 278, 'Power vs effect size', (403, 52, 519.1, 185))

    f.row_header(2, 714, 'Estimate cis power for an enhancer or variant on nearby genes')
    f.cartoon(ca.draw_cis, 44, 756, 265, 105)
    f.lines(340, 763, ['Input: enhancer or variant + genomic window', 'Example: PPP2R5A enhancer; ±1 Mb; Gasperini K562',
                       'Assumed decrease: 35%'], 15, 24)
    f.panel('e', 45, 864, 554, 265, 'Power at the selected locus', (128, 272, 380, 380))
    nearby_table(f, 630, 864)
    f.line(46, 1167, 50, 1172, width=1.2); f.line(50, 1172, 57, 1162, width=1.2)
    f.text(63, 1159, 'At least 80% power (original design)     Grey: no estimate     Orange: selected enhancer', 12.5)

    f.row_header(3, 1211, 'Estimate trans power for a perturbation on a gene set')
    f.cartoon(ca.draw_trans, 44, 1253, 265, 105)
    f.lines(340, 1258, ['Input: variant, enhancer or gene perturbation + gene set', 'Assumed decrease: 20%',
                        'Example: GATA1 enhancer; CollecTRI GATA1 targets; Gasperini K562'], 15, 24)
    # Luca, 23 Dec: label the set (the legend gives the full "65 eligible CollecTRI GATA1 targets")
    f.panel('g', 45, 1358, 305, 218, f"Power per target · {gs['summaries']['original']['n_eligible']:.0f} GATA1 targets", (120, 490, 264, 610))
    f.panel('h', 389, 1358, 319, 255, 'Predicted and observed calls', (267, 491, 402, 619))
    f.panel('i', 746, 1358, 308, 218, 'Power to detect a gene set', (402, 491, 519.1, 614.5))
    go, gr = gs['designs']['original'], gs['designs']['recommended']
    so, sr = gs['summaries']['original'], gs['summaries']['recommended']
    f.text(45, 1604, 'Target expression (mean UMIs/cell)', 12.5)
    f.dot(52, 1634, '#9CA3AA', False)
    f.text(63, 1627, f"Original: {go[0]} cells/guide, {k_fmt(base_umis * go[1])} UMIs/cell; {so['n_powered']:.0f}/{so['n_eligible']:.0f} ≥ 80%", 12)
    f.dot(52, 1652, BLUE)
    f.text(63, 1645, f"Cis-selected: {gr[0]} cells/guide, {k_fmt(base_umis * gr[1])} UMIs/cell; {sr['n_powered']:.0f}/{sr['n_eligible']:.0f} ≥ 80%", 12)
    f.text(746, 1604, 'Targets that respond (%; 20% decrease)', 12.5)
    # panel i (two-proportion Fisher test, Matthias 18 Dec): original and cis-selected design against the share of targets
    # responding; red dotted = the analytical null (nothing responds; Luca, 23 Dec)
    simple = json.loads((Path(__file__).resolve().parents[3] / 'configs' / 'figure5.json').read_text())['trans']['set_test_simple']
    f.line(748, 1634, 765, 1634, color='#9CA3AA', width=2.4); f.text(771, 1627, 'original', 12)
    f.line(830, 1634, 847, 1634, color=BLUE, width=2.4); f.text(853, 1627, 'cis-selected', 12)
    f.c.saveState(); f.c.setDash(1, 2); f.line(943, 1634, 960, 1634, color='#C2410C', width=2); f.c.restoreState()
    f.text(966, 1627, 'analytical null', 12)
    f.text(748, 1645, f"background DE proportion {100 * simple['background_fraction']:g}%; Fisher p < {simple['alpha']:g}", 12)
    f.c.showPage(); f.c.save()

    d = fitz.open(OUT / 'framework_main.pdf'); p = d[0]; src = source_panels()
    for dest, clip in f.panels.values(): p.show_pdf_page(dest, src, 0, clip=clip)
    # re-typeset the labels that crossed into a neighbouring crop, mapped with the same transform as their panel
    moved_font = {'Arial': 'MovedReg', 'ArialBold': 'MovedBold', 'ArialItalic': 'MovedReg', 'Symbols': 'MovedSym'}
    for nm, fp in [('MovedReg', REG), ('MovedBold', BOLD), ('MovedSym', SYM)]: p.insert_font(fontname=nm, fontfile=str(fp))
    for panel, txt, (x, y), size, nm, rot in moved_spans:
        dest, clip = f.panels[panel]
        s = min(dest.width / clip.width, dest.height / clip.height)
        ox = dest.x0 + (dest.width - clip.width * s) / 2; oy = dest.y0 + (dest.height - clip.height * s) / 2
        p.insert_text((ox + (x - clip.x0) * s, oy + (y - clip.y0) * s), txt, fontsize=size * s, fontname=moved_font[nm],
                      color=(.05, .05, .05), rotate=rot)
    if ARGS.screenshot is not None:              # the app's screen-design page in the web-interface slot
        pix = fitz.Pixmap(str(ARGS.screenshot)); slot = fitz.Rect(790, 24, 1064, 186)
        w = min(slot.width, slot.height * pix.width / pix.height); h = w * pix.height / pix.width
        r = fitz.Rect(slot.x1 - w, slot.y0 + (slot.height - h) / 2, slot.x1, slot.y0 + (slot.height + h) / 2)
        p.insert_image(r, filename=str(ARGS.screenshot))
        p.draw_rect(r, color=(.55, .55, .55), width=.8)
    final = fitz.open(); target = final.new_page(width=612, height=792)
    target.show_pdf_page(fitz.Rect(18, 18, 594, 774), d, 0, keep_proportion=True)
    final.save(OUT / (NAME + '.pdf'), garbage=4, deflate=True)
    svg = target.get_svg_image(text_as_path=False)
    svg = re.sub(r'font-family="[^"]*(?:Liberation Sans|LiberationSans)[^"]*"', 'font-family="Arial, sans-serif"', svg)
    (OUT / (NAME + '.svg')).write_text(svg)
    target.get_pixmap(matrix=fitz.Matrix(2.5, 2.5), alpha=False).save(OUT / (NAME + '.png'))
    print(OUT / (NAME + '.pdf'))


if __name__ == '__main__': draw()
