"""Editable vector cartoons for the PerTurbo Figure 5 layout drafts (Luca, 8 Dec 2026; unchanged).

All public draw_* functions draw into a ReportLab canvas rectangle in bottom-left
coordinates, preserving aspect ratio and restoring graphics state. Quantitative
panels are intentionally not drawn here. The design grid is an unnumbered icon.
"""
from contextlib import contextmanager
from math import atan2, cos, sin, pi

from reportlab.lib.colors import HexColor, Color, white
from reportlab.pdfbase import pdfmetrics

INK = HexColor('#26343C')
MUTED = HexColor('#66747D')
LINE = HexColor('#89969E')
GREEN = HexColor('#B7D7C4')
GREEN_DARK = HexColor('#65987B')
ORANGE = HexColor('#DC8A3C')
BLUE = HexColor('#95BED6')
BLUE_DARK = HexColor('#427E9E')
PALE = HexColor('#F0F5F7')


def _font(bold=False):
    preferred = 'Arial-Bold' if bold else 'Arial'
    return preferred if preferred in pdfmetrics.getRegisteredFontNames() else ('Helvetica-Bold' if bold else 'Helvetica')


MIN_TEXT = 8.8   # cartoons print at ~0.58x: 8.8 -> ~5.1 pt (print-size check, Luca 16 Dec)


def _text(c, x, y, s, size=8.4, bold=False, color=INK, align='left'):
    size = max(size, MIN_TEXT)
    c.setFont(_font(bold), size)
    c.setFillColor(color)
    if align == 'center':
        c.drawCentredString(x, y, s)
    elif align == 'right':
        c.drawRightString(x, y, s)
    else:
        c.drawString(x, y, s)


@contextmanager
def _box(c, x, y, w, h, bw=200, bh=80):
    c.saveState()
    scale = min(w / bw, h / bh)
    c.translate(x + (w - bw * scale) / 2, y + (h - bh * scale) / 2)
    c.scale(scale, scale)
    c.setLineJoin(1)
    c.setLineCap(1)
    yield
    c.restoreState()


def _arrow(c, x1, y1, x2, y2, color=INK, width=.9, head=3.2):
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(width)
    c.line(x1, y1, x2, y2)
    theta = atan2(y2-y1, x2-x1)
    p = c.beginPath()
    p.moveTo(x2, y2)
    p.lineTo(x2-head*cos(theta-pi/6), y2-head*sin(theta-pi/6))
    p.lineTo(x2-head*cos(theta+pi/6), y2-head*sin(theta+pi/6))
    p.close()
    c.drawPath(p, stroke=0, fill=1)


def _curve(c, start, control1, control2, end, color=INK, width=.85, head=3):
    c.setStrokeColor(color)
    c.setLineWidth(width)
    p=c.beginPath(); p.moveTo(*start); p.curveTo(*control1, *control2, *end)
    c.drawPath(p, stroke=1, fill=0)
    theta=atan2(end[1]-control2[1], end[0]-control2[0])
    q=c.beginPath(); q.moveTo(*end)
    q.lineTo(end[0]-head*cos(theta-pi/6),end[1]-head*sin(theta-pi/6))
    q.lineTo(end[0]-head*cos(theta+pi/6),end[1]-head*sin(theta+pi/6));q.close()
    c.setFillColor(color);c.drawPath(q,stroke=0,fill=1)


def _gene(c, x, y, w=26, h=7, reverse=False, color=GREEN):
    c.setStrokeColor(INK);c.setLineWidth(.7);c.setFillColor(color)
    c.rect(x,y,w,h,stroke=1,fill=1)
    if not reverse:
        c.line(x+2,y+h,x+2,y+h+7)
        _arrow(c,x+2,y+h+7,x+10,y+h+7,width=.7,head=2.8)
    else:
        c.line(x+w-2,y+h,x+w-2,y+h+7)
        _arrow(c,x+w-2,y+h+7,x+w-10,y+h+7,width=.7,head=2.8)


def draw_cis(c, x, y, w, h):
    """Central regulatory element or variant and candidate genes on both sides."""
    with _box(c,x,y,w,h):
        _text(c,100,70,'Enhancer or variant',size=9,bold=True,align='center')
        c.setStrokeColor(LINE);c.setLineWidth(.85);c.line(9,28,191,28)
        for xx,rev in [(17,True),(49,False),(131,True),(163,False)]:
            _gene(c,xx,24.5,w=21,h=7,reverse=rev)
        c.setFillColor(ORANGE);c.setStrokeColor(INK);c.setLineWidth(.65)
        c.roundRect(95,23,10,10,1.2,stroke=1,fill=1)
        _curve(c,(97,35),(89,60),(67,60),(60,42),color=GREEN_DARK)
        _curve(c,(103,35),(112,60),(134,60),(142,42),color=GREEN_DARK)
        c.setStrokeColor(LINE);c.setLineWidth(.6)
        c.line(16,12,184,12);c.line(16,9,16,15);c.line(184,9,184,15)
        _text(c,100,0.5,'Nearby genes on both sides',size=8.3,align='center',color=MUTED)


def draw_trans(c, x, y, w, h):
    """Variant, enhancer, OR gene perturbation connects to a generic gene set."""
    with _box(c,x,y,w,h):
        c.setFillColor(PALE);c.setStrokeColor(HexColor('#DCE5E9'));c.setLineWidth(.5)
        c.roundRect(146,4,51,64,3,stroke=1,fill=1)
        _text(c,171,73,'Gene set',size=9,bold=True,align='center')
        labels=[('Variant',61),('Enhancer',39),('Gene',17)]
        for label,yy in labels:
            _text(c,34,yy-2.5,label,size=8.4)
        c.setFillColor(ORANGE);c.setStrokeColor(INK);c.setLineWidth(.75)
        p=c.beginPath();p.moveTo(18,67);p.lineTo(24,61);p.lineTo(18,55);p.lineTo(12,61);p.close();c.drawPath(p,stroke=1,fill=1)
        c.setStrokeColor(LINE);c.line(7,39,29,39)
        c.setFillColor(ORANGE);c.setStrokeColor(INK);c.roundRect(12,35,12,8,1,stroke=1,fill=1)
        _gene(c,7,13,22,7,color=GREEN)
        _text(c,54,49,'or',size=6.8,color=MUTED,align='center')
        _text(c,54,27,'or',size=6.8,color=MUTED,align='center')
        _curve(c,(83,61),(101,61),(101,45),(113,40),width=.75)
        _arrow(c,83,39,113,39,width=.75)
        _curve(c,(83,17),(101,17),(101,33),(113,38),width=.75)
        c.setFillColor(white);c.setStrokeColor(INK);c.circle(116,39,3.5,stroke=1,fill=1)
        targets=[(155,12),(155,27),(155,42),(155,57)]
        for xx,yy in targets:
            _arrow(c,120,39,xx-3,yy+3.5,color=GREEN_DARK,width=.7,head=2.7)
            c.setFillColor(GREEN);c.setStrokeColor(GREEN_DARK);c.setLineWidth(.65)
            c.rect(xx,yy,31,7,stroke=1,fill=1)


def draw_mudata(c, x, y, w, h):
    """Fitted data represented as linked count, guide and covariate matrices."""
    with _box(c,x,y,w,h,120,80):
        for xx,yy,ww,hh,col in [(16,24,57,40,HexColor('#C5DAE7')),(31,18,57,40,HexColor('#B0CDDF')),(46,12,57,40,BLUE)]:
            c.setFillColor(col);c.setStrokeColor(BLUE_DARK);c.setLineWidth(.85)
            c.roundRect(xx,yy,ww,hh,2,stroke=1,fill=1)
            c.setStrokeColor(Color(.26,.49,.62,alpha=.35));c.setLineWidth(.35)
            for dx in range(1,5):c.line(xx+dx*ww/5,yy+3,xx+dx*ww/5,yy+hh-3)
            for dy in range(1,4):c.line(xx+3,yy+dy*hh/4,xx+ww-3,yy+dy*hh/4)
        _text(c,60,0,'Fitted MuData',size=9,bold=True,align='center')


def draw_screen(c, x, y, w, h):
    """An explicitly schematic, unnumbered power grid with a budget contour."""
    with _box(c,x,y,w,h):
        cols=['#433E85','#355F8D','#27818E','#35A779','#8CC94A','#DCE319']
        gx,gy,cw,ch=18,18,16,7
        for row in range(6):
            for col in range(7):
                idx=min(5,max(0,(col+row)//2))
                c.setFillColor(HexColor(cols[idx]));c.rect(gx+col*cw,gy+row*ch,cw+.15,ch+.15,stroke=0,fill=1)
        c.setStrokeColor(INK);c.setLineWidth(1.2)
        p=c.beginPath();p.moveTo(18,53);p.lineTo(50,53);p.lineTo(50,46);p.lineTo(82,46);p.lineTo(82,39);p.lineTo(114,39);p.lineTo(114,32);p.lineTo(130,32);c.drawPath(p,stroke=1,fill=0)
        _text(c,74,3,'Depth',size=8.6,align='center')
        c.saveState();c.translate(7,38);c.rotate(90);_text(c,0,0,'Cells',size=8.6,align='center');c.restoreState()
        _text(c,143,48,'Power',size=8.8,bold=True)
        _text(c,143,34,'and cost',size=8.8)
        _text(c,143,20,'by design',size=8.3,color=MUTED)


def draw_calculator(c, x, y, w, h):
    """Symbolic tool window; not a claim to depict the actual app interface."""
    with _box(c,x,y,w,h,120,80):
        c.setFillColor(white);c.setStrokeColor(BLUE_DARK);c.setLineWidth(1)
        c.roundRect(14,9,92,62,4,stroke=1,fill=1)
        c.setFillColor(HexColor('#DFECF3'));c.roundRect(14,58,92,13,4,stroke=0,fill=1)
        c.setStrokeColor(BLUE_DARK);c.line(14,58,106,58)
        for xx in [21,27,33]:c.setFillColor(BLUE_DARK);c.circle(xx,65,1.4,stroke=0,fill=1)
        for yy,knob in [(46,36),(34,49),(22,30)]:
            c.setStrokeColor(LINE);c.setLineWidth(1.4);c.line(23,yy,60,yy)
            c.setFillColor(ORANGE);c.circle(knob,yy,3,stroke=0,fill=1)
        for xx,hh in [(72,13),(82,22),(92,32)]:
            c.setFillColor(BLUE);c.rect(xx,17,6,hh,stroke=0,fill=1)


def make_preview(path):
    from reportlab.pdfgen import canvas
    c=canvas.Canvas(str(path),pagesize=(520,560))
    for i,(name,fn) in enumerate([('Cis: central element, genes on both sides',draw_cis),('Trans: three alternative perturbation types',draw_trans),('Screen design icon (schematic)',draw_screen),('Fitted MuData',draw_mudata),('Calculator symbol',draw_calculator)]):
        yy=440-i*102
        _text(c,22,yy+91,name,size=11,bold=True)
        fn(c,24,yy,240,85)
        fn(c,300,yy+8,175,70)
    c.showPage();c.save()


if __name__=='__main__':
    from pathlib import Path
    make_preview(Path(__file__).parent/'cartoon_assets_preview.pdf')
