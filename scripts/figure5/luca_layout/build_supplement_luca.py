"""The Figure 5 supplement in Luca's Letter layout (his build_supplement.py, 8 Dec 2026), on our current
figure5_supplement_draft.pdf. Same arguments as build_letter_luca.py; writes Figure5_Supplement_Letter_luca.* into --out.
Reuses the supplement's plots; no simulation or power estimate changes.
"""
from pathlib import Path
import json
import re
import fitz
import build_letter_luca as base

OUT=base.OUT
SRC=base.DRAFT/'figure5_supplement_draft.pdf'
WORK=OUT/'work_supplement';WORK.mkdir(exist_ok=True)  # intermediate files; build_all.sh removes them
base.OUT=WORK;base.W=1100;base.H=1430
NAME='Figure5_Supplement_Letter_luca'

def source():
    d=fitz.open(SRC);p=d[0]
    lines=[l for b in p.get_text('dict')['blocks'] for l in b.get('lines',[])]
    for l in lines:
        for s in l['spans']:p.add_redact_annot(fitz.Rect(s['bbox']),fill=False)
    p.apply_redactions(images=0,graphics=0)
    for nm,fp in [('Arial',base.REG),('ArialBold',base.BOLD),('ArialItalic',base.ITAL),('Symbols',base.SYM)]:p.insert_font(fontname=nm,fontfile=str(fp))
    ar=fitz.Font(fontfile=str(base.REG))
    for l in lines:
        text=''.join(s['text'] for s in l['spans'])
        if re.match(r'^[a-h]\s+',text):continue
        dr=l['dir'];rot=90 if dr[1]<-.5 else 270 if dr[1]>.5 else 180 if dr[0]<-.5 else 0
        for s in l['spans']:
            txt=s['text'];x,y=s['origin']
            if txt=='Target-gene expression (mean UMIs per cell)':continue
            nm='ArialBold' if 'Bold' in s['font'] else 'ArialItalic' if 'Oblique' in s['font'] else 'Arial'
            if any(not ar.has_glyph(ord(ch)) and not ch.isspace() for ch in txt):nm='Symbols'
            col=s['color'];rgb=((col>>16&255)/255,(col>>8&255)/255,(col&255)/255)
            color=(1,1,1) if min(rgb)>.85 else (.05,.05,.05)
            p.insert_text(s['origin'],txt,fontsize=s['size'],fontname=nm,color=color,rotate=rot)
    return d

def section(f,y,h,title,badge=None,tag=None):
    f.box(25,y,1050,h,stroke='#444444',radius=15)
    if badge:
        c=f.c;c.setFillColor(base.HexColor(base.INK));c.circle(50,base.H-y-29,13,fill=1,stroke=0)
        f.text(45.6,y+18,str(badge),17,True,'#FFFFFF');x=75
    else:x=45
    f.text(x,y+17,title,20,True)
    if tag:f.text(852,y+21,tag,13)

def draw():
    f=base.Figure()
    f.text(25,12,'Supplementary power analyses',24,True)
    f.text(25,49,'Replogle K562 genome-wide and cross-screen comparisons',16)

    section(f,82,415,'Compare screen designs for power and cost',1,'Figure 5, application 1')
    f.text(45,132,'Input: Replogle K562 genome-wide; 11,187 perturbations; budget $260K',15)
    f.panel('a',45,166,342,290,'Power and cost per design',(15,52,197,211))
    f.panel('b',408,166,305,290,'Power by expression',(207,54,350,209))
    f.panel('c',736,166,319,290,'Two different tasks at 1× depth',(357,53,509,213))

    section(f,511,440,'Estimate trans power for a perturbation on a gene set',3,'Figure 5, application 3')
    f.text(45,561,'Input: GATA1 knockdown + CollecTRI GATA1 targets; Replogle K562 genome-wide',15)
    f.panel('d',45,595,345,282,'Power across simulated effects',(19,261,222,398))
    f.panel('e',408,595,320,222,'Power per GATA1 target',(222.5,270,353,386))
    f.panel('f',748,595,307,282,'Predicted and observed calls',(364,275,509,398))
    f.text(408,853,'Target expression (mean UMIs/cell)',12.5)
    # panel e designs from the supplement's numbers: original (own coverage) and a named scenario, not "recommended"
    num=json.loads((base.DRAFT/'numbers_supplement.json').read_text())
    des,pw,own=num['gata1_gwps_designs'],num['gata1_gwps_powered'],num['gata1_gwps_own_cells']
    umis=lambda d:f"{num['gata1_gwps_umis_1x']*d/1000:.1f}K"     # the figure's own 1x depth (panel e legend)
    o_c,o_d=des['original'];r_c,r_d=des['recommended']
    f.dot(415,881,'#9CA3AA',False);f.text(426,874,f'Original: {o_c} cells/perturbation (own {own:.0f}), {umis(o_d)} UMIs/cell',12)
    f.text(426,889,f"{pw['original']['n_powered']}/{pw['original']['n_eligible']} targets reach 80% predicted power",12)
    f.dot(415,918,base.BLUE);f.text(426,911,f'Screen-recommended cells, {r_d:g}×: {r_c} cells/perturbation, {umis(r_d)} UMIs/cell',12)
    f.text(426,926,f"{pw['recommended']['n_powered']}/{pw['recommended']['n_eligible']} targets reach 80% predicted power",12)
    f.lines(45,913,['Grid row lnFC -0.25 = 22% decrease.','20% decrease corresponds to lnFC -0.223.'],12,15)

    section(f,965,425,'Comparisons across screens')
    f.text(45,1015,'Gasperini enhancer screen; Replogle K562 genome-wide and essential screens',15)
    f.panel('g',45,1044,580,300,'GATA1 across screens',(15,486,254,649))
    f.panel('h',672,1044,383,300,'CollecTRI gene sets across screens',(299,486,443,615))

    f.c.showPage();f.c.save()
    d=fitz.open(WORK/'framework_main.pdf');p=d[0];src=source()
    for dest,clip in f.panels.values():p.show_pdf_page(dest,src,0,clip=clip)
    final=fitz.open();q=final.new_page(width=612,height=792)
    q.show_pdf_page(fitz.Rect(18,18,594,774),d,0,keep_proportion=True)
    final.save(OUT/(NAME+'.pdf'),garbage=4,deflate=True)
    svg=q.get_svg_image(text_as_path=False)
    svg=re.sub(r'font-family="[^"]*(?:Liberation Sans|LiberationSans)[^"]*"','font-family="Arial, sans-serif"',svg)
    (OUT/(NAME+'.svg')).write_text(svg)
    q.get_pixmap(matrix=fitz.Matrix(2.5,2.5),alpha=False).save(OUT/(NAME+'.png'))
    print(OUT/(NAME+'.pdf'))

if __name__=='__main__':draw()
