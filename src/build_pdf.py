"""Render the final report Markdown as a submission PDF.

Requires reportlab and DejaVu Serif fonts: FONT_DIR, else the Linux system folder, else
the copy that ships with matplotlib.
Run python -m src.build_report first.
"""
import os
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
)

from src.build_report import AUTHORS, COURSE, DATE, TITLE, OUT_MD

def build():
    font_dir = Path(os.environ.get("FONT_DIR", "/usr/share/fonts/truetype/dejavu"))
    if not (font_dir / "DejaVuSerif.ttf").exists():
        # matplotlib ships the DejaVu fonts, so use them when the system has none (macOS).
        import matplotlib
        font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, file in [("Serif", "DejaVuSerif.ttf"), ("SerifBold", "DejaVuSerif-Bold.ttf"),
                       ("SerifItalic", "DejaVuSerif-Italic.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(font_dir / file)))
    pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="SerifBold", italic="SerifItalic", boldItalic="SerifBold")
    styles = getSampleStyleSheet()
    body = ParagraphStyle("Body", fontName="Serif", fontSize=10.5, leading=15, spaceAfter=7)
    heading = ParagraphStyle("Head", parent=body, fontName="SerifBold", fontSize=15, leading=19, spaceBefore=12, keepWithNext=True)
    sub = ParagraphStyle("Sub", parent=heading, fontSize=11, leading=15)
    caption = ParagraphStyle("Caption", parent=body, fontName="SerifItalic", fontSize=9, leading=12)
    cell = ParagraphStyle("Cell", parent=body, fontSize=8, leading=11, spaceAfter=0)
    cover = ParagraphStyle("Cover", parent=body, alignment=TA_CENTER, fontSize=12, leading=20)
    cover_title = ParagraphStyle("CoverTitle", parent=cover, fontName="SerifBold", fontSize=20, leading=28, spaceAfter=30)
    def markup(line):
        line = escape(line)
        line = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
        line = re.sub(r"\*(.+?)\*", r"<i>\1</i>", line)
        return line
    def paragraph(line, style=body):
        return Paragraph(markup(line), style)
    story = [Spacer(1, 1.5*inch), paragraph(TITLE, cover_title)]
    for line in (AUTHORS, *COURSE.split(" | "), DATE):
        story.append(paragraph(line, cover))
    story.append(PageBreak())
    lines = OUT_MD.read_text().splitlines()
    i = lines.index("## Introduction")
    width = 6.8*inch
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line == "---":
            continue
        if line.startswith("## "):
            story.append(paragraph(line[3:], heading))
        elif line.startswith("### "):
            story.append(paragraph(line[4:], sub))
        elif line.startswith("|"):
            rows = [line]
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i]); i += 1
            data = [[paragraph(c.strip(), cell) for c in row.strip("|").split("|")] for j,row in enumerate(rows) if j != 1]
            n = len(data[0])
            table = Table(data, colWidths=[width/n]*n, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e8ebee")),
                ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#b5b5b5")), ("VALIGN",(0,0),(-1,-1),"TOP"),
                ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
            story.extend([table, Spacer(1,9)])
        elif line.startswith("!["):
            path = OUT_MD.parent / re.match(r"!\[.*?\]\((.*?)\)", line).group(1)
            image = Image(str(path)); scale = min(width/image.imageWidth, 3.8*inch/image.imageHeight)
            image.drawWidth = image.imageWidth*scale; image.drawHeight = image.imageHeight*scale
            block = [image]
            while i < len(lines) and not lines[i].strip(): i+=1
            if i < len(lines) and lines[i].startswith("*Figure"):
                block.append(paragraph(lines[i], caption)); i+=1
            story.append(KeepTogether(block))
        else:
            story.append(paragraph(line))
    def footer(canvas, doc):
        canvas.setFont("Serif", 9)
        canvas.drawRightString(7.7*inch, 0.45*inch, str(doc.page))
    out = OUT_MD.with_suffix(".pdf")
    SimpleDocTemplate(str(out), pagesize=(8.5*inch,11*inch), leftMargin=.85*inch,
                      rightMargin=.85*inch, topMargin=.75*inch, bottomMargin=.75*inch,
                      title=TITLE, author=AUTHORS).build(story, onFirstPage=footer, onLaterPages=footer)
    return out

if __name__ == "__main__":
    print(build())
