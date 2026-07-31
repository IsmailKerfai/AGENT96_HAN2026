"""Small HTML-to-PDF helper for the Agent96 submission report.

The report HTML is intentionally simple. This converter supports the tags used
in ``report/docs/agent96_submission_report.html`` and avoids browser-based PDF
generation so submission artifacts can be rebuilt from the command line.
"""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            "TitleMain",
            parent=styles["Title"],
            fontName="Times-Bold",
            fontSize=16,
            leading=18,
            alignment=TA_CENTER,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            "Authors",
            parent=styles["Normal"],
            fontName="Times-Roman",
            fontSize=11,
            alignment=TA_CENTER,
            spaceAfter=2,
        )
    )
    styles.add(
        ParagraphStyle(
            "Affiliation",
            parent=styles["Italic"],
            fontName="Times-Italic",
            fontSize=10,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#444444"),
            spaceAfter=14,
        )
    )
    styles.add(
        ParagraphStyle(
            "H2Custom",
            parent=styles["Heading2"],
            fontName="Times-Bold",
            fontSize=13,
            leading=15,
            spaceBefore=10,
            spaceAfter=6,
            borderWidth=0.5,
            borderColor=colors.HexColor("#888888"),
            borderPadding=2,
        )
    )
    styles.add(
        ParagraphStyle(
            "H3Custom",
            parent=styles["Heading3"],
            fontName="Times-Bold",
            fontSize=11.5,
            leading=13,
            spaceBefore=7,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            "BodyJustify",
            parent=styles["BodyText"],
            fontName="Times-Roman",
            fontSize=10.5,
            leading=13.8,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            "Abstract",
            parent=styles["BodyText"],
            fontName="Times-Roman",
            fontSize=10.2,
            leading=13,
            leftIndent=0.6 * cm,
            rightIndent=0.6 * cm,
            alignment=TA_JUSTIFY,
            spaceAfter=10,
        )
    )
    styles.add(
        ParagraphStyle(
            "Caption",
            parent=styles["Italic"],
            fontName="Times-Italic",
            fontSize=9.5,
            leading=11,
            alignment=TA_CENTER,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            "Equation",
            parent=styles["Italic"],
            fontName="Times-Italic",
            fontSize=10.5,
            leading=13,
            alignment=TA_CENTER,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            "Ref",
            parent=styles["BodyText"],
            fontName="Times-Roman",
            fontSize=9.3,
            leading=11.5,
            leftIndent=0.5 * cm,
            firstLineIndent=-0.5 * cm,
            alignment=TA_LEFT,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            "Cell",
            parent=styles["BodyText"],
            fontName="Times-Roman",
            fontSize=8.6,
            leading=10,
            alignment=TA_CENTER,
        )
    )
    styles.add(ParagraphStyle("HeaderCell", parent=styles["Cell"], fontName="Times-Bold"))
    styles.add(
        ParagraphStyle(
            "BulletBody",
            parent=styles["BodyText"],
            fontName="Times-Roman",
            fontSize=10.2,
            leading=12.5,
            spaceAfter=2,
        )
    )
    return styles


class _ReportParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.styles = _styles()
        self.in_body = False
        self.story = []
        self.capture: str | None = None
        self.capture_class = ""
        self.buffer: list[str] = []
        self.list_stack: list[str] = []
        self.current_list = None
        self.table = None
        self.row = None
        self.cell = None
        self.cell_tag = None
        self.in_references = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        cls = attrs.get("class", "")
        if tag == "body":
            self.in_body = True
            return
        if not self.in_body:
            return
        if tag == "br" and self.capture:
            self.buffer.append("<br/>")
            return
        if tag == "table":
            self.flush_capture()
            self.table = []
            return
        if tag == "tr" and self.table is not None:
            self.row = []
            return
        if tag in ("th", "td") and self.row is not None:
            self.cell = []
            self.cell_tag = tag
            return
        if tag in ("ul", "ol"):
            self.flush_capture()
            self.current_list = []
            self.list_stack.append(tag)
            return
        if tag == "li":
            self.flush_capture()
            self.capture = "li"
            self.buffer = []
            return
        if tag in ("h1", "h2", "h3", "p"):
            self.flush_capture()
            self.capture = tag
            self.capture_class = "references" if tag == "p" and self.in_references else cls
            self.buffer = []
            return
        if tag == "div" and cls in ("abstract", "caption", "authors", "affiliation", "eq"):
            self.flush_capture()
            self.capture = "div"
            self.capture_class = cls
            self.buffer = []
            return
        if tag == "div" and cls == "references":
            self.flush_capture()
            self.in_references = True
            return
        if tag in ("strong", "b") and self.capture:
            self.buffer.append("<b>")
        elif tag in ("em", "i") and self.capture:
            self.buffer.append("<i>")
        elif tag == "code" and self.capture:
            self.buffer.append('<font face="Courier">')
        elif tag == "sub" and self.capture:
            self.buffer.append("<sub>")
        elif tag == "sup" and self.capture:
            self.buffer.append("<super>")

    def handle_endtag(self, tag):
        if tag == "body":
            self.flush_capture()
            self.in_body = False
            return
        if not self.in_body:
            return
        if tag in ("strong", "b") and self.capture:
            self.buffer.append("</b>")
        elif tag in ("em", "i") and self.capture:
            self.buffer.append("</i>")
        elif tag == "code" and self.capture:
            self.buffer.append("</font>")
        elif tag == "sub" and self.capture:
            self.buffer.append("</sub>")
        elif tag == "sup" and self.capture:
            self.buffer.append("</super>")
        elif tag == "li":
            text = self.clean_buffer()
            if text and self.current_list is not None:
                self.current_list.append(
                    ListItem(Paragraph(text, self.styles["BulletBody"]), leftIndent=12)
                )
            self.capture = None
            self.buffer = []
        elif tag in ("ul", "ol"):
            if self.current_list:
                bullet_type = (
                    "1" if self.list_stack and self.list_stack[-1] == "ol" else "bullet"
                )
                self.story.append(
                    ListFlowable(
                        self.current_list, bulletType=bullet_type, leftIndent=18
                    )
                )
                self.story.append(Spacer(1, 4))
            if self.list_stack:
                self.list_stack.pop()
            self.current_list = None
        elif tag in ("h1", "h2", "h3", "p", "div") and self.capture:
            self.flush_capture()
            if tag == "div" and self.in_references:
                self.in_references = False
        elif tag in ("th", "td") and self.cell is not None:
            text = " ".join("".join(self.cell).split())
            style = self.styles["HeaderCell"] if self.cell_tag == "th" else self.styles["Cell"]
            self.row.append(Paragraph(escape(text), style))
            self.cell = None
            self.cell_tag = None
        elif tag == "tr" and self.row is not None and self.table is not None:
            if self.row:
                self.table.append(self.row)
            self.row = None
        elif tag == "table" and self.table is not None:
            if self.table:
                col_count = max(len(row) for row in self.table)
                widths = [16.2 * cm / col_count] * col_count
                table = Table(self.table, colWidths=widths, hAlign="CENTER")
                table.setStyle(
                    TableStyle(
                        [
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#555555")),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 4),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                            ("TOPPADDING", (0, 0), (-1, -1), 3),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                        ]
                    )
                )
                self.story.append(table)
            self.table = None

    def handle_data(self, data):
        if not self.in_body:
            return
        if self.cell is not None:
            self.cell.append(data)
        elif self.capture:
            self.buffer.append(escape(data))

    def clean_buffer(self):
        return " ".join("".join(self.buffer).split())

    def flush_capture(self):
        if not self.capture:
            return
        text = self.clean_buffer()
        if text:
            if self.capture == "h1":
                self.story.append(Paragraph(text, self.styles["TitleMain"]))
            elif self.capture == "h2":
                self.story.append(Paragraph(text, self.styles["H2Custom"]))
            elif self.capture == "h3":
                self.story.append(Paragraph(text, self.styles["H3Custom"]))
            elif self.capture == "p" and self.capture_class == "references":
                self.story.append(Paragraph(text, self.styles["Ref"]))
            elif self.capture == "p":
                self.story.append(Paragraph(text, self.styles["BodyJustify"]))
            elif self.capture_class == "abstract":
                self.story.append(Paragraph(text, self.styles["Abstract"]))
            elif self.capture_class == "caption":
                self.story.append(Paragraph(text, self.styles["Caption"]))
            elif self.capture_class == "authors":
                self.story.append(Paragraph(text, self.styles["Authors"]))
            elif self.capture_class == "affiliation":
                self.story.append(Paragraph(text, self.styles["Affiliation"]))
            elif self.capture_class == "eq":
                self.story.append(Paragraph(text, self.styles["Equation"]))
            else:
                self.story.append(Paragraph(text, self.styles["BodyJustify"]))
        self.capture = None
        self.capture_class = ""
        self.buffer = []


def html_to_pdf(html_path: Path | str, pdf_path: Path | str) -> None:
    html_path = Path(html_path)
    pdf_path = Path(pdf_path)
    parser = _ReportParser()
    parser.feed(html_path.read_text(encoding="utf-8"))
    parser.flush_capture()

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=2.2 * cm,
        leftMargin=2.2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title="Agent96: A Utility-Safe Hybrid Negotiator for HAN 2026",
        author="Team 406",
    )
    doc.build(parser.story)


if __name__ == "__main__":
    import argparse

    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("html", type=Path)
    arg_parser.add_argument("pdf", type=Path)
    args = arg_parser.parse_args()
    html_to_pdf(args.html, args.pdf)
