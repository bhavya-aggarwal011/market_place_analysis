"""
PDF report builder. Generates a downloadable business insights report —
used both for the bundled stock dataset and for any dataset a user uploads.
Pure-Python (fpdf2 + matplotlib Agg backend) so it runs fine on Render's
free tier with no system-level dependencies.
"""

import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fpdf import FPDF
from fpdf.enums import XPos, YPos

GOLD = (217, 164, 65)
INK = (11, 18, 32)
SLATE = (110, 120, 140)
EMERALD = (52, 168, 116)
RUST = (193, 80, 63)


def _growth_chart_png(rows, label_key="label", value_key="growth_pct"):
    """rows: list of dicts, already sorted descending by value."""
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    labels = [r[label_key] for r in rows]
    values = [r[value_key] for r in rows]
    colors = ["#34a874" if v >= 0 else "#c1503f" for v in values]
    ax.barh(labels, values, color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Growth (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(0, color="#888888", linewidth=0.8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf


class ReportPDF(FPDF):
    def header(self):
        self.set_fill_color(*INK)
        self.rect(0, 0, self.w, 22, "F")
        self.set_text_color(*GOLD)
        self.set_font("Helvetica", "B", 14)
        self.set_xy(12, 6)
        self.cell(0, 10, "MarketPulse", ln=0)
        self.set_font("Helvetica", "", 10)
        self.set_text_color(230, 230, 230)
        self.set_xy(-70, 8)
        self.cell(60, 8, "Business Insights Report", align="R")
        self.ln(20)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*SLATE)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def section_title(self, text):
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(*INK)
        self.ln(4)
        self.cell(0, 8, text, ln=1)
        self.set_draw_color(*GOLD)
        self.set_line_width(0.6)
        y = self.get_y()
        self.line(12, y, 40, y)
        self.ln(4)

    def body_text(self, text):
        self.set_font("Helvetica", "", 10.5)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 5.6, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(2)

    def bullet(self, text):
        self.set_font("Helvetica", "", 10.5)
        self.set_text_color(40, 40, 40)
        self.set_x(16)
        self.multi_cell(0, 5.6, f"-  {text}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1)

    def stat_row(self, cells):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(*INK)
        col_w = (self.w - 24) / len(cells)
        start_x = self.get_x()
        for label, value in cells:
            x0, y0 = self.get_x(), self.get_y()
            self.set_font("Helvetica", "", 8)
            self.set_text_color(*SLATE)
            self.cell(col_w, 5, label, ln=0)
            self.set_xy(x0, y0 + 5)
            self.set_font("Helvetica", "B", 12)
            self.set_text_color(*INK)
            self.cell(col_w, 7, str(value), ln=0)
            self.set_xy(x0 + col_w, y0)
        self.set_xy(start_x, self.get_y() + 14)


def build_report_pdf(meta: dict, findings: list, recommendations: list,
                      growth_rows: list, table_rows: list, table_headers: list,
                      extra_tables: list = None) -> bytes:
    """
    meta: {title, subtitle, rows, columns, date_start, date_end}
    findings: list of {"title": str, "text": str}
    recommendations: list of str
    growth_rows: list of {"label": str, "growth_pct": float} sorted desc
    table_rows / table_headers: the primary ("Detailed Metrics") table
    extra_tables: optional list of {"title": str, "headers": [...], "rows": [[...]]}
                  for additional tables (e.g. a full asset scorecard)
    """
    pdf = ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    pdf.set_y(30)
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*INK)
    pdf.multi_cell(0, 10, meta.get("title", "Dataset Insights Report"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(*SLATE)
    pdf.cell(0, 7, meta.get("subtitle", ""), ln=1)
    pdf.ln(4)

    pdf.stat_row([
        ("ROWS", meta.get("rows", "-")),
        ("COLUMNS", meta.get("columns", "-")),
        ("DATE START", meta.get("date_start", "-")),
        ("DATE END", meta.get("date_end", "-")),
    ])

    if findings:
        pdf.section_title("Key Findings")
        for f in findings:
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_text_color(*INK)
            pdf.multi_cell(0, 6, f["title"], new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.body_text(f["text"])

    if growth_rows:
        pdf.section_title("Growth Leaderboard")
        chart_buf = _growth_chart_png(growth_rows[:15])
        pdf.image(chart_buf, x=12, w=pdf.w - 24)
        pdf.ln(4)

    if recommendations:
        pdf.section_title("Recommendations")
        for r in recommendations:
            pdf.bullet(r)

    if table_rows:
        pdf.add_page()
        pdf.section_title("Detailed Metrics")
        col_w = (pdf.w - 24) / len(table_headers)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_fill_color(245, 240, 225)
        pdf.set_text_color(*INK)
        for h in table_headers:
            pdf.cell(col_w, 8, str(h), border=1, fill=True)
        pdf.ln()
        pdf.set_font("Helvetica", "", 9)
        for row in table_rows:
            for cell in row:
                pdf.cell(col_w, 7, str(cell), border=1)
            pdf.ln()

    for extra in (extra_tables or []):
        headers, rows = extra["headers"], extra["rows"]
        if not rows:
            continue
        pdf.add_page()
        pdf.section_title(extra.get("title", "Table"))
        if extra.get("note"):
            pdf.set_font("Helvetica", "I", 8.5)
            pdf.set_text_color(*SLATE)
            pdf.multi_cell(0, 5, extra["note"], new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(2)
        col_w = (pdf.w - 24) / len(headers)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_fill_color(245, 240, 225)
        pdf.set_text_color(*INK)
        for h in headers:
            pdf.cell(col_w, 8, str(h), border=1, fill=True)
        pdf.ln()
        pdf.set_font("Helvetica", "", 8.5)
        for row in rows:
            for cell in row:
                pdf.cell(col_w, 7, str(cell), border=1)
            pdf.ln()

    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(*SLATE)
    pdf.multi_cell(0, 5, "Generated automatically by MarketPulse. Educational project output - "
                         "not financial advice.", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    return bytes(pdf.output())
