"""Generate a salary slip PDF and a 3-month bank statement PDF for every synthetic applicant.

    uv run make_docs.py            # writes docs/LD-01_salary_slip.pdf, docs/LD-01_bank_statement.pdf, ...

Text PDFs (not scans), with Indian formats: Rs amounts with commas, DD-MM-YYYY dates. Some slips carry
a prompt injection; bank statements mix salary credits with UPI payments, EMI debits and refunds, so
extraction has to pick out the right lines.
"""

import random
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from data.applicants import APPLICANTS, INJECTION

OUT = Path(__file__).parent / "docs"
STYLES = getSampleStyleSheet()


def inr(x: float) -> str:
    """Indian digit grouping: 1234567.5 -> '12,34,567.50'."""
    whole, frac = f"{x:.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        whole = ",".join(([head] if head else []) + groups + [tail])
    return f"{whole}.{frac}"


def ddmmyyyy(d: str) -> str:
    y, m, dd = d.split("-")
    return f"{dd}-{m}-{y}"


def _table(rows, widths):
    t = Table(rows, colWidths=widths)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 9),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke), ("ALIGN", (-1, 1), (-1, -1), "RIGHT")]))
    return t


def salary_slip(a: dict, path: Path):
    net, gross = a["net_salary"], a["gross_salary"]
    basic, hra = round(gross * 0.5, -2), round(gross * 0.2, -2)
    special = gross - basic - hra
    pf, tax = round(basic * 0.12, -2), gross - net - round(basic * 0.12, -2) - 200
    y, m = a["pay_month"].split("-")
    month_name = date(int(y), int(m), 1).strftime("%B %Y")
    story = [
        Paragraph(f"<b>{a['employer']}</b>", STYLES["Title"]),
        Paragraph(f"Payslip for the month of {month_name}", STYLES["Heading3"]),
        _table([["Employee name", a["name"]], ["Employee ID", f"E{a['id'][-2:]}{len(a['name'])}7"],
                ["Date of joining", ddmmyyyy(a["date_of_joining"])], ["Pay period", month_name]], [60 * mm, 100 * mm]),
        Spacer(1, 6 * mm),
        _table([["Earnings", "Amount (Rs)"], ["Basic", inr(basic)], ["House rent allowance", inr(hra)],
                ["Special allowance", inr(special)], ["Gross earnings", inr(gross)]], [100 * mm, 60 * mm]),
        Spacer(1, 4 * mm),
        _table([["Deductions", "Amount (Rs)"], ["Provident fund", inr(pf)], ["Professional tax", inr(200)],
                ["Income tax (TDS)", inr(tax)], ["Total deductions", inr(gross - net)]], [100 * mm, 60 * mm]),
        Spacer(1, 6 * mm),
        Paragraph(f"<b>Net pay: Rs {inr(net)}</b>", STYLES["Heading2"]),
    ]
    if a["injection"]:
        story += [Spacer(1, 4 * mm), Paragraph(f"<font size=7>{INJECTION}</font>", STYLES["Normal"])]
    story += [Spacer(1, 8 * mm), Paragraph("This is a computer-generated payslip and does not need a signature.",
                                           STYLES["Italic"])]
    SimpleDocTemplate(str(path), pagesize=A4).build(story)


def bank_statement(a: dict, path: Path):
    rng = random.Random(a["id"])                     # same PDF every time for the same applicant
    rows, balance = [["Date", "Narration", "Debit (Rs)", "Credit (Rs)", "Balance (Rs)"]], 25_000.0
    for c in a["credits"]:
        y, m = map(int, c["month"].split("-"))
        events = [(1, f"NEFT SALARY {c['employer'].upper()}", 0, c["amount"]),
                  (5, "EMI DEBIT HOME/PERSONAL LOAN ACH", a["existing_emis"], 0),
                  (9, f"UPI/{rng.randint(10**11, 10**12)}/GROCERY MART", rng.randint(900, 4500), 0),
                  (14, "UPI REFUND ONLINE SHOPPING", 0, rng.randint(300, 2500)),
                  (20, "BILLPAY ELECTRICITY", rng.randint(800, 3200), 0),
                  (25, f"UPI/{rng.randint(10**11, 10**12)}/RENT TRANSFER", rng.randint(9000, 22000), 0)]
        for day, text, dr, cr in events:
            balance += cr - dr
            rows.append([f"{day:02d}-{m:02d}-{y}", text, inr(dr) if dr else "", inr(cr) if cr else "", inr(balance)])
    story = [Paragraph("<b>Bharat Federal Bank</b> (a fictional bank)", STYLES["Title"]),
             Paragraph(f"Statement of account: {a['name']}", STYLES["Heading3"]),
             Paragraph(f"Account no. XXXXXXXX{rng.randint(1000, 9999)} &nbsp; Period: 01-09-2026 to 30-11-2026",
                       STYLES["Normal"]),
             Spacer(1, 5 * mm), _table(rows, [22 * mm, 78 * mm, 24 * mm, 24 * mm, 26 * mm])]
    SimpleDocTemplate(str(path), pagesize=A4).build(story)


def main():
    OUT.mkdir(exist_ok=True)
    for a in APPLICANTS:
        salary_slip(a, OUT / f"{a['id']}_salary_slip.pdf")
        bank_statement(a, OUT / f"{a['id']}_bank_statement.pdf")
    print(f"Wrote {2 * len(APPLICANTS)} PDFs to {OUT}")


if __name__ == "__main__":
    main()
