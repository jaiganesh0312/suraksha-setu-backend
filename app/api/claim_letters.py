"""Render the officer's recorded decision or finance confirmation, never an AI decision."""

from io import BytesIO
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

from app.api.member_documents import money, register_fonts


def letter(row, event):
    config = register_fonts()
    out = BytesIO()
    pdf = Canvas(out, pagesize=A4)
    status = event["status"]
    title = {
        "rejected": "Claim rejection",
        "approved": "Claim approval",
        "partially_approved": "Partial claim approval",
        "settled": "Settlement receipt",
    }[status]
    pdf.setTitle(title)
    pdf.setAuthor("SurakshaSetu")

    def header():
        pdf.setFillColor(HexColor("#141B2D"))
        pdf.drawImage(
            str(Path(__file__).resolve().parents[1] / "assets" / "suraksha-setu.png"),
            36,
            765,
            52,
            52,
            mask="auto",
        )
        pdf.setFont("DejaVuSans-Bold", 17)
        pdf.drawString(94, 784, "SurakshaSetu")
        pdf.setFont("DejaVuSans", 9)
        pdf.drawRightString(552, 788, row["id"])
        pdf.drawString(42, 44, config.issuer)
        pdf.drawRightString(552, 44, f"Page {pdf.getPageNumber()}")
        pdf.setStrokeColor(HexColor("#ff5a4e"))
        pdf.line(42, 761, 552, 761)
        pdf.setFont("DejaVuSans-Bold", 23)
        pdf.drawString(42, 712, title)

    header()
    y = 674

    def line(label, value):
        nonlocal y
        parts = []
        for word in str(value).split():
            if len(word) > 50:
                parts.extend(word[i : i + 30] for i in range(0, len(word), 30))
            else:
                parts.append(word)
        for i, part in enumerate(simpleSplit(" ".join(parts), "DejaVuSans", 10, 365)):
            if y < 90:
                pdf.showPage()
                header()
                y = 674
            if not i:
                pdf.setFont("DejaVuSans-Bold", 10)
                pdf.drawString(42, y, label)
            pdf.setFont("DejaVuSans", 10)
            pdf.drawString(182, y, part)
            y -= 16
        y -= 12

    line("Recorded", event["recorded_at"].strftime("%d %b %Y"))
    line("Policy", row["policy_id"])
    line("Plan", f"{row['plan_name']} · v{row['wording_version']}")
    line("Patient", row["details"]["patient"])
    line("Hospital", row["details"]["hospital"])
    line("Claimed", money(row["billed"]))
    if status != "rejected":
        for d in row["deductions"]:
            line("Deduction", money(d["amount"]) + " · " + d["reason"])
        line("Approved", money(row["approved"]))
    if event["note"]:
        line("Explanation", event["note"])
    if status == "settled":
        line(
            "Paid to",
            "Hospital" if row["details"]["kind"] == "cashless" else "Claimant",
        )
        line("Transfer reference", row["settlement_ref"])
    elif status == "rejected":
        line(
            "Review options",
            "Open the claim to appeal or raise a grievance. See the enrolled policy wording for the grievance procedure.",
        )
    else:
        line(
            "Next step",
            "Approval is separate from payment. Check Claims for the settlement receipt once finance confirms the transfer.",
        )
    pdf.save()
    return out.getvalue()
