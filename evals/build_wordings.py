"""Regenerate fictional layout fixtures using uv run --no-project --with reportlab==5.2.0 evals/build_wordings.py."""

import json
from pathlib import Path

from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).with_name("wordings")
HEADER = ["Service", "In network", "Out of network", "Conditions"]


def write(code, name, sections, rows, *, phrases, topics):
    ROOT.mkdir(exist_ok=True)
    path = ROOT / f"{code}.pdf"
    pdf = Canvas(str(path), pagesize=(620, 650), invariant=1)
    pdf.setTitle(name)
    footer = "Fictional wording for testing only"

    def start():
        pdf.setFillColorRGB(0.03, 0.20, 0.30)
        pdf.setFont("Helvetica-Bold", 18)
        pdf.drawString(32, 608, name)
        pdf.setStrokeColorRGB(0.03, 0.57, 0.57)
        pdf.line(32, 594, 588, 594)
        pdf.setFont("Helvetica", 9)
        pdf.drawString(32, 26, footer)

    start()
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(32, 552, "Contents")
    pdf.setFont("Helvetica", 11)
    for n, (label, _, _) in enumerate(sections):
        pdf.drawString(32, 520 - n * 26, label)
        pdf.drawRightString(580, 520 - n * 26, str(2 + n // 5))
    pdf.showPage()
    for n, (label, _, body) in enumerate(sections):
        if n % 5 == 0:
            start()
        y = 552 - 106 * (n % 5)
        pdf.setFont("Helvetica-Bold", 12)
        pdf.drawString(32, y, label)
        pdf.setFont("Helvetica", 10)
        for i, line in enumerate(body.splitlines()):
            assert pdf.stringWidth(line, "Helvetica", 10) < 550
            pdf.drawString(32, y - 20 - i * 15, line)
        if n % 5 == 4:
            pdf.showPage()
    for page in range(2):
        start()
        pdf.setFont("Helvetica-Bold", 12)
        if page == 0:
            pdf.drawString(32, 555, "Annex A - Member costs")
        pdf.setFont("Courier", 10)
        for i, row in enumerate([HEADER, *rows[page * 3 : page * 3 + 3]]):
            y = 505 - 102 * i
            pdf.line(32, y + 21, 588, y + 21)
            for x, cell, width in zip(
                [32, 158, 260, 386], row, [20, 16, 20, 33], strict=True
            ):
                for j, line in enumerate(cell.splitlines()):
                    assert len(line) <= width, line
                    pdf.drawString(x, y - 16 * j, line)
        pdf.showPage()
    pdf.save()
    spec = {
        "plan_id": code,
        "plan_name": name,
        "version": "2026.1",
        "skip_pages": [1],
        "ignore_lines": [name, footer],
        "table_headers": [HEADER],
        "row_label_column": "Service",
        "wrap_last_column": True,
        "topics": topics,
        "search_phrases": phrases,
        "headings": {
            **{label: key for label, key, _ in sections},
            "Annex A - Member costs": "AX",
        },
    }
    path.with_suffix(".pdf.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    write(
        "BAY21",
        "Harbour Plus",
        [
            (
                "A.1.1 | Benefit year",
                "A.1.1",
                "The benefit year runs from the start date shown on the certificate, not January to December.",
            ),
            (
                "A.1.2 | Partner facility",
                "A.1.2",
                "A partner facility is a hospital on our network list on the date of admission. Check before each visit.",
            ),
            (
                "B.1(a) | Hospital accommodation",
                "B.1a",
                "We cover a shared room. If you choose a private room, you pay the extra room cost.\nThe upgrade does not reduce payment for medicines or diagnostic tests.",
            ),
            (
                "B.1(b) | Emergency admission",
                "B.1b",
                "For an emergency, get care first. Tell our helpline within 36 hours of admission.\nA delay caused by incapacity may be explained in writing.",
            ),
            (
                "B.2(i) | Home nursing rider",
                "B.2i",
                "Home nursing after discharge is optional. It must be listed on the certificate.\nWith the rider, a registered nurse is covered for up to 12 visits after an eligible admission.",
            ),
            (
                "B.2(ii) | Recovery travel",
                "B.2ii",
                "Recovery travel is an optional add-on. Only a return journey from hospital to home is eligible.\nKeep the original taxi receipt. The limit is INR 850 per admission.",
            ),
            (
                "C.1 | Waiting for planned surgery",
                "C.1",
                "Planned knee replacement has a 16 month waiting period. The wait does not apply after an accident.",
            ),
            (
                "C.2 | Dental exclusion",
                "C.2",
                "Routine dental work is excluded. Emergency repair of natural teeth following an accident is covered.",
            ),
            (
                "D.1 | File a reimbursement claim",
                "D.1",
                "Upload the itemised bill, proof of payment and discharge note within 28 days after discharge.\nIf originals are requested, send them within a further 10 days.",
            ),
            (
                "D.2 | Renewal and unused visits",
                "D.2",
                "Unused nursing visits expire at renewal. They cannot be carried forward or exchanged for cash.",
            ),
        ],
        [
            [
                "MRI scan",
                "INR 500",
                "INR 2300",
                "Referral needed.\nApproval before booking.",
            ],
            [
                "Physiotherapy",
                "INR 150",
                "INR 600",
                "Eight visits per year.\nNo rollover.",
            ],
            ["Blood tests", "Nil", "INR 250", "Prescription required."],
            ["Eye exam", "INR 120", "Not covered", "One exam per year."],
            [
                "Urgent care",
                "INR 350",
                "INR 700",
                "No referral required.\nExcludes home visits.",
            ],
            ["Video consultation", "Nil", "Not covered", "Use the member app."],
        ],
        phrases={
            "A.1.1": ["benefit year"],
            "A.1.2": ["partner facility", "network list"],
            "B.1a": ["private room", "shared room", "room upgrade"],
            "B.1b": ["emergency admission", "helpline", "rushed to hospital"],
            "B.2i": ["home nursing", "nurse", "nursing rider"],
            "B.2ii": ["recovery travel", "taxi", "journey home"],
            "C.1": ["knee replacement"],
            "C.2": ["dental"],
            "D.1": ["reimbursement", "paperwork", "originals"],
            "D.2": [
                "unused visits",
                "carry forward",
                "carry them forward",
                "nursing visits",
            ],
        },
        topics={"B.1a": "room", "D.1": "claims"},
    )
    write(
        "CED22",
        "Cedar Choice",
        [
            (
                "Part I - Coverage cycle",
                "I",
                "The coverage cycle is the calendar year. All service allowances reset on January 1.",
            ),
            (
                "Part II - Network status",
                "II",
                "Network status is checked on the day treatment starts. A previously listed clinic can leave the network.",
            ),
            (
                "III(a) - Room upgrades",
                "IIIa",
                "A private room is included. Suites are not included. The patient pays the difference for a suite.",
            ),
            (
                "III(b) - Emergency admission",
                "IIIb",
                "No advance authorisation is needed for an emergency admission. Contact the help desk within 18 hours.",
            ),
            (
                "IV - Home nursing",
                "IV",
                "Home nursing is included for six visits after an approved admission. A discharge referral is required.",
            ),
            (
                "V - Travel allowance",
                "V",
                "The travel allowance pays for an ambulance to hospital in an emergency, up to INR 3200.\nTravel home after treatment is not covered.",
            ),
            (
                "VI - Planned surgery",
                "VI",
                "Planned knee replacement is covered after nine continuous months. Accidental injury waives this wait.",
            ),
            (
                "VII - Dental care",
                "VII",
                "Dental cleanings are not covered. Repair of teeth damaged in an accident requires emergency admission.",
            ),
            (
                "VIII - Claim paperwork",
                "VIII",
                "Submit the hospital invoice and discharge summary within 42 days. Electronic copies are accepted.",
            ),
            (
                "IX - Renewing cover",
                "IX",
                "You can renew during a 20 day grace period. Services during the gap are not covered.",
            ),
        ],
        [
            [
                "MRI scan",
                "INR 300",
                "Not covered",
                "Prior approval needed.\nReferral alone is insufficient.",
            ],
            [
                "Physiotherapy",
                "INR 100",
                "INR 550",
                "Ten visits per year.\nReferral required.",
            ],
            ["Blood tests", "INR 50", "INR 300", "No referral required."],
            ["Eye exam", "Nil", "INR 500", "One exam per year."],
            ["Urgent care", "INR 250", "INR 650", "Open every day.\nNo home service."],
            ["Video consultation", "INR 80", "Not covered", "Use a listed provider."],
        ],
        phrases={
            "I": ["coverage cycle", "allowances reset"],
            "II": ["network list", "network status"],
            "IIIa": ["private room", "suite", "room upgrade"],
            "IIIb": ["emergency admission", "help desk"],
            "IV": ["home nursing", "nurse", "nursing visits"],
            "V": ["ambulance", "travel allowance", "travel home"],
            "VI": ["knee replacement"],
            "VII": ["dental"],
            "VIII": ["paperwork", "hospital invoice", "discharge summary"],
            "IX": ["grace period", "renewal"],
        },
        topics={"IIIa": "room", "V": "ambulance", "VIII": "claims"},
    )
