"""Downloads built exclusively from the signed-in member's enrollment and ledger."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import NAMESPACE_URL, uuid5

from fastapi import APIRouter, Depends, HTTPException, Response
from psycopg.rows import dict_row
from pydantic_settings import BaseSettings, SettingsConfigDict
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from app.api.auth import SessionOwner, accounts_only, transaction
from app.db.payments import COUNTS, today
from app.rag import documents
from app.rag.revisions import revision

router = APIRouter(dependencies=[Depends(accounts_only)])


class DocumentSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="DOCUMENT_", extra="ignore"
    )
    font_dir: Path = Path("/usr/share/fonts/truetype/dejavu")
    issuer: str = "Surakshit Bharat General Insurance Company (fictional)"
    gstin: str = ""


def wording(row):
    path = documents.catalog().get(row["plan_id"])
    if path and path.suffix.lower() == ".pdf":
        try:
            expected = revision(path)
            first = documents.index(path).chunks[0]
            content = path.read_bytes()
            if (
                (first.plan_id, first.plan_name, first.version)
                == (row["plan_id"], row["plan_name"], row["wording_version"])
                and revision(path) == expected
                and sha256(content).hexdigest() == expected[0][1]
                and content.startswith(b"%PDF-")
            ):
                return content
        except (OSError, ValueError, IndexError):
            pass
    raise HTTPException(
        409, "Your exact policy wording is unavailable. Please contact support."
    )


def money(amount):
    digits = str(amount)
    head, tail = digits[:-3], digits[-3:]
    while head:
        head, tail = head[:-2], head[-2:] + "," + tail
    return "₹" + tail


def payment_method(payment):
    method = payment["method"] or payment["reported_method"]
    if not method:
        return "Not recorded"
    label = "Net banking" if method.upper() == "NETBANKING" else method
    return label if payment["method"] else f"{label} (customer reported)"


_font_lock = Lock()


def register_fonts():
    config = DocumentSettings()
    with _font_lock:
        for face in ("DejaVuSans", "DejaVuSans-Bold"):
            if face not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(
                    TTFont(face, str(config.font_dir / (face + ".ttf")))
                )
    return config


def render(row, payment=None):
    config = register_fonts()
    output = BytesIO()
    page = Canvas(output, pagesize=A4)
    title = "Payment receipt" if payment else "Policy certificate"
    page.setTitle(title)
    page.setAuthor("SurakshaSetu")
    ink, muted = "#141B2D", "#4E5461"
    left, right = 42, A4[0] - 42

    def text(value, x, y, size=10, color=ink, bold=False, align_right=False):
        face = "DejaVuSans-Bold" if bold else "DejaVuSans"
        page.setFillColor(HexColor(color))
        page.setFont(face, size)
        if align_right:
            x -= page.stringWidth(value, face, size)
        page.drawString(x, y, value)

    def rule(y):
        page.setStrokeColor(HexColor("#D6E0E4"))
        page.setLineWidth(0.6)
        page.line(left, y, right, y)

    logo = Path(__file__).resolve().parents[1] / "assets" / "suraksha-setu.png"
    page.drawImage(str(logo), left - 5, 764, width=52, height=52, mask="auto")
    text("SurakshaSetu", 94, 784, 18, ink, True)
    text(
        "PREMIUM PAYMENTS" if payment else "MEMBER DOCUMENTS",
        right,
        787,
        9,
        muted,
        True,
        True,
    )
    rule(764)
    text(title, left, 721, 25, ink, True)
    text(row["plan_name"], left, 693, 15, muted)
    page.setFillColor(HexColor("#F8F7F2"))
    page.roundRect(left, 588, right - left, 82, 9, stroke=0, fill=1)
    page.setFillColor(HexColor("#FF5A4E"))
    page.roundRect(left, 598, 3, 62, 1.5, stroke=0, fill=1)
    text("AMOUNT RECEIVED" if payment else "SUM INSURED", left + 18, 644, 9, ink, True)
    text(
        money(payment["amount"] if payment else row["si"]),
        left + 18,
        606,
        24,
        ink,
        True,
    )
    text(
        "PAID" if payment else row["status"].upper(),
        right - 18,
        620,
        12,
        ink,
        True,
        True,
    )

    fields = []
    if payment:
        serial = uuid5(
            NAMESPACE_URL, "surakshasetu:receipt:" + payment["id"]
        ).hex.upper()
        fields.extend(
            [
                ("Receipt number", "SS-R-" + serial),
                ("Payment date", payment["paid_on"].strftime("%d %b %Y")),
                (
                    "Installment",
                    f"{payment['installment_no']} of {COUNTS[row['frequency']]}",
                ),
                ("Payment method", payment_method(payment)),
                ("Razorpay order / link", payment["gateway_order"]),
                ("Razorpay payment", payment["payment_id"]),
                ("Ledger reference", payment["id"]),
            ]
        )
    fields.extend(
        [
            ("Policyholder", row["name"]),
            ("Email", row["email"]),
            ("Customer ID", row["customer_id"]),
            ("Policy ID", row["id"]),
            (
                "Policy period",
                f"{row['start_date']:%d %b %Y} – {row['end_date']:%d %b %Y}",
            ),
            ("Billing frequency", row["frequency"].replace("_", "-").title()),
            ("Annual premium", money(row["premium"])),
            (
                "Plan / wording",
                f"{row['plan_id']}   ·   Version {row['wording_version']}",
            ),
        ]
    )
    if not payment:
        fields.extend(
            [
                ("Installments per year", str(COUNTS[row["frequency"]])),
                ("Generated", today().strftime("%d %b %Y")),
            ]
        )
    pages = [[]]
    y = 561
    spacing = 24 if payment else 36
    for position, (label, value) in enumerate(fields):
        value = " ".join((value or "Not recorded").split())
        lines = []
        line = ""
        for char in value:
            if page.stringWidth(line + char, "DejaVuSans", 10) > right - 185:
                lines.append(line)
                line = ""
            line += char
        lines.append(line)
        # Keep the final policy and billing rows together on a continuation page.
        reserve = 3 * spacing if position == len(fields) - 4 else 0
        if y - 13 * (len(lines) - 1) - reserve < 150 and pages[-1]:
            pages.append([])
            y = 704
        for index, line in enumerate(lines):
            if y < 150:
                pages.append([])
                y = 704
            last = index == len(lines) - 1
            pages[-1].append(
                (label if index == 0 or not pages[-1] else "", line, y, last)
            )
            y -= spacing if last else 13

    for number, rows in enumerate(pages, 1):
        if number > 1:
            page.showPage()
            page.drawImage(str(logo), left - 5, 764, width=52, height=52, mask="auto")
            text("SurakshaSetu", 94, 784, 18, ink, True)
            text(title + " continued", left, 739, 15, ink, True)
        for label, line, y, last in rows:
            text(label, left, y, 9, muted)
            text(line, 185, y)
            if last:
                rule(y - 9)
        text("Issuer: " + config.issuer, left, 120, 9, ink, True)
        if config.gstin:
            text("GSTIN: " + config.gstin, left, 103, 9, muted)
        text(
            "Payment acknowledgment only. This is not a tax invoice."
            if payment
            else "Read the enrolled policy wording for benefits, limits, exclusions and conditions.",
            left,
            84,
            9,
            muted,
        )
        rule(64)
        text("SurakshaSetu", left, 43, 9, ink, True)
        text(
            f"Electronic document   /   {number} of {len(pages)}",
            right,
            43,
            9,
            muted,
            False,
            True,
        )
    page.save()
    return output.getvalue()


@router.get("/me/documents/{kind}/{record_id}", response_class=Response)
def download(
    kind: Literal["certificate", "wording", "receipt"],
    record_id: str,
    customer: SessionOwner,
):
    payment = None
    with transaction() as conn, conn.cursor(row_factory=dict_row) as cur:
        if kind == "receipt":
            payment = cur.execute(
                """
                SELECT t.*, coalesce(g.gateway_order,c.link) AS gateway_order,
                       g.payment_id,g.method,g.reported_method
                FROM payments t JOIN policies p ON p.id=t.policy_id
                LEFT JOIN checkouts c ON c.id=t.id AND c.customer_id=p.customer_id AND c.paid
                LEFT JOIN payment_captures g ON g.checkout_id=c.id AND g.status='applied'
                WHERE t.id=%s AND p.customer_id=%s AND t.status='paid' AND t.paid_on<=%s
            """,
                (record_id, customer, today()),
            ).fetchone()
            if not payment:
                raise HTTPException(404, "Receipt unavailable.")
        row = cur.execute(
            """
            SELECT p.*,s.name AS plan_name,s.si,m.name,m.email
            FROM policies p JOIN plans s ON s.id=p.plan_id JOIN customers m ON m.id=p.customer_id
            WHERE p.id=%s AND p.customer_id=%s
        """,
            (payment["policy_id"] if payment else record_id, customer),
        ).fetchone()
    if not row:
        raise HTTPException(404, "Document unavailable.")
    content = wording(row) if kind == "wording" else render(row, payment)
    return Response(
        content,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="SurakshaSetu-{kind}.pdf"',
            "X-Content-Type-Options": "nosniff",
        },
    )
