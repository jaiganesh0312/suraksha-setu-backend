"""Create mixed image/text contracts from pinned public insurer editions."""

import hashlib
import io
import json
import sys
from pathlib import Path

from app.rag.automatic import build
from evals.full_contracts import SOURCES

SCANS = {"auto": {2, 5}, "health": {37}}


def mixed_pdf(original, target, scans):
    import pypdfium2 as pdf

    with pdf.PdfDocument(original) as src, pdf.PdfDocument.new() as result:
        for i in range(len(src)):
            if i + 1 not in scans:
                result.import_pages(src, [i])
                continue
            page = src[i]
            image = page.render(scale=300 / 72).to_pil()
            buf = io.BytesIO()
            image.save(buf, format="PDF", resolution=300, quality=97)
            with pdf.PdfDocument(buf.getvalue()) as picture:
                result.import_pages(picture)
        result.save(target)


def prepare(root):
    work = root / "mixed"
    work.mkdir()
    catalog = work / "catalog"
    catalog.mkdir()
    for name, scans in SCANS.items():
        title, uin, count, digest, _, _ = SOURCES[name]
        path = root / f"{name}.pdf"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected public edition")
        target = work / path.name
        mixed_pdf(path, target, scans)
        report = build(target, catalog, title)
        pages = report["pages"]
        if (
            len(pages) != count
            or {p["page"] for p in pages if p["ocr"]} != scans
            or report["version"] != uin
        ):
            raise ValueError("Review page detection or product identity")
        (work / f"{name}.json").write_text(json.dumps(report, indent=2))
        print(name, len(pages), report["chunks"], sum(p["rows"] for p in pages))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
