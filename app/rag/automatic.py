"""Stage public contracts locally, without changing the active catalog."""

import hashlib
import io
import itertools
import json
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from app.safety.public import mask_local

from . import documents
from .chunk import topic_labels
from .metadata import Source, manifest
from .pdf_tables import flatten, ruled_grids


def ocr(image, cell=False):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    command = ["tesseract", "stdin", "stdout", "-l", "eng"]
    if cell:
        command.extend(["--psm", "6"])
    return (
        subprocess.check_output(command, input=buf.getvalue(), timeout=90)
        .decode()
        .strip()
    )


def scan(page):
    from PIL import ImageDraw

    if page.width * page.height * (300 / 72) ** 2 > 24000000:
        raise ValueError("Oversize scan")
    image = page.to_image(resolution=300).original.convert("L")
    tables = []
    for xs, ys in ruled_grids(image):
        if len(xs) * len(ys) > 240:
            raise ValueError("Oversize raster grid")
        rows = []
        for top, bottom in itertools.pairwise(ys):
            rows.append(
                [
                    ocr(image.crop((left + 4, top + 4, right - 3, bottom - 3)), True)
                    for left, right in itertools.pairwise(xs)
                ]
            )
        result = flatten(rows)
        if not result or any(not all(values) for _, values in result):
            raise ValueError("Review unreadable scanned table")
        tables.append(result)
        ImageDraw.Draw(image).rectangle(
            (xs[0] - 2, ys[0] - 2, xs[-1] + 4, ys[-1] + 4), fill=255
        )
    return ocr(image), tables


def native(page, raw):
    boxes = []
    tables = []
    review = False
    for table in page.find_tables():
        if len(table.rows) < 3 or len(table.columns) < 2:
            continue
        # Ruled lists often have no header. Do not convert the first
        # item into a label for every item below it.
        header = page.crop(table.rows[0].bbox)
        if not any("bold" in char["fontname"].casefold() for char in header.chars):
            review = True
            continue
        rows = flatten(table.extract())
        if not rows:
            review = True
            continue
        boxes.append(table.bbox)
        tables.append(rows)
    if boxes:

        def outside(obj):
            if obj["object_type"] != "char":
                return True
            x = (obj["x0"] + obj["x1"]) / 2
            y = (obj["top"] + obj["bottom"]) / 2
            return not any(a <= x < b and c <= y < d for a, c, b, d in boxes)

        raw = page.filter(outside).extract_text(use_text_flow=True)
    return raw, tables, review


def clean(text):
    text = " ".join(mask_local(text).replace("|", "¦").split())
    return re.sub(
        r"\b(?:Shri|Smt|Ms|Mr|Mrs)\.? +[^;]{1,75}?(?= Insurance Ombudsman|$)",
        "[REDACTED]",
        text,
    )


def identify(texts):
    found = Counter()
    for text in texts:
        for line in text.splitlines():
            match = re.search(
                r"\bUIN\s*[:.-]?\s*(.{0,95}?)\b([A-Z]{3,}[A-Z0-9]{9,31})\b", line
            )
            if match and any(c.isdigit() for c in match[2]):
                found[match[2]] += 1
    if len(found) != 1:
        raise ValueError("Expected one unambiguous UIN. Supply explicit metadata.")
    return next(iter(found))


def infer_title(texts, uin):
    for raw in texts:
        lines = raw.splitlines()
        for i, line in enumerate(lines):
            if uin not in line or "UIN" not in line:
                continue
            prefix = line.partition("UIN")[2].partition(uin)[0].strip(" :-")
            candidates = [prefix, *reversed(lines[max(0, i - 2) : i])]
            for value in candidates:
                if (
                    4 <= len(value) <= 100
                    and value[0].isalpha()
                    and mask_local(value) == value
                ):
                    return value
    raise ValueError("No clear product title. Supply --name.")


def extract_pdf(path):
    import pdfplumber

    pages = (
        subprocess.check_output(["pdftotext", "-raw", str(path), "-"], timeout=90)
        .decode()
        .removesuffix("\f")
        .split("\f")
    )
    results = []
    with pdfplumber.open(path) as doc:
        for n, (page, raw) in enumerate(zip(doc.pages, pages, strict=True), 1):
            scanned = len(raw.strip()) < 20 or (
                len(raw.strip()) < 200
                and any(
                    i["width"] * i["height"] > 0.6 * page.width * page.height
                    for i in page.images
                )
            )
            if scanned:
                raw, tables = scan(page)
                review = True
            else:
                raw, tables, review = native(page, raw)
            page.close()
            if not raw.strip() and not tables:
                raise ValueError(f"No readable content on page {n}")
            results.append(
                (
                    raw,
                    tables,
                    {
                        "page": n,
                        "ocr": scanned,
                        "review": review,
                        "rows": sum(map(len, tables)),
                    },
                )
            )
    return results


def build(path, directory, name, source=None):
    pages = extract_pdf(path)
    texts = [raw for raw, _, _ in pages]
    if source is None:
        uin = identify(texts)
        source = Source(
            plan_id=uin, plan_name=name or infer_title(texts, uin), version=uin
        )
    elif (
        source.headings
        or source.table_headers
        or source.skip_pages
        or source.ignore_lines
    ):
        raise ValueError(
            "Automatic staging expects identity metadata, not manual layout rules"
        )
    subjects = {}
    topics = dict(source.topics)
    repeated = Counter()
    for raw in texts:
        lines = raw.splitlines()
        repeated.update(set(lines[:5] + lines[-5:]))
    headings = {}
    content = []

    def add(key, title, text):
        label = f"{key} {title[:110].strip()}"
        headings[label] = key
        content.extend([label, text.strip()])

    for n, (raw, tables, report) in enumerate(pages, 1):
        lines = raw.splitlines()
        body = [
            clean(line)
            for i, line in enumerate(lines)
            if not (
                (i < 5 or i >= len(lines) - 5)
                and (
                    repeated[line] >= max(3, len(pages) * 0.6) or line.strip() == str(n)
                )
            )
        ]
        body = [line for line in body if line]
        if body:
            add(f"p{n}", body[0], "\n".join(body))
        if not body and not tables:
            raise ValueError(f"Only repeated margins on page {n}")
        for t, table in enumerate(tables, 1):
            for r, (labels, values) in enumerate(table, 1):
                key = f"p{n}-t{t}-r{r}"
                cells = [clean(value) for value in values]
                subject = next(
                    (cell for cell in cells if re.search("[a-zA-Z]{2}", cell)), cells[0]
                )
                subjects[key] = subject
                if subject.casefold() in topic_labels():
                    topics.setdefault(key, topic_labels()[subject.casefold()])
                pairs = [
                    f"{clean(k)}: {clean(v)}"
                    for k, v in zip(labels, values, strict=True)
                ]
                add(
                    f"p{n}-t{t}-r{r}",
                    clean(" ".join(values[:2] if len(values) > 2 else values[:1])),
                    "; ".join(pairs),
                )
    dest = directory / f"{source.plan_id}.txt"
    if dest.exists():
        raise ValueError("Duplicate product identifier")
    dest.write_text("\n".join(content))
    manifest(dest).write_text(
        source.model_copy(
            update={"headings": headings, "topics": topics, "row_subjects": subjects}
        ).model_dump_json(indent=2)
    )
    chunks = list(documents.extract(dest))
    if [(c.section, c.text) for c in chunks] != list(
        zip(headings.values(), content[1::2], strict=True)
    ):
        raise ValueError("Transcript failed round trip")
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "product": source.plan_name,
        "version": source.version,
        "chunks": len(chunks),
        "pages": [r for _, _, r in pages],
    }


def stage(path, output, name=None, source=None):
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp)
        if path.is_dir():
            if source or name:
                raise ValueError("Directory imports use each PDF's own identity")
            paths = sorted(
                f for f in path.iterdir() if f.suffix.lower() == ".pdf" and f.is_file()
            )
            if not paths:
                raise ValueError("No PDFs to stage")
            report = [build(f, directory, None) for f in paths]
            names = {documents.normalized_label(r["product"]) for r in report}
            if len(names) != len(report):
                raise ValueError("Duplicate public title")
        else:
            report = build(path, directory, name, source)
        (directory / "audit.json").write_text(json.dumps(report, indent=2))
        directory.rename(output)
    return report
