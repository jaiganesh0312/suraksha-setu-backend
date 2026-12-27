"""Prepare reviewed public PDF extracts in an isolated directory. No network access."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

# Poppler -raw page, first line, last line (all one-based inclusive).
SOURCES = {
    "health": (
        "694c0540cb341ec9254c08a41668174b60d4a7ebc4833d78505052367c0b6ab3",
        "OPT",
        "Optima Secure",
        "HDFHLIP26058V082526",
        {
            "B-1.2": [(12, 22, 32)],
            "B-1.3": [(12, 33, 41)],
            "B-1.4": [(12, 42, 44), (13, 8, 9)],
            "B-1.5": [(13, 10, 15)],
            "B-1.6": [(13, 16, 21)],
            "B-1.7": [(13, 22, 36)],
            "B-2.1": [(16, 8, 30)],
            "B-2.2": [(16, 31, 42)],
        },
    ),
    "cash": (
        "c074cb784a012144a2cd1fd562226120d4326c39d6b60861d4cb2f785d19c874",
        "HDC",
        "Hospital Daily Cash Rider",
        "HDHHLIP21344V022021",
        {
            "B": [(5, 20, 32)],
            "C": [(5, 33, 35)],
            "D.I.B": [(6, 24, 35)],
            "D.I.C": [(6, 36, 44), (7, 8, 12)],
            "D.I.D": [(7, 13, 36)],
        },
    ),
}

METADATA = {
    "OPT": {
        "topics": {"B-2.1": "ambulance"},
        "search_phrases": {
            "B-1.2": ["home health care"],
            "B-1.3": [
                "no beds",
                "no hospital bed",
                "no room available",
                "domiciliary treatment",
            ],
            "B-1.4": ["ayush"],
            "B-1.5": ["before admission", "pre hospitalization"],
            "B-1.6": ["after discharge", "post hospitalization"],
            "B-1.7": ["organ donor"],
            "B-2.1": ["air ambulance"],
            "B-2.2": ["shared room"],
        },
    },
    "HDC": {
        "search_phrases": {
            "B": ["intensive care", "icu", "inpatient benefit"],
            "C": ["base plan exclusions"],
            "D.I.B": ["free look"],
            "D.I.C": ["renewal", "renewing"],
            "D.I.D": ["instalment", "instalments", "grace period"],
        }
    },
}


def prepare(root):
    output = root / "catalog"
    output.mkdir()
    for name, (digest, code, title, version, sections) in SOURCES.items():
        path = root / f"{name}.pdf"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unreviewed {name} PDF")
        pages = (
            subprocess.check_output(["pdftotext", "-raw", str(path), "-"], timeout=30)
            .decode()
            .split("\f")
        )
        headings = {}
        lines = []
        for section, spans in sections.items():
            clause = []
            for page, start, end in spans:
                part = pages[page - 1].splitlines()[start - 1 : end]
                if len(part) != end - start + 1:
                    raise ValueError("Unexpected page layout")
                clause.extend(part)
            headings[clause[0]] = section
            lines.extend(clause)
        text = "\n".join(lines)
        if hashlib.sha256(text.encode()).hexdigest() != EXTRACTS[name]:
            raise ValueError("Poppler extraction changed. Review page boundaries.")
        (output / f"{code}.txt").write_text(text)
        (output / f"{code}.txt.json").write_text(
            json.dumps(
                dict(
                    plan_id=code,
                    plan_name=title,
                    version=version,
                    headings=headings,
                    **METADATA[code],
                )
            )
        )


EXTRACTS = {
    "health": "d09c766118b081962236761e5e3d2d3fec2391a6f287acbfaca4f43611156da6",
    "cash": "b716af0419809df8d9ddf6b52c6b3ebcb230c736f54081862f9e1b9889cf8281",
}


def check_catalog(catalog):
    """One complete source per scored section. Reject stale or mixed catalogs."""
    from app.rag.documents import extract

    if set(catalog) != {spec[1] for spec in SOURCES.values()}:
        raise ValueError("Expected an isolated public evaluation catalog")
    for name, (_, code, title, version, sections) in SOURCES.items():
        chunks = list(extract(catalog[code]))
        text = "\n".join(f"{c.heading}\n{c.text}" for c in chunks)
        if (
            [c.section for c in chunks] != list(sections)
            or any(
                (c.plan_id, c.plan_name, c.version) != (code, title, version)
                for c in chunks
            )
            or hashlib.sha256(text.encode()).hexdigest() != EXTRACTS[name]
        ):
            raise ValueError(f"Unexpected wording for {code}")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
