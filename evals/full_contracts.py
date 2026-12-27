"""Build temporary searchable transcripts of complete, hash-pinned insurer PDFs."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from app.rag import documents
from app.safety.public import mask_local

# Page numbers are one-based. Offsets count body lines from zero after the
# repeating masthead. Every line until the next boundary belongs to the unit.
SOURCES = {
    "auto": (
        "Auto Secure",
        "IRDAN108RP0087V01201819",
        11,
        "50e666dce8676ae84e9d04f5369aff8b89dddb8cee5bc8d8846ff86ae3e2b655",
        "5ab3c89eeea63640cc7345f76e2cf6c132ebec53c79258509e42bd3320b65373",
        {
            1: [0],
            2: [0, 14, 66],
            3: [28, 49],
            4: [2, 65, 73, 78],
            5: [7, 24, 36, 51],
            6: [0],
            7: [0, 62],
            8: [32],
            9: [0],
            10: [0],
            11: [0],
        },
    ),
    "health": (
        "Optima Secure",
        "HDFHLIP26058V082526",
        69,
        "694c0540cb341ec9254c08a41668174b60d4a7ebc4833d78505052367c0b6ab3",
        "f7124579615c808a635e01019db2030203898ad6d454614c5b8210c4ec6545a0",
        {
            1: [0],
            2: [0, 17],
            8: [9],
            11: [3, 11],
            12: [14, 25, 34],
            13: [2, 8, 14, 29],
            14: [26],
            16: [0, 23, 35],
            17: [6],
            18: [9, 21],
            19: [12],
            20: [6, 23],
            22: [1],
            23: [14],
            24: [27],
            26: [12, 23],
            27: [28],
            28: [5, 19],
            29: [30],
            30: [32],
            31: [6],
            32: [16, 24],
            34: [15],
            35: [21, 30],
            36: [11, 16, 32],
            37: [2, 24],
            38: [2, 18, 26, 33],
            39: [12],
            40: [0, 4],
            41: [0, 9],
            42: [7, 18],
            43: [0, 6, 21, 26],
            44: [12],
            45: [0],
            46: [0],
            47: [0],
            48: [0],
            49: [0, 8, 24],
            50: [6, 14, 26, 36],
            52: [19],
            **{page: [0] for page in range(53, 70)},
        },
    ),
}


def segment(name, pages):
    _, uin, count, _, _, starts = SOURCES[name]
    if len(pages) != count:
        raise ValueError("Page count changed")
    units = {}
    for page, body in enumerate(pages, 1):
        rows = body.splitlines()
        header = 8 if name == "auto" else 7 if page < 61 else 5
        number = 4 if name == "auto" else header - 1
        if (
            len(rows) <= header
            or rows[number].split()[-1:] != [str(page)]
            or uin not in " ".join(rows[:header])
        ):
            raise ValueError(f"Unexpected header on page {page}")
        boundaries = starts.get(page, [])
        if any(j >= len(rows) - header for j in boundaries):
            raise ValueError("Missing section")
        for offset, line in enumerate(rows[header:]):
            line = mask_local(line)
            if offset in boundaries or (
                name == "health" and page <= 11 and re.match(r"Def\. \d+\.", line)
            ):
                key = f"p{page}-L{offset + 1}"
                units[key] = []
            if line:
                units[key].append(line)
    return {key: "\n".join(lines) for key, lines in units.items()}


# Local subject labels for provisions whose printed heading is generic
# or whose terminology also occurs in unrelated appendices.
LABELS = {
    "auto": {
        "p2-L15": [
            "driving license",
            "driving licence",
            "owner driver compensation",
            "loss of sight",
            "co driver",
        ],
        "p2-L67": ["general exceptions", "geographical area"],
        "p3-L29": ["nominee details", "conditions precedent"],
        "p4-L66": ["ratable proportion", "contribution"],
        "p4-L74": ["transfer of ownership"],
        "p5-L8": ["notice of claim", "potential loss"],
        "p5-L37": [
            "claim settlement",
            "delayed settlement",
            "late evidence",
            "sole insured",
        ],
        "p5-L52": ["spark arrester"],
    },
    "health": {
        "p38-L19": ["apply for portability", "portability window"],
        "p38-L27": ["request migration", "apply for migration", "migration window"],
        "p49-L1": [
            "claim notification",
            "emergency hospitalization",
            "planned hospitalization",
        ],
        "p50-L27": [
            "reimbursement deadline",
            "reimbursement documents",
            "reimbursement time limit",
        ],
        "p50-L37": ["claim checklist"],
    },
}


def prepare(root):
    catalog = root / "catalog"
    catalog.mkdir()
    for name, (title, uin, count, digest, raw_digest, _) in SOURCES.items():
        path = root / f"{name}.pdf"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Review changed source PDF")
        raw = subprocess.check_output(["pdftotext", "-raw", str(path), "-"], timeout=60)
        if hashlib.sha256(raw).hexdigest() != raw_digest:
            raise ValueError("Review changed text extraction")
        units = segment(name, raw.decode().removesuffix("\f").split("\f"))
        headings = {
            f"{key} {body.splitlines()[0][:85].strip()}": key
            for key, body in units.items()
        }
        dest = catalog / f"{name}.txt"
        dest.write_text(
            "\n".join(f"{label}\n{units[key]}" for label, key in headings.items())
        )
        dest.with_suffix(".txt.json").write_text(
            json.dumps(
                {
                    "plan_id": name.upper(),
                    "plan_name": title,
                    "version": uin,
                    "headings": headings,
                    "search_phrases": LABELS[name],
                    "variants": {"p27-L29": ["Optima Lite"], "p28-L6": ["Optima Lite"]}
                    if name == "health"
                    else {},
                }
            )
        )
        chunks = list(documents.extract(dest))
        if [(c.section, c.text) for c in chunks] != list(units.items()) or any(
            " | " in c.text for c in chunks
        ):
            raise ValueError("Transcript failed round trip")
        print(name, count, len(chunks), max(len(c.text) for c in chunks))


def check_catalog(catalog):
    """Rebuild reviewed transcripts from pinned PDFs before scoring."""
    from tempfile import TemporaryDirectory

    if set(catalog) != {name.upper() for name in SOURCES}:
        raise ValueError("Expected the isolated full-contract catalog")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in SOURCES:
            path = catalog[name.upper()]
            (root / f"{name}.pdf").symlink_to(path.resolve().parents[1] / f"{name}.pdf")
        prepare(root)
        for path in catalog.values():
            for actual in (path, path.with_suffix(".txt.json")):
                if actual.read_bytes() != (root / "catalog" / actual.name).read_bytes():
                    raise ValueError("Unexpected transcript or metadata")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
