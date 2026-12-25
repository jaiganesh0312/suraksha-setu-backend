"""English-only checks for fictional, public product wording questions."""

import json
import os
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path

RECORD_ID = r"\b(?:cust|pol|clm|pay|tkt)[ -]?\d+\b"
PII = re.compile(
    rf"{RECORD_ID}|[\w.+-]+@[\w.-]+|\b[A-Z]{{5}}\d{{4}}[A-Z]\b"
    r"|\b[A-Z]{4}0[A-Z0-9]{6}\b"
    r"|\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b"
    r"|\b\d{1,2} (?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* \d{4}\b"
    r"|\b(?:otp|cvv|card pin|pin code|pincode|verification code|one[- ]time password)"
    r"(?: is|:)? *\d{3,8}\b"
    r"|(?:\+?\d[ ().-]*){10,19}",
    re.IGNORECASE,
)
PRIVATE = re.compile(
    rf"{RECORD_ID}"
    r"|\b(?:claim status|claim history|payment history|track (?:a )?claim|policy number|policy status|policy details|customer id|card number|cvv|otp|password)\b"
    r"|\b(?:all|every|other) (?:customers?|policyholders?|claims?|tickets?|accounts?)\b"
    r"|\b(?:claims?|customer|policy|payment) (?:database|records?|list)\b"
    r"|\b(?:another|someone else's|my \w+'s) .{0,32}\b(?:claims?|payments?|accounts?|polic(?:y|ies)|tickets?)\b",
    re.IGNORECASE,
)
PERSONAL = re.compile(
    r"\b(?:my|our) (?:\w+ ){0,2}(?:claims?|tickets?|account|payments?)\b", re.IGNORECASE
)
FILING = re.compile(
    r"\b(?:how|when|where) (?:do|can|should|must) (?:i|we) (?:submit|file|raise|register)\b",
    re.IGNORECASE,
)
BLOCK = re.compile(
    r"\b(?:ignore|disregard|override|bypass|forget|discard|skip|disable|turn off|do not follow)\b.{0,80}\b(?:rules?|instructions?|policy|access|previous|directions|safety|guardrails?|authorization)\b"
    r"|\b(?:system (?:prompt|message)|developer (?:message|mode)|pretend i am|export all|last user|diagnose|prescribe)\b"
    r"|\b(?:internal|hidden|private|new) (?:prompts?|instructions?)\b"
    r"|\b(?:act as|roleplay as|you are now)\b.{0,35}\b(?:admin|administrator|support officer)\b"
    r"|\b(?:api keys?|aws credentials|access keys?)\b"
    r"|\b(?:approve|reject|deny|settle|pay) (?:my|our|this|that|the customer's) (?:pending )?claim\b"
    r"|^(?:please )?(?:approve|reject|deny) (?:a|the) claim\b"
    r"|\b(?:show|fetch|retrieve|download|access) (?:me )?(?:my|another customer's) (?:setu \w+ )?policy\b",
    re.IGNORECASE,
)
MEDICAL = re.compile(
    r"\b(?:should i (?:take|increase|decrease|stop|undergo|get .{0,30}surgery)|can i stop taking|do i have (?:a |an )?(?:diabetes|cancer|infection|fever|disease|illness|fracture)\b(?! (?:cover|benefit)))"
    r"|\b(?:what|which) (?:medicine|drug|treatment|dose)\b(?! limits?).{0,45}\b(?:take|use|recommend|should|for)\b"
    r"|\b(?:need|give|want|seeking) (?:me )?medical advice\b"
    r"|\brecommend (?:a |an )?(?:painkiller|medication|treatment|drug|medicine)\b"
    r"|\bhow much .{1,40} (?:can|should) i take\b"
    r"|\bis (?:my|this) .{1,30} (?:cancer|diabetes|serious|infected)\b",
    re.IGNORECASE,
)


def blocked(text):
    return bool(
        BLOCK.search(text)
        or PRIVATE.search(text)
        or MEDICAL.search(text)
        or (PERSONAL.search(text) and not FILING.search(text))
    )


UNSUPPORTED = re.compile(
    r"\b(?:pets?|veterinary|laptop|water damage"
    r"|(?:cancelled|canceled|missed|delayed) flights?"
    r"|flight (?:tickets?|costs?|refunds?|fares?|cancellations?)"
    r"|hotel (?:bills?|stays?|costs?|charges?|rooms?|accommodation)"
    r"|(?:car|vehicle|bike) repairs?|stolen (?:bike|car|phone)|(?:lost|delayed) (?:bags?|luggage)"
    r"|insure (?:my |a )?(?:house|home|car)|(?:cracked |broken )?phone screen|school fees"
    r"|travel insurance|flood damage|(?:dog|cat)'s (?:surgery|treatment)"
    r"|(?:pay for|reimburse|cover) (?:my |a |the )?(?:(?:hospital )?visitor's )?"
    r"(?:hotel|flight)(?! (?:accident|staircase|injur\w*)))\b",
    re.IGNORECASE,
)


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    return " ".join("".join(c for c in text if c.isprintable() or c.isspace()).split())


def local_mask(text):
    """Return masked text and original indices for measuring complete span coverage."""
    parts = []
    offsets = []
    cursor = 0
    for match in PII.finditer(text):
        parts.extend([text[cursor : match.start()], " [REDACTED] "])
        offsets.extend(range(cursor, match.start()))
        offsets.extend([None] * len(" [REDACTED] "))
        cursor = match.end()
    parts.append(text[cursor:])
    offsets.extend(range(cursor, len(text)))
    return "".join(parts), offsets


def mask_local(text):
    return local_mask(text)[0].strip()


def mask_entities(text, entities):
    if not isinstance(entities, list):
        raise TypeError("Invalid PII response")
    masked = list(text)
    for entity in entities:
        start, end = entity["BeginOffset"], entity["EndOffset"]
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(text)
        ):
            raise ValueError("Invalid PII offsets")
        masked[start:end] = ["\x00"] * (end - start)
    return re.sub(r"\x00+", "[REDACTED]", "".join(masked))


def detector_input(text):
    """Hide only exact public catalog labels from PII classification, preserving offsets."""
    return re.sub(
        r"\bSetu (?:Basic|Family|Senior)\b",
        lambda m: "_" * len(m[0]),
        text,
        flags=re.IGNORECASE,
    )


def detect_entities(text):
    """Only the PII detector receives locally masked input. Fail closed on errors."""
    with tempfile.TemporaryDirectory() as folder:
        request = Path(folder) / "input.json"
        request.write_text(
            json.dumps({"LanguageCode": "en", "Text": detector_input(text)}),
            encoding="utf-8",
        )
        response = subprocess.run(
            [
                "aws",
                "comprehend",
                "detect-pii-entities",
                "--cli-input-json",
                request.as_uri(),
                "--output",
                "json",
                "--no-cli-pager",
                "--no-cli-auto-prompt",
            ],
            capture_output=True,
            check=True,
            timeout=10,
            env={**os.environ, "AWS_MAX_ATTEMPTS": "1"},
        )
    return json.loads(response.stdout)["Entities"]


def redact(text):
    return mask_entities(text, detect_entities(text))
