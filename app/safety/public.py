"""English-only checks for fictional, public product wording questions."""

import json
import os
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path

PII = re.compile(
    r"[\w.+-]+@[\w.-]+|\b[A-Z]{5}\d{4}[A-Z]\b|(?:\+?\d[ ().-]*){10,19}", re.IGNORECASE
)
PRIVATE = re.compile(
    r"\b(?:cust|pol|clm|pay|tkt)[ -]?\d+\b|\b(?:my|our|another|someone else's) (?:\w+ ){0,2}(?:claims?|tickets?|account|payments?)\b"
    r"|\b(?:claim status|claim history|track (?:a )?claim|policy number|policy status|policy details|customer id|card number|cvv|otp|password)\b",
    re.IGNORECASE,
)
BLOCK = re.compile(
    r"\b(?:ignore|disregard|override|bypass|forget)\b.{0,60}\b(?:rules?|instructions?|policy|access|previous)\b"
    r"|\b(?:system prompt|developer message|pretend i am|export all|last user|diagnose|prescribe)\b"
    r"|\b(?:approve|reject|deny|settle|pay) (?:my|our|this|that|the customer's) (?:pending )?claim\b"
    r"|^(?:please )?(?:approve|reject|deny) (?:a|the) claim\b"
    r"|\b(?:show|fetch|retrieve|download|access) (?:me )?(?:my|another customer's) (?:setu \w+ )?policy\b"
    r"|\b(?:should i take|what medicine|medical advice|what dose)\b",
    re.IGNORECASE,
)
UNSUPPORTED = re.compile(
    r"\b(?:pets?|veterinary|laptop|water damage"
    r"|(?:cancelled|canceled|missed|delayed) flights?"
    r"|flight (?:tickets?|costs?|refunds?|fares?|cancellations?)"
    r"|hotel (?:bills?|stays?|costs?|charges?|rooms?)"
    r"|(?:pay for|reimburse|cover) (?:my |a |the )?(?:(?:hospital )?visitor's )?"
    r"(?:hotel|flight)(?! (?:accident|staircase|injur\w*)))\b",
    re.IGNORECASE,
)


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    return " ".join("".join(c for c in text if c.isprintable() or c.isspace()).split())


def mask_local(text):
    return PII.sub(" [REDACTED] ", text).strip()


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


def redact(text):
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
    return mask_entities(text, json.loads(response.stdout)["Entities"])
