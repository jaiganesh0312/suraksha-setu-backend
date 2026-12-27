"""Render verified evidence into sentences. Numbers and conditions come from the same row."""

import re


def table_sentence(question, chunk):
    lines = chunk.text.splitlines()
    if len(lines) < 2 or " | " not in lines[-1]:
        return ""
    headers = lines[-2].split(" | ")
    cells = lines[-1].split(" | ")
    if len(headers) != len(cells):
        return ""
    subject = chunk.plan_name
    if headers == ["Item", "Particulars"]:
        sentence = f"The {cells[0].lower()} for {subject} is {cells[1]}."
    elif (
        headers[0] == "ID"
        and "Hospital" in headers
        and "City" in headers
        and "Speciality" in headers
    ):
        row = dict(zip(headers, cells, strict=True))
        sentence = f"{row['Hospital']} ({row['ID']}) is in {row['City']}. Its listed speciality is {row['Speciality']}."
    elif headers[0] in {"Age", "Procedure"}:
        amounts = re.findall(r"\bINR\s+([\d,]+)", question, re.IGNORECASE)
        if len(amounts) != 1:
            return ""
        matches = [
            i
            for i, h in enumerate(headers)
            if h.replace(",", "").casefold() == "inr " + amounts[0].replace(",", "")
        ]
        if len(matches) != 1:
            return ""
        i = matches[0]
        value = cells[i]
        if headers[0] == "Age":
            if (
                len(lines) < 3
                or not lines[-3].startswith("Zone ")
                or not re.search(
                    r"\bage\s+" + re.escape(cells[0]) + r"\b", question, re.IGNORECASE
                )
                or lines[-3].casefold() not in question.casefold()
            ):
                return ""
            sentence = f"At age {cells[0]} in {lines[-3]}, the annual premium for {headers[i]} of cover is INR {value}."
        else:
            sentence = (
                f"For {headers[i]} of cover, the limit for {cells[0]} is {value}."
            )
    else:
        return ""
    return f"{sentence} ({chunk.citation})"


def summary(question, clauses):
    if not clauses:
        return ""
    if sentence := table_sentence(question, clauses[0]):
        return sentence
    # Group identical verified terms without merging clauses with different exceptions.
    terms = {}
    for c in clauses:
        if c.text.startswith("Excluded:"):
            return f"{c.plan_name} lists {c.heading.lower()} as an exclusion ({c.citation}). Check the wording below for exceptions."
        if (
            c.topic in {"copay", "room", "sum_insured", "ambulance"}
            and len(c.text) < 240
            and "\n" not in c.text
        ):
            terms.setdefault(c.text, []).append(c.citation)
    if (
        terms
        and len(terms) < len(clauses)
        and any(len(refs) > 1 for refs in terms.values())
    ):
        return "\n".join(
            f"{wording} ({', '.join(refs)})" for wording, refs in terms.items()
        )
    return ""
