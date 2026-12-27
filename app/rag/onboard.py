"""Preview or register a public wording locally. Never contact a model or update the database."""

import argparse
import json
from pathlib import Path

from app.rag import documents
from app.rag.metadata import Source, descriptor, manifest


def inspect(path, source):
    chunks = list(documents.extract(path, spec=source))
    keys = {(c.section, c.part) for c in chunks}
    if not chunks or len(keys) != len(chunks):
        raise ValueError("Missing or duplicate public clauses")
    return {
        "source": path.name,
        "plan_id": source.plan_id,
        "version": source.version,
        "sections": list(dict.fromkeys(c.section for c in chunks)),
        "chunks": len(chunks),
        "vector_inputs": sum(" | " not in c.text for c in chunks),
        "max_chars": max(len(c.text) for c in chunks),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?")
    parser.add_argument("--schema", action="store_true")
    parser.add_argument(
        "--metadata",
        type=Path,
        help="Draft source descriptor, outside the live catalog",
    )
    parser.add_argument(
        "--register",
        action="store_true",
        help="Write a new adjacent descriptor after validation",
    )
    parser.add_argument(
        "--auto",
        type=Path,
        metavar="NEW_DIRECTORY",
        help="Stage a public PDF as searchable text, descriptor and page audit",
    )
    parser.add_argument("--name", help="Preferred public title for --auto")
    args = parser.parse_args()
    if args.schema:
        print(json.dumps(Source.model_json_schema(), indent=2))
        return
    if not args.file or (
        args.file.suffix.lower() not in {".pdf", ".md", ".txt"}
        and not (args.auto and args.file.is_dir())
    ):
        parser.error("Supply a PDF, Markdown or plain-text wording")
    path = args.file.resolve(strict=True)
    if args.auto:
        if (
            args.register
            or (not path.is_dir() and path.suffix.lower() != ".pdf")
            or (args.name and args.metadata)
        ):
            parser.error(
                "--auto requires a PDF and either --name or --metadata at most, without registration"
            )
        from app.rag.automatic import stage

        source = (
            Source.model_validate_json(args.metadata.read_bytes())
            if args.metadata
            else None
        )
        print(json.dumps(stage(path, args.auto, args.name, source), indent=2))
        return
    if args.name:
        parser.error("--name requires --auto")
    source = (
        Source.model_validate_json(args.metadata.read_bytes())
        if args.metadata
        else descriptor(path)
    )
    if not source:
        parser.error("Provide --metadata or an existing adjacent descriptor")
    report = inspect(path, source)
    if args.register:
        if path.parent != documents.ROOT.resolve():
            parser.error(
                "Place the public source inside POLICY_PDF_DIR before registering"
            )
        current = documents.catalog()
        labels = {
            documents.normalized_label(n)
            for code, p in current.items()
            if p != path
            for n in documents.names_for(p, code)
        }
        labels.update(
            documents.normalized_label(n)
            for c in documents.load_chunks()
            for n in (c.plan_id, c.plan_name)
        )
        if labels & {
            documents.normalized_label(n)
            for n in (source.plan_id, source.plan_name, *source.aliases)
        }:
            parser.error("Product name, code or alias already registered")
        with manifest(path).open("x", encoding="utf-8") as stream:
            stream.write(source.model_dump_json(indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
