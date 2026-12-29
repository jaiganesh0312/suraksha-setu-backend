"""Private attachments. Never expose a bucket URL or pass documents to a model."""

import logging
import subprocess
from base64 import b64decode
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from io import BytesIO
from typing import Literal
from uuid import uuid4

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import HTTPException
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import SettingsConfigDict

from app.api.auth import AuthSettings
from app.resources import shared_client


class Settings(AuthSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    claim_bucket: str = ""
    claim_senior_threshold: int = Field(default=200000, gt=0)
    claim_ai_enabled: bool = False


class Attachment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: Literal[
        "Claim form",
        "Pre-authorisation",
        "Discharge summary",
        "Itemised bill",
        "Receipts",
        "Prescriptions",
        "Reports",
        "Bank proof",
        "Other",
    ]
    data: str = Field(min_length=1, max_length=4200000)


def pdf_text(data):
    try:
        return subprocess.run(
            ["pdftotext", "-f", "1", "-l", "3", "-", "-"],
            input=data,
            capture_output=True,
            timeout=4,
            check=True,
        ).stdout.decode("utf8", errors="replace")[:3000]
    except (subprocess.SubprocessError, OSError):
        raise HTTPException(422, "Upload a readable, unlocked PDF.") from None


def decode(attachments):
    files = {}
    total = 0
    for upload in attachments:
        try:
            data = b64decode(upload.data, validate=True)
            total += len(data)
            if not data or len(data) > 3 * 1024**2 or total > 9 * 1024**2:
                raise HTTPException(
                    413, "Files must be at most 3 MB each and 9 MB together."
                )
            if data.startswith(b"%PDF-"):
                pdf_text(data)
                media = "application/pdf"
            else:
                with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as im:
                    if im.width * im.height > 16000000:
                        raise ValueError()
                    media = Image.MIME[im.format]
                    im.verify()
        except (
            ValueError,
            KeyError,
            OSError,
            Image.DecompressionBombError,
            SyntaxError,
        ):
            raise HTTPException(422, "Upload valid PDF, PNG or JPEG files.") from None
        digest = sha256(data).hexdigest()
        if digest in files:
            raise HTTPException(422, "Remove duplicate attachments.")
        files[digest] = (upload.category, media, data)
    return files


def storage(operation, key, data=None):
    bucket = Settings().claim_bucket
    if not bucket:
        raise HTTPException(503, "Private claim storage is unavailable.")
    try:
        client = shared_client(
            "claims",
            lambda: boto3.client(
                "s3",
                config=Config(
                    connect_timeout=3, read_timeout=6, retries={"total_max_attempts": 2}
                ),
            ),
        )
        if operation == "put":
            client.put_object(
                Bucket=bucket,
                Key=key,
                Body=data,
                ServerSideEncryption="AES256",
                IfNoneMatch="*",
            )
        elif operation == "delete":
            client.delete_object(Bucket=bucket, Key=key)
        else:
            body = client.get_object(Bucket=bucket, Key=key)["Body"]
            try:
                return body.read(3 * 1024**2 + 1)
            finally:
                body.close()
    except (ClientError, BotoCoreError, OSError):
        raise HTTPException(503, "Private claim storage is unavailable.") from None


def discard(key):
    try:
        storage("delete", key)
    except HTTPException:
        logging.getLogger(__name__).error("Claim storage rollback failed")


@contextmanager
def staged(attachments):
    """Keep uploads only after the enclosing caller commits its database work."""
    files = decode(attachments)
    settings = Settings()
    if (
        files
        and not settings.claim_bucket
        and settings.deployment_environment not in {"development", "test"}
    ):
        raise HTTPException(503, "Private claim storage is unavailable.")
    prepared = {}
    attached = False
    with ExitStack() as cleanup:
        for digest, (category, media, data) in files.items():
            fid = uuid4().hex
            key = "claims/" + fid if settings.claim_bucket else None
            if key:
                storage("put", key, data)
                cleanup.callback(discard, key)
            prepared[digest] = (fid, category, media, None if key else data, key)

        def attach(cur, claim):
            nonlocal attached
            save(cur, claim, prepared)
            attached = True

        yield attach
        if attached:
            cleanup.pop_all()


def save(cur, claim, files):
    if (
        cur.execute(
            "SELECT count(*) AS n FROM claim_files WHERE claim_id=%s", (claim,)
        ).fetchone()["n"]
        + len(files)
        > 30
    ):
        raise HTTPException(
            422, "This claim already has too many attachments. Contact support."
        )
    if cur.execute(
        "SELECT 1 FROM claim_files WHERE claim_id=%s AND digest=ANY(%s)",
        (claim, list(files)),
    ).fetchone():
        raise HTTPException(422, "This document is already attached.")
    for digest, (fid, category, media, data, key) in files.items():
        cur.execute(
            """INSERT INTO claim_files(id,claim_id,category,media,digest,content,object_key) VALUES (%s,%s,%s,%s,%s,%s,%s)""",
            (fid, claim, category, media, digest, None if key else data, key),
        )


def read(row):
    data = (
        storage("get", row["object_key"])
        if row["object_key"]
        else bytes(row["content"])
    )
    if sha256(data).hexdigest() != row["digest"]:
        raise HTTPException(503, "Could not verify attachment.")
    return data
