"""Atomic, disposable local index of public policy chunks."""

import logging
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import TypeAdapter

from .chunk import PolicyChunk
from .revisions import check
from .settings import settings

# Bump when extraction or the persisted chunk schema changes.
FORMAT = "3"
chunks = TypeAdapter(list[PolicyChunk])
log = logging.getLogger(__name__)


def checksum(key, data):
    return sha256(key + data).hexdigest().encode()


def load(path, expected, extract):
    directory = settings.index_dir
    target = directory / (sha256(str(path.absolute()).encode()).hexdigest() + ".idx")
    key = repr((FORMAT, expected)).encode()
    try:
        record = target.read_bytes()
        payload = record[64:]
        if record[:64] == checksum(key, payload):
            return chunks.validate_json(payload, strict=True)
    except FileNotFoundError:
        pass
    except (ValueError, OSError):
        log.warning("Public index unreadable, rebuilding from source")

    result = list(extract(path))
    check(path, expected)
    payload = chunks.dump_json(result)
    try:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with NamedTemporaryFile(dir=directory, delete_on_close=False) as tmp:
            tmp.write(checksum(key, payload))
            tmp.write(payload)
            tmp.close()
            Path(tmp.name).replace(target)
    except OSError:
        log.warning("Public index unavailable, using in-memory chunks")
    return result
