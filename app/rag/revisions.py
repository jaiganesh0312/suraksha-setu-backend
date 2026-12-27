"""Content identities shared by retrieval and public response caches."""

from functools import lru_cache
from hashlib import sha256


def stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@lru_cache(maxsize=512)
def digest(path, signature):
    value = sha256(path.read_bytes()).hexdigest()
    if stamp(path) != signature:
        raise OSError("Policy changed during hashing")
    return value


def fingerprint(path):
    return path.name, digest(path, stamp(path))


def manifest(path):
    return path.with_suffix(path.suffix + ".json")


def revision(path):
    sidecar = manifest(path)
    return fingerprint(path), fingerprint(sidecar) if sidecar.is_file() else None


def check(path, expected):
    if revision(path) != expected:
        raise OSError("Policy changed during indexing")
