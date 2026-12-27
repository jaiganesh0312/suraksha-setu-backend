import os
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from app import aws
from app.api.public_cache import PublicCache
from app.rag import chunk, metadata


@pytest.mark.parametrize(
    "code,expected",
    [
        ("AccessDeniedException", OSError),
        ("ThrottlingException", aws.ServiceUnavailable),
        ("bad\nprivate", OSError),
        (None, OSError),
    ],
)
def test_aws_diagnostics(monkeypatch, caplog, code, expected):
    client = Mock()
    client.invoke_model.side_effect = (
        ClientError({"Error": {"Code": code, "Message": "private"}}, "InvokeModel")
        if code
        else EndpointConnectionError(endpoint_url="private")
    )
    monkeypatch.setattr(aws, "client", lambda _: client)
    with pytest.raises(expected) as caught:
        aws.call("bedrock-runtime", "invoke_model", body="private")
    assert type(caught.value) is expected
    assert str(caught.value) == "bedrock-runtime"
    assert "private" not in caplog.text
    assert "bedrock-runtime.invoke_model" in caplog.text
    assert (
        {"bad\nprivate": "Unknown", None: "EndpointConnectionError"}.get(code, code)
    ) in caplog.text


def rewrite(path, old, new):
    before = path.stat()
    path.write_text(path.read_text().replace(old, new))
    assert before.st_size == path.stat().st_size
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def test_preserved_mtime(tmp_path):
    path = tmp_path / "BASIC.md"
    path.write_bytes((chunk.POLICIES / path.name).read_bytes())
    cache = PublicCache()
    key = cache.key("question", (), [path])
    original = chunk.load_chunks(tmp_path)
    rewrite(path, "24 hours", "48 hours")
    assert original != chunk.load_chunks(tmp_path)
    assert key != cache.key("question", (), [path])
    sidecar = metadata.manifest(path)
    sidecar.write_text('{"plan_id":"TEST","plan_name":"Test Plan","version":"1"}')
    key = cache.key("question", (), [path])
    assert metadata.descriptor(path).version == "1"
    rewrite(sidecar, '"1"', '"2"')
    assert metadata.descriptor(path).version == "2"
    assert key != cache.key("question", (), [path])
