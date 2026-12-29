from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from PIL import Image

from app import resources
from app.api import claim_files as files


@pytest.fixture(autouse=True)
def release_storage():
    yield
    resources.close()


def test_private_storage(monkeypatch):
    monkeypatch.setenv("DEPLOYMENT_ENVIRONMENT", "production")
    monkeypatch.setenv("CLAIM_BUCKET", "")
    monkeypatch.setattr(
        files, "decode", lambda a: {"digest": ("Other", "image/png", b"x")}
    )
    with pytest.raises(HTTPException) as error, files.staged([Mock(data="bad")]):
        pass
    assert error.value.status_code == 503
    monkeypatch.setenv("CLAIM_BUCKET", "private-demo")
    client = Mock()
    monkeypatch.setattr(files.boto3, "client", lambda *a, **kw: client)
    monkeypatch.setattr(files, "save", Mock())
    with pytest.raises(RuntimeError), files.staged([]) as attach:
        attach(None, "claim")
        raise RuntimeError("commit failed")
    client.delete_object.assert_called_once_with(
        Bucket="private-demo", Key=client.put_object.call_args.kwargs["Key"]
    )
    client.reset_mock()
    data = b"demo"
    obj = "claims/fixture"
    files.storage("put", obj, data)
    client.put_object.assert_called_once_with(
        Bucket="private-demo",
        Key=obj,
        Body=data,
        ServerSideEncryption="AES256",
        IfNoneMatch="*",
    )
    row = {"object_key": obj, "digest": sha256(data).hexdigest()}
    client.get_object.return_value = {"Body": BytesIO(data)}
    assert files.read(row) == data
    assert client.get_object.return_value["Body"].closed
    client.get_object.return_value = {"Body": BytesIO(b"wrong")}
    with pytest.raises(HTTPException) as error:
        files.read(row)
    assert error.value.status_code == 503


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_private_image_upload(fmt):
    output = BytesIO()
    Image.new("RGB", (16, 16)).save(output, fmt)
    data = output.getvalue()
    upload = files.Attachment(category="Receipts", data=b64encode(data).decode())
    assert files.decode([upload])[sha256(data).hexdigest()] == (
        "Receipts",
        "image/" + fmt.lower(),
        data,
    )
    with pytest.raises(HTTPException):
        files.decode([upload, upload])


def test_partial_upload_is_removed(monkeypatch):
    monkeypatch.setenv("CLAIM_BUCKET", "private-demo")
    monkeypatch.setattr(
        files,
        "decode",
        lambda _: {digest: ("Other", "image/png", b"fixture") for digest in ("a", "b")},
    )
    client = Mock()
    client.put_object.side_effect = [None, OSError("storage unavailable")]
    monkeypatch.setattr(files.boto3, "client", lambda *args, **kwargs: client)
    with pytest.raises(HTTPException) as error, files.staged([]):
        pytest.fail("Database work must wait until uploads succeed")
    assert error.value.status_code == 503
    client.delete_object.assert_called_once_with(
        Bucket="private-demo", Key=client.put_object.call_args_list[0].kwargs["Key"]
    )


@pytest.mark.parametrize(
    "parts,expected",
    [
        ([{"cashless": ["Reports"], "reimbursement": ["Receipts"]}], ["Receipts"]),
        ([{"cashless": ["Reports"]}, {"reimbursement": ["Receipts"]}], ["Receipts"]),
        (
            [
                {"cashless": []},
                {"cashless": ["Reports"], "reimbursement": ["Receipts"]},
            ],
            [],
        ),
        ([{"cashless": [], "reimbursement": ["Receipts"], "unknown": []}], []),
        ([{"cashless": ["Invalid"], "reimbursement": ["Receipts"]}], []),
        ([{"reimbursement": ["Receipts"]}], []),
    ],
)
def test_checklist_tool_parts(monkeypatch, parts, expected):
    from app import aws
    from app.api.claims import checklist

    def call(*args, **kwargs):
        assert "PRIVATE" not in str(kwargs)
        blocks = [
            {"toolUse": {"name": "document_checklist", "input": part}} for part in parts
        ]
        return {"stopReason": "tool_use", "output": {"message": {"content": blocks}}}

    monkeypatch.setattr(aws, "call", call)
    assert (
        checklist("model", {"7.4": "public", "other": "PRIVATE"}, "reimbursement")
        == expected
    )
