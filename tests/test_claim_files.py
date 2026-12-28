from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from unittest.mock import Mock

import pytest
from fastapi import HTTPException
from PIL import Image

from app.api import claim_files as files


def test_private_storage(monkeypatch):
    monkeypatch.setenv("DEPLOYMENT_ENVIRONMENT", "production")
    monkeypatch.setenv("CLAIM_BUCKET", "")
    with pytest.raises(HTTPException) as error:
        files.save(None, "test", {})
    assert error.value.status_code == 503
    monkeypatch.setenv("CLAIM_BUCKET", "private-demo")
    client = Mock()
    monkeypatch.setattr(files.boto3, "client", lambda *a, **kw: client)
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
