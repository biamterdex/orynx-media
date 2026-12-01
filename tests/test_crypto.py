import base64
import os

import pytest

from render import crypto


def test_roundtrip_and_tamper(monkeypatch):
    monkeypatch.setenv("MEDIA_ENCRYPTION_KEY", base64.b64encode(os.urandom(32)).decode())
    blob = crypto.encrypt("سكربت".encode())
    assert crypto.decrypt(blob).decode() == "سكربت" and "سكربت".encode() not in blob
    with pytest.raises(Exception):
        crypto.decrypt(blob[:-1] + bytes([blob[-1] ^ 1]))
