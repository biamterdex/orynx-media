"""Jobs and outputs travel encrypted (AES-256-GCM, key = the MEDIA_ENCRYPTION_KEY secret, 32 bytes
base64), so drafts that are not approved yet are never readable in this public repo, its inputs,
logs or artifacts. Format: 12-byte nonce + ciphertext (with tag)."""

import base64
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def _key() -> bytes:
    key = base64.b64decode(os.environ["MEDIA_ENCRYPTION_KEY"])
    if len(key) != 32:
        raise ValueError("MEDIA_ENCRYPTION_KEY must be 32 bytes, base64")
    return key


def encrypt(data: bytes) -> bytes:
    nonce = os.urandom(12)
    return nonce + AESGCM(_key()).encrypt(nonce, data, None)


def decrypt(blob: bytes) -> bytes:
    return AESGCM(_key()).decrypt(blob[:12], blob[12:], None)
