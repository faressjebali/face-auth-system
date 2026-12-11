"""Encrypted embedding gallery for 1:N identification (desktop app login).

The gallery maps ``user_id`` to one embedding (CLI enrollment) or a list of
embeddings (desktop app enrollment). It used to be a plain pickle holding raw,
unprotected embeddings. It is now:

* serialised with ``numpy.savez`` (``allow_pickle=False``), so loading the file
  can never execute code;
* encrypted with AES-256-GCM under a random 256-bit key kept in
  ``data/keys/gallery.key`` (created on first use, owner-only permissions), so a
  leaked or committed gallery file reveals nothing and any tampering is
  detected.

The key sits on the same machine as the gallery: this protects the file when it
is copied, backed up or synced on its own, not against someone who can read the
whole data directory. Templates that must resist that live in the
password-protected vault (:mod:`face_auth.vault`).

A legacy ``deep_gallery.pkl`` found next to the new file is migrated once and
then deleted.
"""

from __future__ import annotations

import io
import logging
import os
import pickle
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from . import config

logger = logging.getLogger(__name__)

_NONCE_SIZE = 12
_AAD = b"face_auth.gallery.v1"
_LIST_PREFIX = "list::"
_ARRAY_PREFIX = "array::"

Gallery = dict[str, "np.ndarray | list[np.ndarray]"]


class GalleryError(RuntimeError):
    """The gallery exists but cannot be decrypted (wrong/missing key, tampering)."""


def default_key_path() -> Path:
    return config.DATA_DIR / "keys" / "gallery.key"


def _read_or_create_key(key_path: Path, create: bool) -> bytes:
    if key_path.exists():
        key = key_path.read_bytes()
        if len(key) != 32:
            raise GalleryError(f"Gallery key {key_path} is not 32 bytes.")
        return key
    if not create:
        raise GalleryError(f"Gallery key {key_path} is missing.")
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key = AESGCM.generate_key(bit_length=256)
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(key)
    logger.info("Created gallery key at %s.", key_path)
    return key


def _serialise(gallery: Gallery) -> bytes:
    arrays = {}
    for uid, value in gallery.items():
        if isinstance(value, (list, tuple)):
            arrays[_LIST_PREFIX + uid] = np.stack([np.asarray(v, np.float32) for v in value])
        else:
            arrays[_ARRAY_PREFIX + uid] = np.asarray(value, np.float32)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _deserialise(raw: bytes) -> Gallery:
    gallery: Gallery = {}
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        for key in data.files:
            if key.startswith(_LIST_PREFIX):
                gallery[key[len(_LIST_PREFIX):]] = list(data[key])
            elif key.startswith(_ARRAY_PREFIX):
                gallery[key[len(_ARRAY_PREFIX):]] = data[key]
    return gallery


def save_gallery(gallery: Gallery, path: Path, key_path: Path | None = None) -> None:
    """Encrypt and write *gallery* to *path* (atomic replace)."""
    key = _read_or_create_key(Path(key_path or default_key_path()), create=True)
    nonce = os.urandom(_NONCE_SIZE)
    blob = nonce + AESGCM(key).encrypt(nonce, _serialise(gallery), _AAD)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, path)


def load_gallery(path: Path, key_path: Path | None = None) -> Gallery:
    """Decrypt the gallery at *path*; migrate a legacy pickle; ``{}`` if none exists."""
    path = Path(path)
    key_path = Path(key_path or default_key_path())
    legacy = path.with_name("deep_gallery.pkl")

    if not path.exists():
        if legacy.exists():
            return _migrate_legacy(legacy, path, key_path)
        return {}

    key = _read_or_create_key(key_path, create=False)
    blob = path.read_bytes()
    try:
        raw = AESGCM(key).decrypt(blob[:_NONCE_SIZE], blob[_NONCE_SIZE:], _AAD)
    except Exception as exc:
        raise GalleryError(f"Cannot decrypt gallery {path}: wrong key or tampered file.") from exc
    return _deserialise(raw)


def _migrate_legacy(legacy: Path, path: Path, key_path: Path) -> Gallery:
    # The legacy file was written by this application on this machine.
    with open(legacy, "rb") as fh:
        gallery = pickle.load(fh)  # noqa: S301 - one-off migration of a local file
    save_gallery(gallery, path, key_path)
    legacy.unlink()
    logger.warning("Migrated plaintext gallery %s to encrypted %s.", legacy, path)
    return gallery
