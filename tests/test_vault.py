"""Unit tests for vault.py (AES-256-GCM encrypted embedding store)."""


import numpy as np
import pytest

from face_auth.vault import EmbeddingVault


@pytest.fixture
def vault(tmp_path):
    return EmbeddingVault(vault_dir=tmp_path)


@pytest.fixture
def embedding():
    rng = np.random.default_rng(42)
    emb = rng.random(256).astype(np.float32)
    return emb / np.linalg.norm(emb)


def test_store_creates_file(vault, embedding, tmp_path):
    vault.store("alice", embedding, "password123")
    assert len(list(tmp_path.glob("*.vault"))) == 1


def test_retrieve_roundtrip(vault, embedding):
    vault.store("alice", embedding, "secret")
    recovered = vault.retrieve("alice", "secret")
    assert recovered is not None
    np.testing.assert_allclose(recovered, embedding, rtol=1e-5)


def test_wrong_password_returns_none(vault, embedding):
    vault.store("alice", embedding, "correct_pw")
    recovered = vault.retrieve("alice", "wrong_pw")
    assert recovered is None


def test_missing_user_returns_none(vault):
    assert vault.retrieve("nobody", "pw") is None


def test_delete(vault, embedding):
    vault.store("alice", embedding, "pw")
    assert vault.exists("alice")
    assert vault.delete("alice")
    assert not vault.exists("alice")


def test_delete_nonexistent_returns_false(vault):
    assert not vault.delete("ghost")


def test_verify_correct(vault, embedding):
    # Store the embedding itself; cosine similarity = 1.0
    vault.store("alice", embedding, "pw")
    match, sim = vault.verify("alice", embedding, "pw")
    assert sim > 0.9


def test_verify_wrong_password(vault, embedding):
    vault.store("alice", embedding, "correct")
    match, sim = vault.verify("alice", embedding, "wrong")
    assert not match
    assert sim == 0.0


def test_different_users_isolated(vault, embedding):
    bob_emb = np.flip(embedding).copy()
    vault.store("alice", embedding, "pw")
    vault.store("bob", bob_emb, "pw")
    alice_rec = vault.retrieve("alice", "pw")
    bob_rec = vault.retrieve("bob", "pw")
    np.testing.assert_allclose(alice_rec, embedding, rtol=1e-5)
    np.testing.assert_allclose(bob_rec, bob_emb, rtol=1e-5)


def test_list_users(vault, embedding):
    vault.store("alice", embedding, "pw")
    vault.store("bob", embedding, "pw")
    users = vault.list_users()
    assert len(users) == 2


# ---------------------------------------------------------------------------
# AES-256-GCM / PBKDF2 properties
# ---------------------------------------------------------------------------


def _vault_file(tmp_path):
    files = list(tmp_path.glob("*.vault"))
    assert len(files) == 1
    return files[0]


def test_tampered_ciphertext_is_rejected(vault, embedding, tmp_path):
    vault.store("alice", embedding, "pw")
    path = _vault_file(tmp_path)
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01  # flip one bit of the GCM tag/ciphertext
    path.write_bytes(bytes(data))
    assert vault.retrieve("alice", "pw") is None


def test_fresh_salt_and_nonce_on_every_store(vault, embedding, tmp_path):
    from face_auth import config

    vault.store("alice", embedding, "pw")
    first = _vault_file(tmp_path).read_bytes()
    vault.store("alice", embedding, "pw")
    second = _vault_file(tmp_path).read_bytes()

    header = config.VAULT_SALT_SIZE + config.VAULT_NONCE_SIZE
    assert first[: config.VAULT_SALT_SIZE] != second[: config.VAULT_SALT_SIZE]
    assert first[config.VAULT_SALT_SIZE : header] != second[config.VAULT_SALT_SIZE : header]
    assert first[header:] != second[header:]


def test_embedding_is_not_stored_in_clear(vault, embedding, tmp_path):
    vault.store("alice", embedding, "pw")
    raw = _vault_file(tmp_path).read_bytes()
    plain = embedding.astype(np.float32).tobytes()
    assert plain not in raw
    assert plain.hex().encode() not in raw
    assert b"embedding" not in raw


def test_file_name_does_not_reveal_user_id(vault, embedding, tmp_path):
    vault.store("alice", embedding, "pw")
    assert "alice" not in _vault_file(tmp_path).name


def test_derived_key_depends_on_password_and_salt():
    from face_auth.vault import _derive_key

    salt_a, salt_b = b"\x00" * 16, b"\x01" * 16
    key = _derive_key(b"pw", salt_a)
    assert len(key) == 32  # AES-256
    assert key == _derive_key(b"pw", salt_a)
    assert key != _derive_key(b"other", salt_a)
    assert key != _derive_key(b"pw", salt_b)
