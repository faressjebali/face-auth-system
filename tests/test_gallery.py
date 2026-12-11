"""Unit tests for gallery.py (encrypted 1:N embedding gallery)."""

import pickle

import numpy as np
import pytest

from face_auth.gallery import GalleryError, load_gallery, save_gallery


@pytest.fixture
def paths(tmp_path):
    return tmp_path / "models" / "deep_gallery.enc", tmp_path / "keys" / "gallery.key"


@pytest.fixture
def gallery():
    rng = np.random.default_rng(0)
    return {
        "cli-user": rng.standard_normal(512).astype(np.float32),
        "gui-user": [rng.standard_normal(512).astype(np.float32) for _ in range(3)],
    }


def test_roundtrip_keeps_both_formats(paths, gallery):
    save_gallery(gallery, *paths)
    loaded = load_gallery(*paths)
    assert set(loaded) == set(gallery)
    np.testing.assert_array_equal(loaded["cli-user"], gallery["cli-user"])
    assert isinstance(loaded["gui-user"], list)
    assert len(loaded["gui-user"]) == 3
    for got, want in zip(loaded["gui-user"], gallery["gui-user"], strict=True):
        np.testing.assert_array_equal(got, want)


def test_missing_gallery_is_empty(paths):
    assert load_gallery(*paths) == {}


def test_key_created_once_with_256_bits(paths, gallery):
    path, key_path = paths
    save_gallery(gallery, path, key_path)
    key = key_path.read_bytes()
    assert len(key) == 32
    save_gallery(gallery, path, key_path)
    assert key_path.read_bytes() == key


def test_file_reveals_no_user_id_or_embedding(paths, gallery):
    path, key_path = paths
    save_gallery(gallery, path, key_path)
    blob = path.read_bytes()
    assert b"cli-user" not in blob
    assert gallery["cli-user"].tobytes()[:64] not in blob


def test_tampered_gallery_is_rejected(paths, gallery):
    path, key_path = paths
    save_gallery(gallery, path, key_path)
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises(GalleryError):
        load_gallery(path, key_path)


def test_wrong_or_missing_key_is_rejected(paths, gallery):
    path, key_path = paths
    save_gallery(gallery, path, key_path)
    key_path.write_bytes(b"\x00" * 32)
    with pytest.raises(GalleryError):
        load_gallery(path, key_path)
    key_path.unlink()
    with pytest.raises(GalleryError):
        load_gallery(path, key_path)


def test_legacy_pickle_is_migrated_and_deleted(paths, gallery):
    path, key_path = paths
    legacy = path.with_name("deep_gallery.pkl")
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(pickle.dumps(gallery))

    loaded = load_gallery(path, key_path)
    assert set(loaded) == set(gallery)
    assert not legacy.exists()
    assert path.exists()
    assert set(load_gallery(path, key_path)) == set(gallery)


def test_enrollment_writes_encrypted_gallery(tmp_path, monkeypatch, fake_dlib):
    import cv2

    from face_auth import config, enrollment, preprocessing
    from face_auth.vault import EmbeddingVault

    gallery_path = tmp_path / "models" / "deep_gallery.enc"
    monkeypatch.setattr(enrollment, "_GALLERY_PATH", gallery_path)
    monkeypatch.setattr(config, "ENROLLED_FACES_DIR", tmp_path / "faces")
    monkeypatch.setattr(
        preprocessing, "preprocess_image",
        lambda img, **_: [{"color": img, "gray": cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)}],
    )

    class Fake:
        def extract_embedding(self, _img):
            v = np.ones(512, np.float32)
            return v / np.linalg.norm(v)

    img = tmp_path / "a.png"
    cv2.imwrite(str(img), np.full((64, 64, 3), 100, np.uint8))
    manager = enrollment.EnrollmentManager(vault=EmbeddingVault(tmp_path / "v"), deep_model=Fake())
    assert manager.enroll_from_images("alice", [str(img)], "pw", "tok")

    assert gallery_path.exists()
    assert not gallery_path.with_name("deep_gallery.pkl").exists()
    assert b"alice" not in gallery_path.read_bytes()
    assert "alice" in enrollment._load_gallery()
