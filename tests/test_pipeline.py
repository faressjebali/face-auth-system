"""End-to-end tests of enrollment and the CLI security gate.

No webcam, no dlib model and no DeepFace weights: face detection and the
embedding network are replaced by deterministic fakes.
"""

import argparse

import cv2
import numpy as np
import pytest

from face_auth import config
from face_auth.cancelable_biometrics import CancelableBiometrics
from face_auth.vault import EmbeddingVault


class FakeDeepModel:
    """Maps an image to a fixed unit embedding derived from its mean intensity."""

    def extract_embedding(self, img):
        seed = int(img.mean())
        v = np.random.default_rng(seed).standard_normal(config.PROJECTION_INPUT_DIM)
        return (v / np.linalg.norm(v)).astype(np.float32)


@pytest.fixture
def enrollment_env(tmp_path, monkeypatch, fake_dlib):
    from face_auth import enrollment, preprocessing

    monkeypatch.setattr(enrollment, "_GALLERY_PATH", tmp_path / "models" / "gallery.pkl")
    monkeypatch.setattr(config, "ENROLLED_FACES_DIR", tmp_path / "faces")
    monkeypatch.setattr(
        preprocessing,
        "preprocess_image",
        lambda img, **_: [{"color": img, "gray": cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)}],
    )
    vault = EmbeddingVault(tmp_path / "vault")
    manager = enrollment.EnrollmentManager(
        vault=vault, deep_model=FakeDeepModel(), cancelable=CancelableBiometrics()
    )
    img_path = tmp_path / "probe.png"
    cv2.imwrite(str(img_path), np.full((128, 128, 3), 120, dtype=np.uint8))
    return manager, vault, img_path


def _protected_probe(img_path, token):
    emb = FakeDeepModel().extract_embedding(cv2.imread(str(img_path)))
    return CancelableBiometrics().protect(emb, token)


def test_enrolled_template_verifies_with_right_secrets(enrollment_env):
    manager, vault, img = enrollment_env
    assert manager.enroll_from_images("alice", [str(img)], "pw", "tok")
    match, sim = vault.verify("alice", _protected_probe(img, "tok"), "pw")
    assert match
    assert sim == pytest.approx(1.0)


def test_wrong_password_cannot_open_template(enrollment_env):
    manager, vault, img = enrollment_env
    manager.enroll_from_images("alice", [str(img)], "pw", "tok")
    assert vault.verify("alice", _protected_probe(img, "tok"), "wrong") == (False, 0.0)


def test_wrong_token_does_not_match(enrollment_env):
    manager, vault, img = enrollment_env
    manager.enroll_from_images("alice", [str(img)], "pw", "tok")
    match, sim = vault.verify("alice", _protected_probe(img, "other-token"), "pw")
    assert not match
    assert sim < config.VAULT_COSINE_THRESHOLD


def test_delete_removes_template_and_crops(enrollment_env):
    manager, vault, img = enrollment_env
    manager.enroll_from_images("alice", [str(img)], "pw", "tok")
    assert manager.delete_user("alice")
    assert not vault.exists("alice")
    assert not (config.ENROLLED_FACES_DIR / "alice").exists()


def test_cli_auth_is_blocked_while_locked_out(tmp_path, monkeypatch, fake_dlib, capsys):
    from face_auth import main, security_monitor

    state = tmp_path / "security_state.json"
    real_monitor = security_monitor.SecurityMonitor
    monkeypatch.setattr(
        security_monitor, "SecurityMonitor", lambda: real_monitor(state_file=state)
    )
    locked = real_monitor(state_file=state)
    for _ in range(config.MAX_FAILED_ATTEMPTS):
        locked.record_failure("alice")

    args = argparse.Namespace(
        user="alice", image=str(tmp_path / "never_read.png"), camera=False, camera_id=0,
        password="pw", token="tok", liveness=False, deepfake=False,
    )
    assert main.cmd_auth(args) == 1
    assert "[BLOCKED]" in capsys.readouterr().out
