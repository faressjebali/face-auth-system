"""1:1 verification of a claimed identity, including the impersonation regression.

DeepFace and face detection are replaced by fakes: each synthetic "face" is a
flat image whose grey level determines a fixed embedding.
"""

import argparse

import cv2
import numpy as np
import pytest

from face_auth import config
from face_auth.cancelable_biometrics import CancelableBiometrics
from face_auth.deep_model import DeepFaceModel
from face_auth.vault import EmbeddingVault
from face_auth.verification import ClaimRejected, fit_embedding, score_claim

ALICE_GREY, BOB_GREY = 120, 200


class FakeDeepModel(DeepFaceModel):
    """Real DeepFaceModel (identify, compare...) with a deterministic embedder.

    ``dim`` mimics the backend: 128 for FaceNet, 512 for ArcFace.
    """

    dim = 128

    def extract_embedding(self, face_img):
        v = np.random.default_rng(int(face_img.mean())).standard_normal(self.dim)
        return (v / np.linalg.norm(v)).astype(np.float32)


class FakeArcFace(FakeDeepModel):
    dim = 512


def _face(grey: int) -> dict:
    color = np.full((128, 128, 3), grey, dtype=np.uint8)
    return {"color": color, "gray": cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)}


@pytest.fixture
def vault(tmp_path):
    return EmbeddingVault(tmp_path / "vault")


@pytest.fixture
def enrolled(vault):
    cb = CancelableBiometrics()
    for user, grey, pw, tok in (("alice", ALICE_GREY, "alice-pw", "alice-tok"),
                                ("bob", BOB_GREY, "bob-pw", "bob-tok")):
        emb = FakeDeepModel().extract_embedding(_face(grey)["color"])
        vault.store(user, cb.protect(fit_embedding(emb), tok), pw)
    return vault


def _score(vault, user, grey, pw, tok, eigenfaces=None):
    return score_claim(user, _face(grey), pw, tok, vault=vault, deep_model=FakeDeepModel(),
                       cancelable=CancelableBiometrics(), eigenfaces=eigenfaces)


# ---------------------------------------------------------------------------
# score_claim
# ---------------------------------------------------------------------------


def test_genuine_claim_matches(enrolled):
    s = _score(enrolled, "alice", ALICE_GREY, "alice-pw", "alice-tok")
    assert s.deep_match
    assert s.deep == pytest.approx(1.0)


def test_wrong_password_is_rejected(enrolled):
    with pytest.raises(ClaimRejected):
        _score(enrolled, "alice", ALICE_GREY, "guess", "alice-tok")


def test_unknown_user_is_rejected(enrolled):
    with pytest.raises(ClaimRejected):
        _score(enrolled, "mallory", ALICE_GREY, "x", "y")


def test_other_face_with_stolen_secrets_does_not_match(enrolled):
    s = _score(enrolled, "alice", BOB_GREY, "alice-pw", "alice-tok")
    assert not s.deep_match
    assert s.deep < config.VAULT_COSINE_THRESHOLD


def test_wrong_token_does_not_match(enrolled):
    s = _score(enrolled, "alice", ALICE_GREY, "alice-pw", "bob-tok")
    assert not s.deep_match


class _Eigen:
    def __init__(self, label, score=0.9):
        self.label, self.score = label, score

    def predict(self, _gray):
        return self.label, self.score


def test_classical_score_counts_only_for_claimed_user(enrolled):
    args = (enrolled, "alice", ALICE_GREY, "alice-pw", "alice-tok")
    assert _score(*args, eigenfaces=_Eigen("alice")).classical == pytest.approx(0.9)
    assert _score(*args, eigenfaces=_Eigen("bob")).classical == 0.0


def test_broken_classical_model_scores_zero(enrolled):
    class Broken:
        def predict(self, _gray):
            raise ValueError("shape mismatch")

    s = _score(enrolled, "alice", ALICE_GREY, "alice-pw", "alice-tok", eigenfaces=Broken())
    assert s.classical == 0.0


# ---------------------------------------------------------------------------
# CLI regression: an enrolled user must not log in as someone else
# ---------------------------------------------------------------------------


class FakeEigenfaces:
    """Trained classical model that recognises each enrolled face as its owner."""

    def load(self, _path):
        pass

    def predict(self, gray):
        return ("alice" if int(gray.mean()) == ALICE_GREY else "bob"), 0.5


@pytest.fixture(params=[FakeDeepModel, FakeArcFace], ids=["facenet-128d", "arcface-512d"])
def cli(request, tmp_path, monkeypatch, fake_dlib):
    model_cls = request.param
    from face_auth import (
        classical_model,
        deep_model,
        enrollment,
        main,
        preprocessing,
        security_monitor,
        vault,
    )

    real_vault, real_monitor = vault.EmbeddingVault, security_monitor.SecurityMonitor
    monkeypatch.setattr(vault, "EmbeddingVault", lambda *a, **k: real_vault(tmp_path / "vault"))
    monkeypatch.setattr(
        security_monitor, "SecurityMonitor",
        lambda: real_monitor(state_file=tmp_path / "state.json"),
    )
    monkeypatch.setattr(deep_model, "DeepFaceModel", model_cls)
    monkeypatch.setattr(enrollment, "_GALLERY_PATH", tmp_path / "gallery.pkl")
    monkeypatch.setattr(config, "ENROLLED_FACES_DIR", tmp_path / "faces")
    eigen_path = tmp_path / "eigenfaces.pkl"
    eigen_path.touch()
    monkeypatch.setattr(config, "EIGENFACES_MODEL_PATH", eigen_path)
    monkeypatch.setattr(classical_model, "EigenfacesModel", FakeEigenfaces)
    monkeypatch.setattr(
        preprocessing, "preprocess_image",
        lambda img, **_: [{"color": img, "gray": cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)}],
    )

    images = {}
    for name, grey in (("alice", ALICE_GREY), ("bob", BOB_GREY)):
        path = tmp_path / f"{name}.png"
        cv2.imwrite(str(path), np.full((128, 128, 3), grey, dtype=np.uint8))
        images[name] = str(path)

    manager = enrollment.EnrollmentManager(
        vault=real_vault(tmp_path / "vault"), deep_model=model_cls(),
        cancelable=CancelableBiometrics(),
    )
    assert manager.enroll_from_images("alice", [images["alice"]], "alice-pw", "alice-tok")
    assert manager.enroll_from_images("bob", [images["bob"]], "bob-pw", "bob-tok")

    def auth(user, image, password, token):
        args = argparse.Namespace(user=user, image=images[image], camera=False, camera_id=0,
                                  password=password, token=token, liveness=False,
                                  deepfake=False)
        return main.cmd_auth(args)

    return auth


def test_cli_grants_genuine_user(cli, capsys):
    assert cli("alice", "alice", "alice-pw", "alice-tok") == 0
    assert "[GRANTED]" in capsys.readouterr().out


def test_cli_enrolled_user_cannot_impersonate_another(cli, capsys):
    # Bob shows his own face, claims to be Alice and guesses her secrets.
    assert cli("alice", "bob", "guess", "guess") == 1
    assert "[GRANTED]" not in capsys.readouterr().out


def test_cli_rejects_wrong_password_for_own_face(cli, capsys):
    assert cli("alice", "alice", "wrong", "alice-tok") == 1
    assert "wrong password" in capsys.readouterr().out
