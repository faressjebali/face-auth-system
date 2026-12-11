"""Unit tests for authenticator.py."""

import pytest

from face_auth import config
from face_auth.authenticator import Authenticator


@pytest.fixture
def auth():
    return Authenticator(classical_weight=0.4, deep_weight=0.6, threshold=0.6)


# ---------------------------------------------------------------------------
# fuse_scores
# ---------------------------------------------------------------------------

def test_fuse_scores_weighted(auth):
    # 0.4 * 1.0 + 0.6 * 1.0 = 1.0
    assert abs(auth.fuse_scores(1.0, 1.0) - 1.0) < 1e-6


def test_fuse_scores_all_zero(auth):
    assert auth.fuse_scores(0.0, 0.0) == 0.0


def test_fuse_scores_clamps_inputs(auth):
    # Values outside [0,1] are clipped
    score = auth.fuse_scores(-1.0, 2.0)
    assert 0.0 <= score <= 1.0


def test_fuse_scores_midpoint(auth):
    fused = auth.fuse_scores(0.0, 1.0)
    assert abs(fused - auth.deep_weight) < 1e-6


# ---------------------------------------------------------------------------
# authenticate — basic decisions
# ---------------------------------------------------------------------------

def test_granted_above_threshold(auth):
    result = auth.authenticate(1.0, 1.0)
    assert result.decision == "GRANTED"


def test_denied_below_threshold(auth):
    result = auth.authenticate(0.0, 0.0)
    assert result.decision == "DENIED"


def test_result_scores_stored(auth):
    result = auth.authenticate(0.7, 0.8)
    assert 0.0 <= result.combined_score <= 1.0
    assert result.classical_score == pytest.approx(0.7, abs=1e-3)
    assert result.deep_score == pytest.approx(0.8, abs=1e-3)


# ---------------------------------------------------------------------------
# update_threshold
# ---------------------------------------------------------------------------

def test_update_threshold(auth):
    auth.update_threshold(0.9)
    assert auth.threshold == pytest.approx(0.9)
    result = auth.authenticate(0.7, 0.7)
    assert result.decision == "DENIED"


def test_update_threshold_clamps():
    auth = Authenticator()
    auth.update_threshold(5.0)
    assert auth.threshold == 1.0
    auth.update_threshold(-1.0)
    assert auth.threshold == 0.0


# ---------------------------------------------------------------------------
# Weight normalisation
# ---------------------------------------------------------------------------

def test_weights_normalised():
    auth = Authenticator(classical_weight=1.0, deep_weight=3.0)
    assert abs(auth.classical_weight + auth.deep_weight - 1.0) < 1e-6


def test_zero_weights_raises():
    with pytest.raises(ValueError):
        Authenticator(classical_weight=0.0, deep_weight=0.0)


# ---------------------------------------------------------------------------
# Fusion with the shipped configuration (0.4 classical / 0.6 deep, calibrated t)
# ---------------------------------------------------------------------------


def test_default_weights_and_threshold():
    a = Authenticator()
    assert a.classical_weight == pytest.approx(0.4)
    assert a.deep_weight == pytest.approx(0.6)
    assert a.threshold == pytest.approx(config.AUTH_THRESHOLD)


@pytest.mark.parametrize(
    ("classical", "deep", "expected"),
    [
        (0.5, 0.5, 0.5),
        (1.0, 0.0, 0.4),
        (0.0, 1.0, 0.6),
        (0.25, 0.75, 0.55),
    ],
)
def test_fused_score_is_weighted_mean(classical, deep, expected):
    assert Authenticator().fuse_scores(classical, deep) == pytest.approx(expected)


def test_score_exactly_at_threshold_is_granted():
    # Equal inputs fuse to themselves; ">=" means GRANTED at the threshold.
    t = config.AUTH_THRESHOLD
    assert Authenticator().authenticate(t, t).decision == "GRANTED"


def test_score_just_below_threshold_is_denied():
    t = config.AUTH_THRESHOLD - 0.01
    assert Authenticator().authenticate(t, t).decision == "DENIED"


def test_classical_path_alone_cannot_grant():
    assert Authenticator().authenticate(1.0, 0.0).decision == "DENIED"


def test_matched_identity_defaults_to_unknown():
    assert Authenticator().authenticate(1.0, 1.0).matched_identity == "unknown"
    assert Authenticator().authenticate(1.0, 1.0, "bob").matched_identity == "bob"
