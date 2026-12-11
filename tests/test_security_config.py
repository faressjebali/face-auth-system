"""Guard rails: fail loudly if a security-relevant default is weakened by accident."""

from face_auth import config


def test_lockout_policy():
    assert config.MAX_FAILED_ATTEMPTS == 5
    assert config.LOCKOUT_DURATION_SEC == 300


def test_vault_crypto_parameters():
    assert config.KEY_DERIVATION_ITERATIONS >= 100_000
    assert config.VAULT_SALT_SIZE >= 16
    assert config.VAULT_NONCE_SIZE == 12  # 96-bit nonce recommended for AES-GCM


def test_decision_thresholds_match_calibration():
    """Thresholds must equal benchmarks/results/calibration_facenet.json."""
    import json
    from pathlib import Path

    calib = Path(__file__).parents[1] / "benchmarks" / "results" / "calibration_facenet.json"
    expected = json.loads(calib.read_text())["config"]
    for name, value in expected.items():
        assert getattr(config, name) == value, name
    assert config.CLASSICAL_WEIGHT + config.DEEP_WEIGHT == 1.0
