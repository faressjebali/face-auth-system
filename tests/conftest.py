"""Shared test setup.

* Points FACE_AUTH_HOME at a throwaway directory *before* face_auth is imported,
  so no test can ever write vaults, logs or security state into the repository.
* Provides a stand-in for dlib so modules that import it at top level can be
  tested without the compiled library or its landmark model.
"""

import os
import sys
import tempfile
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("FACE_AUTH_HOME", tempfile.mkdtemp(prefix="face_auth_test_"))


@pytest.fixture
def fake_dlib(monkeypatch):
    """Install a mock ``dlib`` module unless the real one is available."""
    try:
        import dlib  # noqa: F401
    except ImportError:
        monkeypatch.setitem(sys.modules, "dlib", MagicMock(name="dlib"))
    return sys.modules["dlib"]
