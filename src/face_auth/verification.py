"""1:1 verification of a claimed identity (used by ``face-auth auth``).

Every score that reaches the decision is tied to the *claimed* user:

* **deep score**: the probe embedding is protected with the user's token and
  compared with the template decrypted from *that user's* vault entry, which
  requires the user's password;
* **classical score**: counted only when the Eigenfaces nearest neighbour is
  the claimed user.

If the vault entry cannot be opened (unknown user or wrong password), the claim
is rejected before any face comparison takes place.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from . import config
from .deep_model import cosine_similarity

logger = logging.getLogger(__name__)


class ClaimRejected(Exception):
    """The claim cannot be scored (unknown user, wrong password, no embedding)."""


@dataclass(frozen=True)
class ClaimScores:
    classical: float
    deep: float
    deep_match: bool


def fit_embedding(emb: np.ndarray, dim: int = config.PROJECTION_INPUT_DIM) -> np.ndarray:
    """Zero-pad or truncate *emb* to the BioHashing input dimension."""
    emb = emb.flatten()
    if emb.shape[0] < dim:
        return np.pad(emb, (0, dim - emb.shape[0]))
    return emb[:dim]


def score_claim(
    user_id: str,
    face: dict,
    password: str,
    token: str,
    *,
    vault,
    deep_model,
    cancelable,
    eigenfaces=None,
) -> ClaimScores:
    """
    Score a probe face against the claimed user's enrolled template only.

    Parameters
    ----------
    face : dict
        Output of :func:`face_auth.preprocessing.normalize_face`
        (``"color"`` and ``"gray"`` keys).
    vault, deep_model, cancelable, eigenfaces
        Injected components (``eigenfaces`` is optional).

    Raises
    ------
    ClaimRejected
        When the claimed user's template cannot be decrypted or no embedding
        can be extracted from the probe.
    """
    stored = vault.retrieve(user_id, password)
    if stored is None:
        raise ClaimRejected("unknown user or wrong password")

    emb = deep_model.extract_embedding(face["color"])
    if emb is None:
        raise ClaimRejected("no face embedding could be extracted")

    probe = cancelable.protect(fit_embedding(emb), token)
    deep = cosine_similarity(probe, stored)

    classical = 0.0
    if eigenfaces is not None:
        try:
            label, score = eigenfaces.predict(face["gray"])
            if label == user_id:
                classical = float(score)
        except Exception as exc:  # a broken classical model must not grant access
            logger.warning("Eigenfaces predict error: %s", exc)

    return ClaimScores(
        classical=classical,
        deep=float(deep),
        deep_match=deep >= config.VAULT_COSINE_THRESHOLD,
    )
