"""Temporal smoothing of the live target face.

The detector places the five keypoints slightly differently on every frame, and
the swapped face is aligned to them, so it trembles even on a still head. A One
Euro filter (Casiez et al., 2012) removes that: it smooths heavily while the
face is still and lets go as it speeds up, so the swap does not trail behind.
"""

import math
from typing import Any, Optional

import numpy as np

# Cutoff frequencies are in Hz and speeds in inter-ocular distances per second,
# so the result does not depend on the face size or the frame rate.
MIN_CUTOFF = 1.0
BETA = 10.0
SPEED_CUTOFF = 2.0
# Beyond this movement of the keypoints (RMS, in inter-ocular distances) or this
# change of size between two frames, or after this long without the face, it is
# a new face: start over.
MAX_JUMP = 1.0
MAX_SCALE = 1.5
MAX_GAP_S = 0.5


def _alpha(cutoff: float, dt: float) -> float:
    return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))


class FaceStabilizer:
    """Smooths the keypoints of one face over time."""

    def __init__(self) -> None:
        self._kps: Optional[np.ndarray] = None
        self._raw: Optional[np.ndarray] = None
        self._velocity: Optional[np.ndarray] = None
        self._size = 0.0
        self._time = 0.0

    def reset(self) -> None:
        self._kps = None

    def _is_new_face(self, raw: np.ndarray, size: float) -> bool:
        if size <= 0 or self._size <= 0:
            return True
        moved = float(np.sqrt(((raw - self._raw) ** 2).sum(axis=1).mean()))
        return moved > MAX_JUMP * size or not 1 / MAX_SCALE <= size / self._size <= MAX_SCALE

    def update(self, face: Any, now: float) -> None:
        """Replace ``face.kps``, detected at ``now`` seconds, with smoothed ones."""
        raw = np.asarray(face.kps, dtype=np.float64)
        if not np.isfinite(raw).all():
            # Once in the history, NaN would spoil every later frame.
            self.reset()
            return
        size = float(np.linalg.norm(raw[0] - raw[1]))
        dt = now - self._time
        if self._kps is None or not 0 < dt <= MAX_GAP_S or self._is_new_face(raw, size):
            self._kps = raw
            self._velocity = np.zeros_like(raw)
        else:
            velocity = (raw - self._raw) / (size * dt)
            self._velocity += _alpha(SPEED_CUTOFF, dt) * (velocity - self._velocity)
            # One speed for the whole face: a single noisy point must not
            # loosen the filter, and the points must not drift apart.
            speed = float(np.sqrt((self._velocity ** 2).sum(axis=1).mean()))
            self._kps = self._kps + _alpha(MIN_CUTOFF + BETA * speed, dt) * (raw - self._kps)
        self._raw = raw
        self._size = size
        self._time = now
        face.kps = self._kps.astype(np.float32)
