"""Keep the single-face Live crop aligned between detector runs."""

from collections.abc import Callable

import cv2
import numpy as np

from modules.typing import Face, Frame


def _predict(previous: Frame, current: Frame, face: Face) -> Face | None:
    """Estimate one translation, rotation and scale from motion on the raw face."""
    if previous.shape != current.shape:
        return None
    points = np.asarray(face.kps, dtype=np.float32)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return None
    eyes = points[1] - points[0]
    span = float(np.linalg.norm(eyes))
    if span < 5:
        return None

    # Include the cheeks and eye corners so a blink or a moving mouth can't
    # steer the whole crop. Fit a rigid motion with uniform scale, no shear.
    anchors = np.vstack((points, points[:2] - eyes * 0.2, points[:2] + eyes * 0.2,
                         (points[:2] + points[3:]) * 0.5))
    moved, status, error = cv2.calcOpticalFlowPyrLK(
        previous, current, anchors, None, winSize=(21, 21), maxLevel=3
    )
    valid = (status.ravel() != 0) & (error.ravel() < 25)
    if valid.sum() < 6:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(
        anchors[valid], moved[valid], ransacReprojThreshold=max(1.5, span * 0.025)
    )
    if matrix is None or inliers.sum() < 6:
        return None
    scale = float(np.linalg.norm(matrix[0, :2]))
    if not 0.8 <= scale <= 1.25:
        return None

    def transform(coords):
        return cv2.transform(coords[None], matrix)[0]

    # Rotate the landmarks, but keep the box axis-aligned without expanding
    # it on every small rotation.
    box = face.bbox.reshape(2, 2)
    center = box.mean(axis=0, keepdims=True)
    bbox = (transform(center) + (box - center) * scale).reshape(4)
    predicted = Face(kps=transform(points), bbox=bbox, det_score=getattr(face, "det_score", None))
    if getattr(face, "landmark_2d_106", None) is not None:
        predicted.landmark_2d_106 = transform(face.landmark_2d_106)
    return predicted


class LiveFaceTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.face = None
        self.gray = None

    def update(self, frame: Frame, detect: Callable[[Frame], Face | None], refresh: bool) -> Face | None:
        if self.gray is None and not refresh:
            return self.face

        # The swapper writes into the camera frame. Save grayscale before
        # processing so neither generated pixels nor the FPS overlay feed back.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        predicted = None
        if self.gray is not None:
            try:
                predicted = _predict(self.gray, gray, self.face)
            except cv2.error:
                pass  # Fall back to a fresh detection on this frame.

        if refresh or predicted is None:
            face = detect(frame)
            if predicted is not None and face is not None:
                # Smooth only the detector's residual error after motion.
                # Large pose changes and new targets take effect immediately.
                span = np.linalg.norm(predicted.kps[0] - predicted.kps[1])
                error = np.linalg.norm(face.kps - predicted.kps, axis=1).mean() / span
                weight = float(np.clip(0.15 + 8 * (error - 0.02), 0.15, 1))
                if weight < 1:
                    face.kps = predicted.kps + weight * (face.kps - predicted.kps)
                    face.bbox = predicted.bbox + weight * (face.bbox - predicted.bbox)
        else:
            face = predicted

        self.face = face
        self.gray = gray if getattr(face, "kps", None) is not None else None
        return face
