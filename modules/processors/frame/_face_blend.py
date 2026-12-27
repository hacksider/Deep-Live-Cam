"""Face-local compositing shared by the swapper and face enhancers."""
from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=8)
def _face_mask(size: int) -> np.ndarray:
    """Feather inside the aligned crop so the square border has zero opacity."""
    mask = np.zeros((size, size), np.float32)
    cv2.ellipse(mask, (size // 2, round(size * 0.52)),
                (round(size * 0.25), round(size * 0.34)), 0, 0, 360, 1, -1)
    kernel = 2 * round(size * 0.12) + 1
    return cv2.GaussianBlur(mask, (kernel, kernel), size * 0.045,
                            borderType=cv2.BORDER_CONSTANT)


def _bounds(frame, inverse, size, bbox):
    h, w = frame.shape[:2]
    if bbox is None:
        corners = np.float32([[0, 0], [0, size], [size, 0], [size, size]])
        warped = cv2.transform(corners[None], inverse)[0]
        left, top = warped.min(axis=0)
        right, bottom = warped.max(axis=0)
    else:
        left, top, right, bottom = bbox[:4]
    return (max(0, int(np.floor(left))), max(0, int(np.floor(top))),
            min(w, int(np.ceil(right))), min(h, int(np.ceil(bottom))))


def face_region(frame, inverse, size, bbox=None, forehead=None):
    """Return a frame view, local transform, alpha and the view's origin."""
    if bbox is not None and (len(bbox) < 4 or not np.isfinite(bbox[:4]).all()):
        return None
    x, y, right, bottom = _bounds(frame, inverse, size, bbox)
    if right <= x or bottom <= y:
        return None
    local = inverse.copy()
    local[:, 2] -= (x, y)
    alpha = cv2.warpAffine(_face_mask(size), local, (right - x, bottom - y), borderValue=0)

    if bbox is not None:
        # Limit the aligned mask to the detected face, even in profile.
        # Use the unclipped box so a face at the frame edge keeps its shape.
        x1, y1, x2, y2 = bbox[:4]
        if x2 <= x1 or y2 <= y1:
            return None
        dx = (2 * np.arange(x, right, dtype=np.float32) - x1 - x2) / (x2 - x1)
        dy = (2 * np.arange(y, bottom, dtype=np.float32) - y1 - y2) / (y2 - y1)
        fade = np.clip((1 - dx ** 2 - dy[:, None] ** 2) / 0.36, 0, 1)
        np.minimum(alpha, fade * fade * (3 - 2 * fade), out=alpha)

    if forehead is not None:
        start, end = forehead
        rows = np.arange(y, bottom, dtype=np.float32)
        alpha *= np.clip((rows - start) / max(1, end - start), 0, 1)[:, None]
    return frame[y:bottom, x:right], local, alpha, x, y


def paste_face(frame, crop, inverse, bbox=None, forehead=None):
    """Blend the face in place, sampling replicated color and transparent alpha outside the crop."""
    region = face_region(frame, inverse, crop.shape[0], bbox, forehead)
    if region is None:
        return frame
    target, local, alpha, _, _ = region
    restored = cv2.warpAffine(crop, local, alpha.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
    cv2.blendLinear(restored, target, alpha, 1.0 - alpha, dst=target)
    return frame
