"""Exercise real optical flow on repeatable, textured camera frames."""
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from modules.live_face_tracker import LiveFaceTracker
from modules.typing import Face


POINTS = np.float32([[91, 90], [151, 90], [120, 120], [96, 150], [144, 150]])
BOX = np.float32([60, 50, 180, 190])


def detected(dx=0):
    return Face(kps=POINTS + np.float32([dx, 0]), bbox=BOX + np.float32([dx, 0, dx, 0]))


class LiveFaceTrackerTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(100)
        noise = rng.integers(0, 256, (240, 240, 3), dtype=np.uint8)
        self.frame = cv2.GaussianBlur(noise, (5, 5), 1)
        self.tracker = LiveFaceTracker()

    def test_tracks_motion_and_masks_on_skipped_frames_before_swap(self):
        original = detected()
        original.landmark_2d_106 = np.tile(POINTS[0], (106, 1))
        detect = Mock(return_value=original)
        first = self.frame.copy()
        self.tracker.update(first, detect, True)
        first[:] = 0  # the swapper overwrites its input

        for i in range(1, 5):
            matrix = cv2.getRotationMatrix2D((120, 120), i * 1.5, 1 + 0.01 * i)
            matrix[:, 2] += [i * 3, -i]
            frame = cv2.warpAffine(self.frame, matrix, (240, 240))
            face = self.tracker.update(frame, detect, False)
            expected = cv2.transform(POINTS[None], matrix)[0]
            np.testing.assert_allclose(face.kps, expected, atol=0.5)
            np.testing.assert_allclose(face.landmark_2d_106[0], expected[0], atol=0.5)
            np.testing.assert_allclose(face.bbox.reshape(2, 2).mean(0), expected[2], atol=0.5)
        detect.assert_called_once()
        np.testing.assert_array_equal(original.kps, POINTS)

    def test_small_detector_jitter_is_damped_but_new_target_is_not(self):
        self.tracker.update(self.frame, lambda _: detected(), True)
        for jitter in (1, -1, 1, -1):
            face = self.tracker.update(self.frame, lambda _: detected(jitter), True)
            np.testing.assert_allclose(face.kps, POINTS, atol=0.25)
            np.testing.assert_allclose(face.bbox, BOX, atol=0.25)
        other = detected(45)
        result = self.tracker.update(self.frame, lambda _: other, True)
        np.testing.assert_array_equal(result.kps, detected(45).kps)

    def test_unreliable_motion_redetects_and_lost_face_is_dropped(self):
        self.tracker.update(self.frame, lambda _: detected(), True)
        detect = Mock(return_value=None)
        self.assertIsNone(self.tracker.update(np.zeros_like(self.frame), detect, False))
        self.assertIsNone(self.tracker.update(self.frame, detect, False))
        detect.assert_called_once()
        result = self.tracker.update(self.frame, lambda _: detected(1), True)
        np.testing.assert_array_equal(result.kps, detected(1).kps)

    def test_reset_and_resolution_change_discard_history(self):
        self.tracker.update(self.frame, lambda _: detected(), True)
        resized = self.tracker.update(self.frame[:220], lambda _: detected(1), False)
        np.testing.assert_array_equal(resized.kps, detected(1).kps)
        self.tracker.reset()
        self.assertIsNone(self.tracker.update(self.frame, Mock(), False))
