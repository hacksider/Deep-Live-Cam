"""face_swapper.process_frame with a pre-detected target face.

None means "not detected yet" (the swapper detects), NO_FACE means detection
already ran and found nothing (the swapper must not detect again).
"""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import modules.globals  # noqa: E402
import modules.processors.frame.face_swapper as face_swapper  # noqa: E402
from modules.face_analyser import NO_FACE  # noqa: E402


class PreDetectedFaceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(modules.globals, many_faces=False, opacity=1.0))
        self.detect_calls = []
        self.swap_calls = []
        self.detected = SimpleNamespace(bbox=np.array([1.0, 2.0, 3.0, 4.0]))
        self.enterContext(patch.object(face_swapper, "get_one_face", self._detect))
        self.enterContext(patch.object(face_swapper, "swap_face", self._swap))
        self.enterContext(patch.object(face_swapper, "apply_post_processing",
                                       lambda frame, _bboxes: frame))
        self.frame = np.zeros((8, 8, 3), np.uint8)
        # What the stub swap returns, so a test can tell the swapped frame
        # from the input frame in process_frame's return value.
        self.swapped = np.full((8, 8, 3), 7, np.uint8)

    def _detect(self, frame):
        self.detect_calls.append(frame)
        return self.detected

    def _swap(self, source_face, target_face, frame):
        self.swap_calls.append(target_face)
        return self.swapped

    def test_no_face_skips_detection_and_swap(self):
        result = face_swapper.process_frame("source", self.frame, target_face=NO_FACE)

        self.assertEqual(self.detect_calls, [])
        self.assertEqual(self.swap_calls, [])
        # The unswapped frame comes back, ready to be encoded.
        self.assertIs(result, self.frame)

    def test_none_still_detects(self):
        result = face_swapper.process_frame("source", self.frame, target_face=None)

        self.assertEqual(len(self.detect_calls), 1)
        self.assertEqual(self.swap_calls, [self.detected])
        self.assertIs(result, self.swapped)

    def test_pre_detected_face_is_used_without_detection(self):
        face = SimpleNamespace(bbox=np.array([5.0, 6.0, 7.0, 8.0]))
        result = face_swapper.process_frame("source", self.frame, target_face=face)

        self.assertEqual(self.detect_calls, [])
        self.assertEqual(self.swap_calls, [face])
        self.assertIs(result, self.swapped)


class NoFaceTests(unittest.TestCase):
    def test_no_face_is_falsy_and_distinct_from_none(self):
        self.assertFalse(NO_FACE)
        self.assertIsNotNone(NO_FACE)
        self.assertEqual(repr(NO_FACE), "NO_FACE")


if __name__ == "__main__":
    unittest.main()
