from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import modules.globals as settings
from modules.processors.frame.face_swapper import create_lower_mouth_mask


class MouthMaskTest(unittest.TestCase):
    def test_open_mouth_covers_both_corners_and_lips(self):
        landmarks = np.zeros((106, 2), np.float32)
        landmarks[52:72] = [
            (50, 62), (50, 58), (50, 54), (40, 60), (60, 60),
            (42, 54), (58, 54), (35, 51), (65, 51), (30, 50),
            (44, 50), (56, 50), (70, 50), (50, 38), (50, 42),
            (50, 46), (40, 40), (60, 40), (42, 46), (58, 46),
        ]
        face = SimpleNamespace(landmark_2d_106=landmarks)
        frame = np.zeros((100, 100, 3), np.uint8)
        with patch.multiple(settings, create=True, mouth_mask_size=0, mask_blur_kernel=1):
            mask, _, _, _ = create_lower_mouth_mask(face, frame)

        x, y = landmarks[52:72].astype(int).T
        self.assertTrue(np.all(mask[y, x] == 255))
        self.assertTrue(np.all(mask[46:55, 42:59] == 255))
        self.assertEqual(mask[38, 30], 0)
