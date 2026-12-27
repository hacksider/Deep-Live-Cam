"""Verify the original swap coverage and the separate enhancer edge masks."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import modules.globals as settings
from modules.processors.frame import _onnx_enhancer as gpen, face_enhancer, face_swapper


class FaceBlendTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((320, 360, 3), 24, np.uint8)
        self.face = SimpleNamespace(
            bbox=np.float32([100, 60, 260, 260]),
            kps=np.float32([[143, 130], [217, 130], [180, 167], [152, 209], [208, 209]]),
        )
        self.enterContext(patch.multiple(settings, forehead_height=1.0, mouth_mask=False,
                                         opacity=1.0, poisson_blend=False, many_faces=False))

    def check_blend(self, result):
        y, x = np.ogrid[:320, :360]
        outside = ((x - 180) / 80) ** 2 + ((y - 160) / 100) ** 2 >= 1
        np.testing.assert_array_equal(result[outside], self.frame[outside])
        for x, y in self.face.kps.astype(int):
            self.assertGreater(result[y, x, 0], 170)
        line = result[160, :, 0].astype(float)
        self.assertLess(np.abs(np.diff(line)).max(), 30)

    def test_gpen_preserves_background_and_feathers_edges(self):
        for size in (256, 512):
            with self.subTest(size=size), patch.object(gpen, "run_inference",
                    return_value=np.ones((1, 3, size, size), np.float32)):
                session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input")])
                result = gpen.enhance_face_onnx(self.frame.copy(), self.face, session, size)
                self.check_blend(result)

    def test_gpen_alignment_matches_original_template(self):
        points = np.float32([[0.31556875, 0.4615741], [0.68262291, 0.4615741],
                             [0.50009375, 0.6405054], [0.34947187, 0.8246919],
                             [0.65343645, 0.8246919]])
        for size in (256, 512):
            expected, _ = cv2.estimateAffinePartial2D(self.face.kps, points * size, method=cv2.LMEDS)
            forward, inverse = gpen._get_face_affine(self.face, size)
            np.testing.assert_array_equal(forward, expected)
            np.testing.assert_array_equal(inverse, cv2.invertAffineTransform(expected))

    def test_swap_preserves_original_cheek_and_jaw_coverage(self):
        # The 230217e swap mask was defined in crop space and wasn't clipped
        # by the detector box. A white crop on black exposes the exact alpha.
        mask = np.zeros((128, 128), np.uint8)
        cv2.ellipse(mask, (64, 64), (56, 56), 0, 0, 360, 255, -1)
        expected = cv2.GaussianBlur(mask, (31, 31), 12)
        crop = np.full((128, 128, 3), 255, np.uint8)
        self.face.bbox = np.float32([24, 14, 104, 114])
        with patch.object(face_swapper, "_HAS_TORCH_CUDA", False):
            result = face_swapper.paste_swapped_face(
                np.zeros_like(crop), crop, np.eye(2, 3, dtype=np.float32), self.face)
        # Only the outer eight pixels of the crop should change.
        np.testing.assert_array_equal(result[8:-8, 8:-8, 0], expected[8:-8, 8:-8])

    def test_swap_fades_to_background_on_all_four_crop_edges(self):
        crop = np.full((128, 128, 3), 255, np.uint8)
        matrix = np.float32([[1, 0, -116], [0, 1, -96]])
        result = face_swapper.paste_swapped_face(self.frame.copy(), crop, matrix, self.face)
        region = result[96:224, 116:244]
        np.testing.assert_array_equal(region[[0, -1], :], 24)
        np.testing.assert_array_equal(region[:, [0, -1]], 24)
        # Clearing just the border would move the sharp seam one pixel inward.
        for axis in (0, 1):
            self.assertLess(np.abs(np.diff(result[:, :, 0].astype(int), axis=axis)).max(), 30)

    def test_gfpgan_preserves_background(self):
        info = SimpleNamespace(name="input", shape=(1, 3, 512, 512))
        session = SimpleNamespace(get_inputs=lambda: [info])
        with patch.object(face_enhancer, "get_face_enhancer", return_value=session), \
             patch.object(face_enhancer, "get_many_faces", return_value=[self.face]), \
             patch.object(gpen, "run_inference", return_value=np.ones(info.shape, np.float32)):
            self.check_blend(face_enhancer.enhance_face(self.frame.copy()))

    def test_cached_enhancement_follows_current_face(self):
        info = SimpleNamespace(name="input", shape=(1, 3, 512, 512))
        session = SimpleNamespace(get_inputs=lambda: [info])
        cache = {"frame_count": 1, "enhanced_bgr": None}
        with patch.object(face_enhancer, "get_face_enhancer", return_value=session), \
             patch.object(face_enhancer, "_enh_live_cache", cache), \
             patch.object(gpen, "run_inference", return_value=np.ones(info.shape, np.float32)) as run:
            first = face_enhancer.enhance_face(self.frame.copy(), [self.face])
            self.face.bbox[::2] += 30
            self.face.kps[:, 0] += 30
            second = face_enhancer.enhance_face(self.frame.copy(), [self.face])
            run.assert_called_once()
            np.testing.assert_allclose(second, np.roll(first, 30, axis=1), atol=1)

    def test_rotated_swap_and_clipped_face(self):
        crop = np.full((128, 128, 3), 255, np.uint8)
        # Use exact multiples of 1/8 in the frame-to-crop transform so
        # OpenCV samples the same pixels after shifting the ROI origin.
        matrix = np.float64([[0.5, 0.125, -46], [-0.125, 0.5, 6.5]])
        result = face_swapper.paste_swapped_face(self.frame.copy(), crop, matrix, self.face)
        self.assertGreater(result[160, 105, 0], 230)
        self.assertGreater(result[240, 180, 0], 230)
        np.testing.assert_array_equal(result[:10], self.frame[:10])
        matrix[:, 2] += matrix[:, :2] @ [160, 0]
        self.face.bbox[::2] -= 160
        clipped = face_swapper.paste_swapped_face(self.frame.copy(), crop, matrix, self.face)
        np.testing.assert_array_equal(clipped[:, :200], result[:, 160:])
        np.testing.assert_array_equal(clipped[:, 200:], self.frame[:, 200:])
