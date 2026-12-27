"""Use a contrasting model output to expose any crop leaking onto the background."""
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
        matrix = cv2.getRotationMatrix2D((180, 160), 12, 0.48)
        matrix[:, 2] += [64 - 180, 64 - 160]
        result = face_swapper.paste_swapped_face(self.frame.copy(), crop, matrix, self.face)
        self.check_blend(result)
        matrix[:, 2] += matrix[:, :2] @ [160, 0]
        self.face.bbox[::2] -= 160
        clipped = face_swapper.paste_swapped_face(self.frame.copy(), crop, matrix, self.face)
        # OpenCV's fixed-point affine sampling can round one level differently
        # when the clipped region changes the transform's origin.
        np.testing.assert_allclose(clipped[:, :100], result[:, 160:260], atol=1)
        np.testing.assert_array_equal(clipped[:, 100:], self.frame[:, 100:])
