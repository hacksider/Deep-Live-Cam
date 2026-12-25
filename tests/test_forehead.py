"""Exercise the shared live/export paste path without loading a swap model."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import mock_open, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

import modules.globals as settings
from modules import ui
from modules.face_analyser import masking_needs_landmarks
from modules.processors.frame import face_swapper as swapper


class ForeheadTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(settings, forehead_height=1.0, mouth_mask=False,
                                         opacity=1.0, poisson_blend=False))
        self.enterContext(patch.object(swapper, "_HAS_TORCH_CUDA", False))
        self.frame = np.full((200, 200, 3), 30, np.uint8)
        self.fake = np.full((128, 128, 3), 220, np.uint8)
        self.matrix = np.float32([[1, 0, -30], [0, 1, -40]])
        landmarks = np.full((106, 2), 100, np.float32)
        landmarks[43, 1] = 90
        self.face = SimpleNamespace(bbox=np.array([40, 50, 150, 160]),
                                    landmark_2d_106=landmarks)

    def paste(self, height):
        settings.forehead_height = height
        return swapper.paste_swapped_face(self.frame.copy(), self.fake, self.matrix, self.face)

    def test_fade_is_face_local_and_does_not_modify_cached_alpha(self):
        baseline = self.paste(1.0)
        partial = self.paste(0.5)
        full = self.paste(0.0)
        np.testing.assert_array_equal(full[:81], self.frame[:81])
        np.testing.assert_array_equal(full[90:], baseline[90:])
        self.assertGreater(baseline[60, 94, 0], partial[60, 94, 0])
        self.assertGreater(partial[60, 94, 0], full[60, 94, 0])
        self.assertTrue(30 < full[85, 94, 0] < baseline[85, 94, 0])
        np.testing.assert_array_equal(self.paste(1.0), baseline)

    def test_missing_landmarks_and_detector_fallback(self):
        baseline = self.paste(1.0)
        self.face.landmark_2d_106[43, 1] = np.nan
        np.testing.assert_array_equal(self.paste(0.0), baseline)
        self.face.kps = np.float32([[50, 100], [110, 101], [80, 120], [65, 135], [90, 135]])
        np.testing.assert_array_equal(self.paste(0.0)[:90], self.frame[:90])

    def test_poisson_respects_protected_rows(self):
        settings.poisson_blend = True
        settings.opacity = 0.5
        result = self.paste(0.0)
        np.testing.assert_array_equal(result[:80], self.frame[:80])


class SimpleViewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_slider_and_camera_refresh(self):
        with patch.multiple(settings, forehead_height=1.0, mouth_mask=False), \
                patch.object(ui, "load_switch_states"), patch.object(ui, "save_switch_states") as save, \
                patch.object(ui, "get_available_cameras", side_effect=[
                    ([], ["No cameras found"]), ([2], ["Camera"]),
                ]), patch.object(ui, "_PREVIEW") as preview:
            window = ui.MainWindow(lambda: None, lambda: None)
            self.addCleanup(window.deleteLater)
            self.assertFalse(window.btn_live.isEnabled())
            window.btn_refresh.click()
            self.assertTrue(window.btn_live.isEnabled())
            self.assertFalse(masking_needs_landmarks())
            window.s_forehead.setValue(75)
            self.assertTrue(masking_needs_landmarks())
            self.assertEqual(settings.forehead_height, 0.25)
            save.assert_called_once()
            preview.refresh_timer.start.assert_called_once()
            window.s_forehead.setValue(0)
            self.assertFalse(masking_needs_landmarks())

    def test_saved_height_and_legacy_settings(self):
        with patch.dict(vars(settings)):
            for data, expected in [('{"forehead_height": 0.35}', 0.35),
                                   ('{"forehead_height": -1}', 1.0), ('{}', 1.0)]:
                with patch("builtins.open", mock_open(read_data=data)):
                    ui.load_switch_states()
                    self.assertEqual(settings.forehead_height, expected)
