"""macOS camera names, without touching a real camera."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from modules import ui  # noqa: E402


class MacCameraTest(unittest.TestCase):
    def setUp(self):
        self.enumerate = self.enterContext(patch("cv2_enumerate_cameras.enumerate_cameras"))
        self.enterContext(patch("modules.ui.platform.system", return_value="Darwin"))

    def test_lists_every_camera_by_name(self):
        self.enumerate.return_value = [
            SimpleNamespace(index=0, name="MacBook Pro Camera"),
            SimpleNamespace(index=1, name=""),
            SimpleNamespace(index=2, name="OBS Virtual Camera"),
        ]
        self.assertEqual(
            ui.get_available_cameras(),
            ([0, 1, 2], ["MacBook Pro Camera", "Camera 1", "OBS Virtual Camera"]),
        )
        self.enumerate.assert_called_once_with(cv2.CAP_AVFOUNDATION)

    def test_refresh_keeps_the_selected_camera_when_names_match(self):
        app = QApplication.instance() or QApplication([])
        self.enumerate.return_value = [
            SimpleNamespace(index=i, name="USB Camera") for i in range(3)
        ]
        with patch.object(ui, "load_switch_states"):
            window = ui.MainWindow(lambda: None, lambda: None)
        self.addCleanup(app.processEvents)
        self.addCleanup(window.deleteLater)
        labels = [window.cb_camera.itemText(i) for i in range(window.cb_camera.count())]
        self.assertEqual(labels, ["USB Camera", "USB Camera (2)", "USB Camera (3)"])
        window.cb_camera.setCurrentIndex(1)
        window._refresh_cameras()
        self.assertEqual(window.cb_camera.currentIndex(), 1)

    def test_falls_back_to_generic_entries(self):
        for result in ([], OSError("AVFoundation unavailable")):
            with self.subTest(result=result):
                self.enumerate.side_effect = [result]
                self.assertEqual(
                    ui.get_available_cameras(), ([0, 1], ["Camera 0", "Camera 1"])
                )
