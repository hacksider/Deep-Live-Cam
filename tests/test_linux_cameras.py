"""Linux camera backend selection without a physical camera."""
import unittest
from unittest.mock import Mock, call, patch

import cv2

from modules.video_capture import VideoCapturer


class LinuxCameraTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("modules.video_capture.platform.system", return_value="Linux"))
        self.enterContext(patch.object(VideoCapturer, "_measure_fps", return_value=30.0))
        self.open = self.enterContext(patch.object(cv2, "VideoCapture"))
        self.open.return_value.get.return_value = 30
        self.capture = VideoCapturer(2)
        self.addCleanup(self.capture.release)

    def test_prefers_native_v4l2(self):
        self.assertTrue(self.capture.start())
        self.open.assert_called_once_with("/dev/video2", cv2.CAP_V4L2)

    def test_falls_back_when_v4l2_cannot_open(self):
        closed = Mock()
        closed.isOpened.return_value = False
        self.open.side_effect = [closed, self.open.return_value]
        self.assertTrue(self.capture.start())
        self.assertEqual(self.open.call_args_list, [
            call("/dev/video2", cv2.CAP_V4L2),
            call("/dev/video2"),
        ])
        closed.release.assert_called_once()
