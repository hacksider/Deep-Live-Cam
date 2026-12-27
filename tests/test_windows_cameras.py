"""Windows camera discovery and capture, without touching a real camera."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2

from modules.video_capture import VideoCapturer, WindowsCamera, get_windows_cameras


def device(index, name, path=""):
    return SimpleNamespace(index=index, name=name, path=path)


def stream(opened=True, readable=True):
    cap = Mock()
    cap.isOpened.return_value = opened
    cap.read.return_value = (readable, object() if readable else None)
    cap.get.return_value = 30
    return cap


class WindowsCameraTest(unittest.TestCase):
    def setUp(self):
        self.enumerate = self.enterContext(patch("cv2_enumerate_cameras.enumerate_cameras"))
        self.enterContext(patch("modules.video_capture.platform.system", return_value="Windows"))
        self.enterContext(patch.object(VideoCapturer, "_measure_fps", return_value=30.0))
        self.open = self.enterContext(patch.object(cv2, "VideoCapture"))

    def test_directshow_error_does_not_block_msmf_or_repeat_on_start(self):
        self.enumerate.side_effect = [
            OSError(-1072886842, None), [device(2, "Webcam")],
        ]
        with self.assertWarnsRegex(UserWarning, "-1072886842"):
            indices, names = get_windows_cameras()
        self.assertEqual(names, ["Webcam"])
        self.open.assert_not_called()

        cap = self.open.return_value = stream()
        capture = VideoCapturer(indices[0])
        self.assertTrue(capture.start())
        self.assertEqual(self.open.call_args.args[:2], (2, cv2.CAP_MSMF))
        self.assertEqual(self.enumerate.call_args_list, [call(cv2.CAP_DSHOW), call(cv2.CAP_MSMF)])
        capture.release()
        cap.release.assert_called_once()

    def test_matched_device_uses_its_own_index_after_directshow_failure(self):
        self.enumerate.side_effect = [
            [device(0, "USB", "usb#a#{65e8773d-8f56-11d0-a3b9-00a0c9223196}"),
             device(1, "USB", "usb#b"), device(2, "OBS Virtual Camera")],
            [device(0, "USB", "usb#b"),
             device(1, "USB", "USB#A#{e5323777-f976-4f5b-9b55-b94699c46e44}"),
             device(2, "Iriun")],
        ]
        indices, names = get_windows_cameras()
        self.assertEqual(names, ["USB", "USB", "OBS Virtual Camera", "Iriun"])
        self.assertEqual(indices, [WindowsCamera(0, 1), WindowsCamera(1, 0),
                                   WindowsCamera(2, None), WindowsCamera(None, 2)])
        closed, unreadable = stream(opened=False), stream(readable=False)
        self.open.side_effect = [closed, unreadable, stream()]
        capture = VideoCapturer(indices[0])
        self.addCleanup(capture.release)
        self.assertTrue(capture.start())
        self.assertEqual([c.args[:2] for c in self.open.call_args_list],
                         [(0, cv2.CAP_DSHOW), (0, cv2.CAP_DSHOW), (1, cv2.CAP_MSMF)])
        closed.release.assert_called_once()
        unreadable.release.assert_called_once()

    def test_virtual_camera_can_reject_requested_format(self):
        self.enumerate.side_effect = [[device(3, "OBS Virtual Camera")], []]
        indices, _ = get_windows_cameras()
        self.open.side_effect = [cv2.error("unsupported format"), stream()]
        capture = VideoCapturer(indices[0])
        self.addCleanup(capture.release)
        self.assertTrue(capture.start())
        self.assertEqual(self.open.call_args, call(3, cv2.CAP_DSHOW))

    def test_slow_first_frame_does_not_discard_the_requested_format(self):
        cap = self.open.return_value = stream()
        cap.read.side_effect = [(False, None), (True, object())]
        capture = VideoCapturer(WindowsCamera(dshow_index=0))
        self.addCleanup(capture.release)
        self.assertTrue(capture.start())
        self.open.assert_called_once()
        self.assertEqual(len(self.open.call_args.args), 3)

    def test_no_devices_does_not_trigger_camera_access(self):
        self.enumerate.return_value = []
        self.assertEqual(get_windows_cameras(), ([], ["No cameras found"]))
        self.open.assert_not_called()

    def test_disconnected_camera_does_not_open_an_unrelated_device(self):
        self.open.side_effect = [stream(opened=False), stream(opened=False)]
        capture = VideoCapturer(WindowsCamera(dshow_index=1))
        self.assertFalse(capture.start())
        self.assertEqual(self.open.call_count, 2)
        self.assertFalse(capture.is_running)
