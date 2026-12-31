import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import modules.face_analyser as face_analyser  # noqa: E402
import modules.globals  # noqa: E402
import modules.ui as ui  # noqa: E402


class MapFacesFailedExtractionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.target = os.path.join(folder.name, "target.mp4")
        open(self.target, "wb").close()
        self.frames = os.path.join(folder.name, "temp", "target")

    def _start(self, *, extracted, keep_frames=False):
        def extract_frames(target_path):
            self.assertEqual(target_path, self.target)
            for number in range(1, 6):
                open(os.path.join(self.frames, f"{number:04d}.png"), "wb").close()
            return extracted

        window = types.SimpleNamespace(_start_cb=lambda: None)
        with patch.multiple(
            modules.globals,
            target_path=self.target,
            map_faces=True,
            keep_frames=keep_frames,
            source_target_map=[{"id": 0}],
        ), patch.object(face_analyser, "extract_frames", extract_frames), patch.object(
            face_analyser, "imread_unicode", return_value=None
        ) as read, patch.object(
            face_analyser, "get_many_faces", return_value=None
        ), patch.object(ui, "_open_mapper_dialog") as mapper, patch.object(
            ui, "update_status"
        ) as update_status:
            ui.MainWindow._on_start(window)
            self.assertEqual(modules.globals.source_target_map, [])
        mapper.assert_not_called()
        return read.call_count, [call.args[0] for call in update_status.call_args_list]

    def test_scan_stops_before_reading_frames(self):
        read, statuses = self._start(extracted=False)

        self.assertEqual(read, 0)
        self.assertEqual(
            statuses,
            [
                "Getting unique faces",
                "Extracting frames failed. See the console for the FFmpeg error.",
            ],
        )
        self.assertFalse(os.path.exists(self.frames))

    def test_keep_frames_is_respected(self):
        read, _ = self._start(extracted=False, keep_frames=True)

        self.assertEqual(read, 0)
        self.assertEqual(len(os.listdir(self.frames)), 5)

    def test_video_without_faces_is_still_reported(self):
        read, statuses = self._start(extracted=True)

        self.assertEqual(read, 5)
        self.assertEqual(statuses[-1], "No faces found in target")


if __name__ == "__main__":
    unittest.main()
