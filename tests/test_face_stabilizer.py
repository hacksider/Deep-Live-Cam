"""Tests for the smoothing of the live target face."""
import os
import queue
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import modules.globals  # noqa: E402
import modules.ui as ui  # noqa: E402
from modules.face_stabilizer import FaceStabilizer  # noqa: E402

FACE = np.array([[0, 0], [80, 0], [40, 45], [10, 90], [70, 90]], dtype=np.float32) + 200
FPS = 30.0


def _run(positions, stabilizer=None):
    stabilizer = stabilizer or FaceStabilizer()
    out = []
    for i, kps in enumerate(positions):
        face = SimpleNamespace(kps=kps.astype(np.float32))
        stabilizer.update(face, 1.0 + i / FPS)
        out.append(face.kps)
    return np.array(out)


class FaceStabilizerTest(unittest.TestCase):
    def test_still_face_trembles_much_less(self):
        rng = np.random.default_rng(0)
        raw = np.array([FACE + rng.normal(0, 0.6, FACE.shape) for _ in range(120)])
        out = _run(raw)
        step = lambda x: np.abs(np.diff(x[20:], axis=0)).mean()  # noqa: E731
        self.assertLess(step(out), 0.35 * step(raw))
        self.assertLess(np.abs(out[-1] - FACE).max(), 1.0)

    def test_moving_face_is_not_left_behind(self):
        # 5 face widths (inter-ocular distances) per second.
        raw = np.array([FACE + [i * 400 / FPS, 0] for i in range(60)])
        lag = np.abs(_run(raw)[-1] - raw[-1]).max()
        self.assertLess(lag, 0.06 * 80)

    def test_other_face_and_long_gap_start_over(self):
        stabilizer = FaceStabilizer()
        _run([FACE] * 10, stabilizer)
        for kps, now in ((FACE + 300, 1.4), (FACE + 310, 5.0)):
            face = SimpleNamespace(kps=kps)
            stabilizer.update(face, now)
            np.testing.assert_array_equal(face.kps, kps)

    def test_nearby_face_of_another_size_starts_over(self):
        stabilizer = FaceStabilizer()
        _run([FACE] * 10, stabilizer)
        center = FACE.mean(axis=0)
        other = ((FACE - center) * 0.6 + center).astype(np.float32)  # same place
        face = SimpleNamespace(kps=other.copy())
        stabilizer.update(face, 1.0 + 10 / FPS)
        np.testing.assert_array_equal(face.kps, other)

    def test_invalid_keypoints_do_not_spoil_later_frames(self):
        stabilizer = FaceStabilizer()
        _run([FACE] * 5, stabilizer)
        bad = FACE.copy()
        bad[2, 0] = np.nan
        stabilizer.update(SimpleNamespace(kps=bad), 1.0 + 5 / FPS)
        face = SimpleNamespace(kps=FACE + 3)
        stabilizer.update(face, 1.0 + 6 / FPS)
        np.testing.assert_array_equal(face.kps, FACE + 3)

    def test_repeated_timestamp_is_harmless(self):
        stabilizer = FaceStabilizer()
        for _ in range(3):
            face = SimpleNamespace(kps=FACE.copy())
            stabilizer.update(face, 1.0)
            self.assertTrue(np.isfinite(face.kps).all())


class LiveWorkerTest(unittest.TestCase):
    map_faces = False

    def _detections_for_six_frames(self, stabilize):
        calls = []
        for name, value in (("live_stabilize", stabilize), ("map_faces", self.map_faces),
                            ("many_faces", False), ("source_path", None)):
            self.addCleanup(setattr, modules.globals, name, getattr(modules.globals, name))
            setattr(modules.globals, name, value)

        def detect(_frame):
            calls.append(1)
            return SimpleNamespace(kps=FACE.copy())

        capture_q, processed_q, stop = queue.Queue(), queue.Queue(), threading.Event()
        for _ in range(6):
            capture_q.put(np.zeros((16, 16, 3), dtype=np.uint8))
        with patch.object(ui, "detect_one_face_fast", detect), \
             patch.object(ui, "masking_needs_landmarks", lambda: False), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []):
            worker = ui._ProcessingWorker(capture_q, processed_q, stop, FPS)
            worker.start()
            deadline = time.monotonic() + 5
            while processed_q.qsize() < 6 and time.monotonic() < deadline:
                time.sleep(0.005)
            stop.set()
            self.assertTrue(worker.wait(5000))
        self.assertEqual(processed_q.qsize(), 6)
        return len(calls)

    def test_leaving_stabilize_forgets_the_old_motion(self):
        resets = []

        class Spy(FaceStabilizer):
            def reset(self):
                resets.append(1)
                super().reset()

        with patch.object(ui, "FaceStabilizer", Spy):
            self._detections_for_six_frames(True)
            while_on = len(resets)
            self._detections_for_six_frames(False)
            while_off = len(resets) - while_on
            with patch.object(self, "map_faces", True):
                self._detections_for_six_frames(True)
        self.assertLessEqual(while_on, 1)  # __init__ may call it
        self.assertGreaterEqual(while_off, 6)
        self.assertGreaterEqual(len(resets) - while_on - while_off, 6)

    def test_on_detects_every_frame_and_off_keeps_the_interval(self):
        self.assertEqual(self._detections_for_six_frames(True), 6)
        self.assertEqual(self._detections_for_six_frames(False), 3)


if __name__ == "__main__":
    unittest.main()
