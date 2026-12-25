"""The in-memory video pipeline must swap each frame with the face detected
in that same frame, not the face detected in the frame before it."""

import importlib
import io
import sys
import types
import unittest
from unittest import mock

import numpy as np

WIDTH, HEIGHT = 2, 2
FRAME_SIZE = WIDTH * HEIGHT * 3


def _detect(frame):
    # The "face" found in a frame is the frame's fill value, so the test
    # can tell which frame a detection came from.
    return int(frame[0, 0, 0])


class _Processor:
    def __init__(self):
        self.calls = []

    def process_frame(self, source_face, frame, target_face=None):
        self.calls.append((int(frame[0, 0, 0]), target_face))
        frame[:] = 255  # paste-back modifies the frame in place
        return frame


class _Popen:
    instances = []

    def __init__(self, cmd, stdin=None, stdout=None, stderr=None):
        self.returncode = 0
        self.stderr = io.BytesIO()
        self.stdin = io.BytesIO()
        self.stdin.close = lambda: None
        frames = b"".join(bytes([value]) * FRAME_SIZE for value in (1, 2, 3, 4))
        self.stdout = io.BytesIO(frames)
        _Popen.instances.append(self)

    def wait(self):
        return 0

    def kill(self):
        pass


def _load_frame_core(stubs):
    with mock.patch.dict(sys.modules, stubs):
        sys.modules.pop("modules.processors.frame.core", None)
        module = importlib.import_module("modules.processors.frame.core")
    return module


class InMemoryPipelineDetectionTests(unittest.TestCase):
    def setUp(self):
        _Popen.instances = []
        fake_tqdm = types.ModuleType("tqdm")

        class _Bar:
            def __init__(self, *_args, **_kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def set_postfix(self, *_args, **_kwargs):
                pass

            def update(self, *_args, **_kwargs):
                pass

        fake_tqdm.tqdm = _Bar
        self.stubs = {
            "numpy": np,
            "tqdm": fake_tqdm,
            "modules.face_analyser": types.SimpleNamespace(get_one_face=_detect),
        }
        self.core = _load_frame_core(self.stubs)

    def _run(self, many_faces):
        processor = _Processor()
        with mock.patch.object(self.core.modules.globals, "many_faces", many_faces), \
                mock.patch.object(self.core.subprocess, "Popen", _Popen), \
                mock.patch.object(self.core.os.path, "isfile", return_value=True):
            ok = self.core._run_pipe_pipeline(
                "target.mp4", "out.mp4", 30.0, "source-face", [processor],
                WIDTH, HEIGHT, FRAME_SIZE, 4, "libx264", [],
            )
        return ok, processor.calls

    def test_each_frame_uses_its_own_detection(self):
        ok, calls = self._run(many_faces=False)

        self.assertTrue(ok)
        self.assertEqual(calls, [(1, 1), (2, 2), (3, 3), (4, 4)])

    def test_every_frame_is_written(self):
        self._run(many_faces=False)

        writer = _Popen.instances[1]
        self.assertEqual(len(writer.stdin.getvalue()), 4 * FRAME_SIZE)

    def test_many_faces_passes_no_target_face(self):
        ok, calls = self._run(many_faces=True)

        self.assertTrue(ok)
        self.assertEqual(calls, [(1, None), (2, None), (3, None), (4, None)])


if __name__ == "__main__":
    unittest.main()
