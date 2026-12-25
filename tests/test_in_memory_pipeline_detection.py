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


# (frame value, detection) for every detector call, in call order.
DETECTIONS = []


def _detect(frame):
    # Each call returns a new opaque object that cannot be rebuilt from the
    # frame, so the processor can only hold it if the pipeline passed on
    # exactly what the detector returned for that frame.
    detection = object()
    DETECTIONS.append((int(frame[0, 0, 0]), detection))
    return detection


class _Processor:
    def __init__(self):
        self.calls = []

    def process_frame(self, source_face, frame, target_face=None):
        value = int(frame[0, 0, 0])
        self.calls.append((value, target_face))
        frame[:] = value + 100  # paste-back modifies the frame in place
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


CORE_NAME = "modules.processors.frame.core"


def _load_frame_core(stubs):
    """Import a private copy of the frame core against the stubs.

    Neither sys.modules nor the parent package keeps the stubbed copy, so
    any later import of the frame core in the same process gets the real
    module and the real face detector.
    """
    import modules.processors.frame as frame_package

    _missing = object()
    previous_attr = getattr(frame_package, "core", _missing)
    with mock.patch.dict(sys.modules, stubs):
        sys.modules.pop(CORE_NAME, None)
        try:
            module = importlib.import_module(CORE_NAME)
        finally:
            if previous_attr is _missing:
                if hasattr(frame_package, "core"):
                    delattr(frame_package, "core")
            else:
                frame_package.core = previous_attr
    # patch.dict has now put sys.modules back as it was, which drops the
    # stubbed copy (or restores the real module if it was already loaded).
    return module


class InMemoryPipelineDetectionTests(unittest.TestCase):
    def setUp(self):
        _Popen.instances = []
        DETECTIONS.clear()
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
        # Each frame is detected exactly once, in order ...
        self.assertEqual([value for value, _ in DETECTIONS], [1, 2, 3, 4])
        # ... and each frame is swapped with the very object the detector
        # returned for that frame.
        self.assertEqual([value for value, _ in calls], [1, 2, 3, 4])
        for (frame_value, target_face), (detected_value, detection) in zip(
            calls, DETECTIONS
        ):
            self.assertEqual(frame_value, detected_value)
            self.assertIs(target_face, detection)

    def test_every_frame_is_written_in_order(self):
        self._run(many_faces=False)

        writer = _Popen.instances[1]
        expected = b"".join(
            bytes([value + 100]) * FRAME_SIZE for value in (1, 2, 3, 4)
        )
        self.assertEqual(writer.stdin.getvalue(), expected)

    def test_stubbed_core_is_not_left_behind(self):
        import modules.processors.frame as frame_package

        self.assertIsNot(sys.modules.get(CORE_NAME), self.core)
        self.assertIsNot(getattr(frame_package, "core", None), self.core)

    def test_many_faces_passes_no_target_face(self):
        ok, calls = self._run(many_faces=True)

        self.assertTrue(ok)
        self.assertEqual(calls, [(1, None), (2, None), (3, None), (4, None)])
        self.assertEqual(DETECTIONS, [])


if __name__ == "__main__":
    unittest.main()
