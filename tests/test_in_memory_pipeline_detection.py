"""Tests for the face-detection pipelining in the in-memory video pipeline.

_run_pipe_pipeline is driven with fake FFmpeg pipes, a stub detector and stub
frame processors, so no model or ffmpeg binary is needed.
"""

import importlib
import io
import sys
import threading
import time
import types
import unittest
from concurrent.futures import Future
from unittest import mock

import numpy as np

WIDTH, HEIGHT = 2, 2
FRAME_SIZE = WIDTH * HEIGHT * 3
CORE_NAME = "modules.processors.frame.core"
TIMEOUT_S = 2.0


class _NoFace:
    def __bool__(self):
        return False


NO_FACE = _NoFace()


class _Detector:
    """Stub for get_one_face.

    Each call returns a new opaque object that cannot be rebuilt from the
    frame, so a processor can only hold it if the pipeline passed on exactly
    what the detector returned.  Frames listed in ``no_face`` return None.
    """

    def __init__(self, no_face=(), delay=0.0):
        self.no_face = set(no_face)
        self.delay = delay
        self.calls = []  # (frame value, detection) in call order
        self.running = 0
        self.lock = threading.Lock()

    def __call__(self, frame):
        with self.lock:
            self.running += 1
        try:
            value = int(frame[0, 0, 0])
            if self.delay:
                time.sleep(self.delay)
            detection = None if value in self.no_face else object()
            self.calls.append((value, detection))
            return detection
        finally:
            with self.lock:
                self.running -= 1


class _Swapper:
    """Stub processor that accepts a pre-detected target face."""

    def __init__(self, reader_position=None, fail_on=None):
        self.calls = []  # (frame value, target_face, reader bytes consumed)
        self.reader_position = reader_position
        self.fail_on = fail_on

    def process_frame(self, source_face, frame, target_face=None):
        value = int(frame[0, 0, 0])
        position = self.reader_position() if self.reader_position else None
        self.calls.append((value, target_face, position))
        if value == self.fail_on:
            raise RuntimeError("processor failed")
        frame[:] = value + 100  # paste-back modifies the frame in place
        return frame


class _Enhancer:
    """Stub processor whose process_frame takes no target face."""

    def __init__(self):
        self.calls = []

    def process_frame(self, source_face, frame):
        self.calls.append(int(frame[0, 0, 0]))
        return frame


class _BrokenSwapper:
    """Stub processor that takes a target face and has a TypeError bug."""

    def __init__(self):
        self.calls = []

    def process_frame(self, source_face, frame, target_face=None):
        self.calls.append((int(frame[0, 0, 0]), target_face))
        raise TypeError("bug inside the processor")


class _OverlapDetector(_Detector):
    """Detector that, for frames after the first, signals when it starts and
    then holds until the processor has looked at it (or a timeout)."""

    def __init__(self):
        super().__init__()
        self.started = {v: threading.Event() for v in (2, 3, 4)}
        self.release = {v: threading.Event() for v in (2, 3, 4)}
        self.holding = set()

    def __call__(self, frame):
        value = int(frame[0, 0, 0])
        if value in self.started:
            self.holding.add(value)
            self.started[value].set()
            self.release[value].wait(TIMEOUT_S)
            self.holding.discard(value)
        return super().__call__(frame)


class _OverlapSwapper(_Swapper):
    """Records, for frame N, whether detection of frame N+1 was running
    while frame N was being processed."""

    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.overlapped = []

    def process_frame(self, source_face, frame, target_face=None):
        value = int(frame[0, 0, 0])
        following = value + 1
        if following in self.detector.started:
            started = self.detector.started[following].wait(TIMEOUT_S)
            # Still in progress, not merely started and already finished.
            self.overlapped.append(started and following in self.detector.holding)
            self.detector.release[following].set()
        return super().process_frame(source_face, frame, target_face)


class _SlowSecondFrameDetector(_Detector):
    """Detector that signals when it starts on frame 2, then takes a while."""

    def __init__(self):
        super().__init__()
        self.started_frame_2 = threading.Event()

    def __call__(self, frame):
        if int(frame[0, 0, 0]) == 2:
            self.started_frame_2.set()
            time.sleep(0.1)
        return super().__call__(frame)


class _FailAfterDetectionStarts(_Swapper):
    """Fails on frame 1, but only once detection of frame 2 is running."""

    def __init__(self, detector):
        super().__init__(fail_on=1)
        self.detector = detector
        self.detection_was_running = None

    def process_frame(self, source_face, frame, target_face=None):
        if int(frame[0, 0, 0]) == 1:
            self.detection_was_running = self.detector.started_frame_2.wait(TIMEOUT_S)
        return super().process_frame(source_face, frame, target_face)


class _ControlledExecutor:
    """Stand-in for ThreadPoolExecutor that runs the first submission at once
    and keeps every later one queued, so a test controls exactly which
    detection is still pending when the pipeline fails."""

    instances = []

    def __init__(self, max_workers=None):
        self.queued = []
        self.shutdown_calls = []
        self.submitted = 0
        _ControlledExecutor.instances.append(self)

    def submit(self, fn, *args):
        future = Future()
        self.submitted += 1
        if self.submitted == 1:
            future.set_result(fn(*args))
        else:
            self.queued.append(future)
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        self.shutdown_calls.append({"wait": wait, "cancel_futures": cancel_futures})
        if cancel_futures:
            for future in self.queued:
                future.cancel()


class _Popen:
    instances = []

    def __init__(self, cmd, stdin=None, stdout=None, stderr=None):
        self.returncode = 0
        self.stderr = io.BytesIO()
        self.stdin = io.BytesIO()
        self.stdin.close = lambda: None
        self.stdout = io.BytesIO(
            b"".join(bytes([value]) * FRAME_SIZE for value in (1, 2, 3, 4))
        )
        _Popen.instances.append(self)

    def wait(self):
        return 0

    def kill(self):
        pass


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


def _load_frame_core(detector):
    """Import a private copy of the frame core against the stubs.

    Neither sys.modules nor the parent package keeps the stubbed copy, so any
    later import of the frame core in the same process gets the real module
    and the real face detector.
    """
    import modules.processors.frame as frame_package

    fake_tqdm = types.ModuleType("tqdm")
    fake_tqdm.tqdm = _Bar
    stubs = {
        "numpy": np,
        "tqdm": fake_tqdm,
        "modules.face_analyser": types.SimpleNamespace(
            get_one_face=detector, NO_FACE=NO_FACE
        ),
    }
    missing = object()
    previous_attr = getattr(frame_package, "core", missing)
    with mock.patch.dict(sys.modules, stubs):
        sys.modules.pop(CORE_NAME, None)
        try:
            module = importlib.import_module(CORE_NAME)
        finally:
            if previous_attr is missing:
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
        self.core = None

    def _run(self, processors, detector=None, many_faces=False):
        detector = detector or _Detector()
        self.core = _load_frame_core(detector)
        with mock.patch.object(self.core.modules.globals, "many_faces", many_faces), \
                mock.patch.object(self.core.subprocess, "Popen", _Popen), \
                mock.patch.object(self.core.os.path, "isfile", return_value=True):
            ok = self.core._run_pipe_pipeline(
                "target.mp4", "out.mp4", 30.0, "source-face", processors,
                WIDTH, HEIGHT, FRAME_SIZE, 4, "libx264", [],
            )
        return ok, detector

    @staticmethod
    def _reader_position():
        return lambda: _Popen.instances[0].stdout.tell()

    def test_each_frame_uses_its_own_detection(self):
        swapper = _Swapper()
        ok, detector = self._run([swapper])

        self.assertTrue(ok)
        # Each frame is detected exactly once, in order ...
        self.assertEqual([value for value, _ in detector.calls], [1, 2, 3, 4])
        # ... and swapped with the very object the detector returned for it.
        self.assertEqual([call[0] for call in swapper.calls], [1, 2, 3, 4])
        for (frame_value, target_face, _), (detected_value, detection) in zip(
            swapper.calls, detector.calls
        ):
            self.assertEqual(frame_value, detected_value)
            self.assertIs(target_face, detection)

    def test_frame_without_face_gets_no_face_not_none(self):
        swapper = _Swapper()
        ok, detector = self._run([swapper], _Detector(no_face={2, 4}))

        self.assertTrue(ok)
        self.assertEqual([value for value, _ in detector.calls], [1, 2, 3, 4])
        targets = {value: target for value, target, _ in swapper.calls}
        # A completed detection that found nothing is passed as NO_FACE, so
        # the swapper knows not to run detection on that frame again.
        self.assertIs(targets[2], NO_FACE)
        self.assertIs(targets[4], NO_FACE)
        self.assertIs(targets[1], detector.calls[0][1])
        self.assertIs(targets[3], detector.calls[2][1])

    def test_every_frame_is_written_in_order(self):
        self._run([_Swapper()])

        writer = _Popen.instances[1]
        expected = b"".join(
            bytes([value + 100]) * FRAME_SIZE for value in (1, 2, 3, 4)
        )
        self.assertEqual(writer.stdin.getvalue(), expected)

    def test_reads_one_frame_ahead_when_detection_is_pipelined(self):
        swapper = _Swapper(reader_position=self._reader_position())
        self._run([swapper])

        positions = [position for _, _, position in swapper.calls]
        # Frame N+1 is already read (and being detected) while frame N is
        # processed; the last frame has nothing after it.
        self.assertEqual(positions, [2 * FRAME_SIZE, 3 * FRAME_SIZE,
                                     4 * FRAME_SIZE, 4 * FRAME_SIZE])

    def test_next_frame_is_detected_while_current_frame_is_processed(self):
        detector = _OverlapDetector()
        swapper = _OverlapSwapper(detector)
        ok, _ = self._run([swapper], detector)

        self.assertTrue(ok)
        # For frames 1-3, detection of the following frame had started (and
        # was held running) while the frame was in the processor.  A loop
        # that detects the next frame before or after processing, instead of
        # concurrently, records False here.
        self.assertEqual(swapper.overlapped, [True, True, True])
        self.assertEqual([value for value, _ in detector.calls], [1, 2, 3, 4])

    def test_many_faces_reads_one_frame_at_a_time(self):
        swapper = _Swapper(reader_position=self._reader_position())
        ok, detector = self._run([swapper], many_faces=True)

        self.assertTrue(ok)
        # No read-ahead: only the frame being processed is held in memory.
        self.assertEqual([position for _, _, position in swapper.calls],
                         [1 * FRAME_SIZE, 2 * FRAME_SIZE,
                          3 * FRAME_SIZE, 4 * FRAME_SIZE])
        # The processors detect faces themselves in many-faces mode.
        self.assertEqual([target for _, target, _ in swapper.calls],
                         [None, None, None, None])
        self.assertEqual(detector.calls, [])

    def test_processor_without_target_face_is_called_without_it(self):
        enhancer = _Enhancer()
        ok, _ = self._run([_Swapper(), enhancer])

        self.assertTrue(ok)
        # Called once per frame, after the swapper changed the frame.
        self.assertEqual(enhancer.calls, [101, 102, 103, 104])

    def test_type_error_inside_processor_is_not_retried(self):
        swapper = _BrokenSwapper()
        ok, detector = self._run([swapper])

        self.assertFalse(ok)
        # The bug surfaces as a failed run.  The frame is not processed a
        # second time without its detected face.
        self.assertEqual(swapper.calls, [(1, detector.calls[0][1])])

    def test_failure_waits_for_the_running_detection(self):
        detector = _SlowSecondFrameDetector()
        swapper = _FailAfterDetectionStarts(detector)
        ok, _ = self._run([swapper], detector)

        self.assertFalse(ok)
        # Frame 1 failed only after detection of frame 2 had started, so a
        # detection really was in flight at the failure ...
        self.assertTrue(swapper.detection_was_running)
        # ... and it has completed by the time the pipeline returns, so the
        # caller's disk fallback never shares the face analyser with it.
        self.assertEqual(detector.running, 0)
        self.assertEqual([value for value, _ in detector.calls], [1, 2])

    def test_failure_cancels_the_queued_detection(self):
        detector = _Detector()
        _ControlledExecutor.instances = []
        self.core = None
        with mock.patch("concurrent.futures.ThreadPoolExecutor", _ControlledExecutor):
            core = _load_frame_core(detector)
        self.assertIs(core.ThreadPoolExecutor, _ControlledExecutor)
        self.core = core
        with mock.patch.object(core.modules.globals, "many_faces", False), \
                mock.patch.object(core.subprocess, "Popen", _Popen), \
                mock.patch.object(core.os.path, "isfile", return_value=True):
            ok = core._run_pipe_pipeline(
                "target.mp4", "out.mp4", 30.0, "source-face",
                [_Swapper(fail_on=1)], WIDTH, HEIGHT, FRAME_SIZE, 4,
                "libx264", [],
            )

        self.assertFalse(ok)
        executor = _ControlledExecutor.instances[-1]
        # Detection of frame 2 was still queued when frame 1 failed: it is
        # cancelled, never run, and shutdown waits for anything running.
        self.assertEqual(len(executor.queued), 1)
        self.assertTrue(executor.queued[0].cancelled())
        self.assertEqual(executor.shutdown_calls, [{"wait": True, "cancel_futures": True}])
        self.assertEqual([value for value, _ in detector.calls], [1])

    def test_stubbed_core_is_not_left_behind(self):
        import modules.processors.frame as frame_package

        self._run([_Swapper()])

        self.assertIsNot(sys.modules.get(CORE_NAME), self.core)
        self.assertIsNot(getattr(frame_package, "core", None), self.core)


if __name__ == "__main__":
    unittest.main()
