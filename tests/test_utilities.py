from __future__ import annotations

import importlib
import sys
import types
import unittest
from unittest import mock


def _load_utilities_module():
    fake_globals = types.ModuleType("modules.globals")
    fake_globals.execution_threads = 0
    fake_globals.log_level = "error"
    fake_globals.execution_providers = []
    fake_globals.video_encoder = "libx264"
    fake_globals.video_quality = 23

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.IMREAD_COLOR = 1
    fake_cv2.imdecode = lambda *args, **kwargs: None
    fake_cv2.imencode = lambda *args, **kwargs: (True, types.SimpleNamespace(tofile=lambda *_: None))

    fake_numpy = types.ModuleType("numpy")
    fake_numpy.uint8 = int
    fake_numpy.fromfile = lambda *args, **kwargs: b""

    fake_tqdm = types.ModuleType("tqdm")
    fake_tqdm.tqdm = lambda iterable, *args, **kwargs: iterable

    with mock.patch.dict(
        sys.modules,
        {
            "modules.globals": fake_globals,
            "cv2": fake_cv2,
            "numpy": fake_numpy,
            "tqdm": fake_tqdm,
        },
        clear=False,
    ):
        sys.modules.pop("modules", None)
        sys.modules.pop("modules.utilities", None)
        return importlib.import_module("modules.utilities")


class DetectFpsTests(unittest.TestCase):
    def test_detect_fps_returns_fraction_result(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(utilities.subprocess, "check_output", return_value="30000/1001\n") as check:
            self.assertAlmostEqual(utilities.detect_fps("demo.mp4"), 30000 / 1001)

        check.assert_called_once_with(mock.ANY, encoding="utf-8")

    def test_detect_fps_falls_back_on_command_failure(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(
            utilities.subprocess,
            "check_output",
            side_effect=utilities.subprocess.CalledProcessError(1, ["ffprobe"]),
        ):
            self.assertEqual(utilities.detect_fps("demo.mp4"), 30.0)

    def test_detect_fps_falls_back_on_malformed_output(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(utilities.subprocess, "check_output", return_value="not-a-fraction"):
            self.assertEqual(utilities.detect_fps("demo.mp4"), 30.0)

    def test_detect_fps_falls_back_on_zero_denominator(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(utilities.subprocess, "check_output", return_value="30/0"):
            self.assertEqual(utilities.detect_fps("demo.mp4"), 30.0)



class FrameRateTests(unittest.TestCase):
    def test_detect_fps_reads_avg_frame_rate(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(utilities.subprocess, "check_output", return_value="25/1\n") as check:
            self.assertEqual(utilities.detect_fps("demo.mp4"), 25.0)

        self.assertIn("stream=avg_frame_rate", check.call_args[0][0])

    def test_detect_fps_ratio_returns_exact_fraction(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(utilities.subprocess, "check_output", return_value="14265000/568439\n"):
            self.assertEqual(utilities.detect_fps_ratio("demo.mp4"), "14265000/568439")

    def test_detect_fps_ratio_rejects_zero_rate(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(utilities.subprocess, "check_output", return_value="0/0\n"):
            self.assertEqual(utilities.detect_fps_ratio("demo.mp4"), "30/1")

    def test_detect_fps_ratio_falls_back_on_command_failure(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(
            utilities.subprocess,
            "check_output",
            side_effect=utilities.subprocess.CalledProcessError(1, ["ffprobe"]),
        ):
            self.assertEqual(utilities.detect_fps_ratio("demo.mp4"), "30/1")


class FinalizeOutputTests(unittest.TestCase):
    def _run(self, orig: float, processed: float, keep_audio: bool, has_audio: bool):
        utilities = _load_utilities_module()
        fake_modules = types.SimpleNamespace(globals=types.SimpleNamespace(keep_audio=keep_audio))
        durations = {"target.mp4": orig}
        with mock.patch.object(utilities, "modules", fake_modules),                 mock.patch.object(utilities.os.path, "isfile", return_value=True), \
                mock.patch.object(utilities, "get_temp_output_path", return_value="temp.mp4"), \
                mock.patch.object(utilities, "get_video_duration",
                                  side_effect=lambda path: durations.get(path, processed)), \
                mock.patch.object(utilities, "has_audio_stream", return_value=has_audio), \
                mock.patch.object(utilities, "run_ffmpeg", return_value=True) as run:
            utilities.finalize_output("target.mp4", "out.mp4")
        return run.call_args[0][0]

    def test_half_length_output_is_rescaled_to_original_duration(self) -> None:
        args = self._run(orig=37.9, processed=18.95, keep_audio=True, has_audio=True)

        self.assertEqual(args[0], "-itsscale")
        self.assertAlmostEqual(float(args[1]), 2.0, places=3)
        self.assertLess(args.index("-itsscale"), args.index("-i"))
        self.assertEqual(args[args.index("-t") + 1], "37.9")

    def test_shorter_audio_never_truncates_video(self) -> None:
        args = self._run(orig=20.0, processed=20.0, keep_audio=True, has_audio=True)

        self.assertNotIn("-shortest", args)
        self.assertEqual(args[args.index("-t") + 1], "20.0")

    def test_matching_duration_is_not_rescaled(self) -> None:
        args = self._run(orig=10.0, processed=10.02, keep_audio=True, has_audio=True)

        self.assertNotIn("-itsscale", args)
        self.assertIn("1:a:0", args)

    def test_audio_is_skipped_when_not_kept(self) -> None:
        args = self._run(orig=10.0, processed=10.0, keep_audio=False, has_audio=True)

        self.assertNotIn("1:a:0", args)
        self.assertEqual(args.count("-i"), 1)


class DurationAndRateTests(unittest.TestCase):
    def test_duration_prefers_video_stream(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(utilities.subprocess, "check_output", return_value="18.96\n") as check:
            self.assertEqual(utilities.get_video_duration("demo.mp4"), 18.96)

        command = check.call_args_list[0][0][0]
        self.assertIn("stream=duration", command)
        self.assertIn("v:0", command)

    def test_duration_falls_back_to_container(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(utilities.subprocess, "check_output", side_effect=["N/A\n", "37.9\n"]):
            self.assertEqual(utilities.get_video_duration("demo.mkv"), 37.9)

    def test_processing_rate_is_30_when_fps_not_kept(self) -> None:
        utilities = _load_utilities_module()
        fake_modules = types.SimpleNamespace(globals=types.SimpleNamespace(keep_fps=False))

        with mock.patch.object(utilities, "modules", fake_modules), \
                mock.patch.object(utilities, "detect_fps_ratio") as probe:
            self.assertEqual(utilities.get_processing_fps_ratio("demo.mp4"), "30/1")
        probe.assert_not_called()

    def test_processing_rate_is_source_rate_when_fps_kept(self) -> None:
        utilities = _load_utilities_module()
        fake_modules = types.SimpleNamespace(globals=types.SimpleNamespace(keep_fps=True))

        with mock.patch.object(utilities, "modules", fake_modules), \
                mock.patch.object(utilities, "detect_fps_ratio", return_value="25/1"):
            self.assertEqual(utilities.get_processing_fps_ratio("demo.mp4"), "25/1")


if __name__ == "__main__":
    unittest.main()
