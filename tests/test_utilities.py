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
    def _run(self, orig, processed, keep_audio=True, starts=None, ffmpeg_results=None,
             output="out.mp4"):
        """Run finalize_output with probes and ffmpeg mocked.

        Returns (result, list of ffmpeg argument lists in call order).
        """
        utilities = _load_utilities_module()
        fake_modules = types.SimpleNamespace(globals=types.SimpleNamespace(keep_audio=keep_audio))
        durations = {"target.mp4": orig}
        starts = starts or {}
        results = list(ffmpeg_results or [True])
        calls = []

        def fake_run_ffmpeg(args):
            calls.append(args)
            return results.pop(0) if results else True

        with mock.patch.object(utilities, "modules", fake_modules), \
                mock.patch.object(utilities.os.path, "isfile", return_value=True), \
                mock.patch.object(utilities, "get_temp_output_path", return_value="temp.mp4"), \
                mock.patch.object(utilities, "get_video_duration",
                                  side_effect=lambda path: durations.get(path, processed)), \
                mock.patch.object(utilities, "get_stream_start_time",
                                  side_effect=lambda path, stream: starts.get(stream, 0.0)), \
                mock.patch.object(utilities, "run_ffmpeg", side_effect=fake_run_ffmpeg), \
                mock.patch.object(utilities, "move_temp") as move:
            result = utilities.finalize_output("target.mp4", output)
        self.move_temp = move
        return result, calls

    def test_half_length_output_is_rescaled_to_original_duration(self) -> None:
        ok, calls = self._run(orig=37.9, processed=18.95)
        args = calls[0]

        self.assertTrue(ok)
        self.assertEqual(args[0], "-itsscale")
        self.assertAlmostEqual(float(args[1]), 2.0, places=3)
        self.assertLess(args.index("-itsscale"), args.index("-i"))
        self.assertEqual(args[args.index("-t") + 1], "37.9")

    def test_matching_duration_is_not_rescaled(self) -> None:
        _, calls = self._run(orig=10.0, processed=10.02)

        self.assertNotIn("-itsscale", calls[0])

    def test_unknown_original_duration_skips_rescale_and_trim(self) -> None:
        _, calls = self._run(orig=0.0, processed=6.0)

        self.assertNotIn("-itsscale", calls[0])
        self.assertNotIn("-t", calls[0])

    def test_shorter_audio_never_truncates_video(self) -> None:
        _, calls = self._run(orig=20.0, processed=20.0)

        self.assertNotIn("-shortest", calls[0])
        self.assertEqual(calls[0][calls[0].index("-t") + 1], "20.0")

    def test_audio_is_copied_with_an_optional_map(self) -> None:
        ok, calls = self._run(orig=10.0, processed=10.0)

        self.assertTrue(ok)
        self.assertEqual(len(calls), 1)
        self.assertIn("1:a:0?", calls[0])
        self.assertEqual(calls[0][calls[0].index("-c:a") + 1], "copy")

    def test_uncopyable_audio_is_converted_to_aac(self) -> None:
        ok, calls = self._run(orig=4.0, processed=4.0, ffmpeg_results=[False, True])

        self.assertTrue(ok)
        self.assertEqual([a[a.index("-c:a") + 1] for a in calls], ["copy", "aac"])

    def test_webm_output_converts_audio_to_opus(self) -> None:
        _, calls = self._run(orig=4.0, processed=4.0, ffmpeg_results=[False, True], output="out.webm")

        self.assertEqual(calls[1][calls[1].index("-c:a") + 1], "libopus")

    def test_audio_failure_writes_video_and_reports_it(self) -> None:
        ok, calls = self._run(orig=4.0, processed=4.0, ffmpeg_results=[False, False, True])

        self.assertFalse(ok)
        self.assertEqual(len(calls), 3)
        self.assertNotIn("-c:a", calls[2])
        self.assertEqual(calls[2].count("-i"), 1)

    def test_audio_is_skipped_when_not_kept(self) -> None:
        ok, calls = self._run(orig=10.0, processed=10.0, keep_audio=False)

        self.assertTrue(ok)
        self.assertNotIn("1:a:0?", calls[0])
        self.assertEqual(calls[0].count("-i"), 1)

    def test_late_video_start_is_preserved(self) -> None:
        _, calls = self._run(orig=4.0, processed=4.0, starts={"v": 1.0, "a": 0.0})
        args = calls[0]

        video_input = args.index("temp.mp4")
        self.assertEqual(args[video_input - 3:video_input], ["-itsoffset", "1.0", "-i"])
        self.assertEqual(args[args.index("-t") + 1], "5.0")

    def test_late_video_start_survives_speed_correction(self) -> None:
        _, calls = self._run(orig=4.0, processed=2.0, starts={"v": 1.0, "a": 0.0})
        args = calls[0]

        offset = float(args[args.index("-itsoffset") + 1])
        scale = float(args[args.index("-itsscale") + 1])
        self.assertAlmostEqual(offset * scale, 1.0)

    def test_late_audio_start_is_preserved(self) -> None:
        _, calls = self._run(orig=4.0, processed=4.0, starts={"v": 0.0, "a": 0.5})
        args = calls[0]

        audio_input = args.index("target.mp4")
        self.assertEqual(args[audio_input - 3:audio_input], ["-itsoffset", "0.5", "-i"])
        self.assertEqual(args[args.index("-t") + 1], "4.0")


class DurationAndRateTests(unittest.TestCase):
    def _duration(self, responses):
        utilities = _load_utilities_module()
        outputs = list(responses)
        calls = []

        def fake_check_output(command, **kwargs):
            calls.append(command)
            return outputs.pop(0) if outputs else ""

        with mock.patch.object(utilities.subprocess, "check_output", side_effect=fake_check_output):
            return utilities.get_video_duration("demo.mkv"), calls

    def test_duration_prefers_video_stream(self) -> None:
        seconds, calls = self._duration(["18.96\n"])

        self.assertEqual(seconds, 18.96)
        self.assertIn("stream=duration", calls[0])
        self.assertIn("v:0", calls[0])

    def test_duration_reads_matroska_duration_tag(self) -> None:
        seconds, _ = self._duration(["N/A\n", "00:00:04.000000000\n"])

        self.assertAlmostEqual(seconds, 4.0)

    def test_duration_falls_back_to_packet_timestamps(self) -> None:
        packets = "0.000000,0.040000\n2.000000,0.040000\n3.960000,0.040000\n"
        seconds, _ = self._duration(["N/A\n", "\n", packets])

        self.assertAlmostEqual(seconds, 4.0)

    def test_duration_never_uses_container_duration(self) -> None:
        seconds, calls = self._duration(["N/A\n", "\n", ""])

        self.assertEqual(seconds, 0.0)
        self.assertFalse(any("format=duration" in command for command in calls))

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

    def test_negative_start_time_reads_as_zero(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(utilities.subprocess, "check_output", return_value="-0.023000\n"):
            self.assertEqual(utilities.get_stream_start_time("demo.mkv", "a"), 0.0)


class ExtractFramesTests(unittest.TestCase):
    def test_leftover_frames_are_removed_before_extracting(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(utilities, "get_temp_directory_path", return_value="tmp"), \
                mock.patch.object(utilities, "get_temp_frame_paths",
                                  return_value=["tmp/0001.png", "tmp/0002.png"]), \
                mock.patch.object(utilities.os, "remove") as remove, \
                mock.patch.object(utilities, "run_ffmpeg") as run:
            utilities.extract_frames("demo.mp4", "25/1")

        self.assertEqual([c.args[0] for c in remove.call_args_list], ["tmp/0001.png", "tmp/0002.png"])
        args = run.call_args[0][0]
        self.assertIn("fps=25/1,format=rgb24", args)
        self.assertEqual(args[args.index("-vsync") + 1], "0")


if __name__ == "__main__":
    unittest.main()
