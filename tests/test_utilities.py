from __future__ import annotations

import importlib
import sys
import tempfile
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

    fake_model_downloader = types.ModuleType("modules.model_downloader")
    fake_model_downloader._ssl_context = lambda: None

    fake_tqdm = types.ModuleType("tqdm")
    fake_tqdm.tqdm = lambda iterable, *args, **kwargs: iterable

    with mock.patch.dict(
        sys.modules,
        {
            "modules.globals": fake_globals,
            "modules.model_downloader": fake_model_downloader,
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


class NormalizeOutputPathTests(unittest.TestCase):
    def test_missing_output_defaults_next_to_target(self) -> None:
        utilities = _load_utilities_module()

        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(
                utilities.normalize_output_path(
                    "faces/source.jpg", utilities.os.path.join(directory, "target.mp4"), None
                ),
                utilities.os.path.join(directory, "source-target.mp4"),
            )

    def test_missing_output_without_source_does_not_overwrite_target(self) -> None:
        utilities = _load_utilities_module()

        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(
                utilities.normalize_output_path(
                    None, utilities.os.path.join(directory, "target.mp4"), None
                ),
                utilities.os.path.join(directory, "target-enhanced.mp4"),
            )

    def test_missing_output_does_not_overwrite_existing_file(self) -> None:
        utilities = _load_utilities_module()

        with tempfile.TemporaryDirectory() as directory:
            target = utilities.os.path.join(directory, "target.mp4")
            taken = utilities.os.path.join(directory, "source-target.mp4")
            with open(taken, "wb") as handle:
                handle.write(b"existing")

            output = utilities.normalize_output_path("source.jpg", target, None)

            self.assertEqual(output, utilities.os.path.join(directory, "source-target-1.mp4"))
            with open(taken, "rb") as handle:
                self.assertEqual(handle.read(), b"existing")

    def test_missing_output_reserves_name_for_concurrent_runs(self) -> None:
        utilities = _load_utilities_module()

        with tempfile.TemporaryDirectory() as directory:
            target = utilities.os.path.join(directory, "target.mp4")

            first = utilities.normalize_output_path("source.jpg", target, None)
            second = utilities.normalize_output_path("source.jpg", target, None)

            self.assertEqual(first, utilities.os.path.join(directory, "source-target.mp4"))
            self.assertEqual(second, utilities.os.path.join(directory, "source-target-1.mp4"))
            self.assertTrue(utilities.os.path.isfile(first))

    def test_missing_output_skips_existing_directory(self) -> None:
        utilities = _load_utilities_module()

        with tempfile.TemporaryDirectory() as directory:
            target = utilities.os.path.join(directory, "target.png")
            taken = utilities.os.path.join(directory, "source-target.png")
            utilities.os.mkdir(taken)

            output = utilities.normalize_output_path("source.jpg", target, None)

            self.assertEqual(output, utilities.os.path.join(directory, "source-target-1.png"))
            self.assertTrue(utilities.os.path.isfile(output))

    def test_missing_output_stops_when_name_cannot_be_reserved(self) -> None:
        utilities = _load_utilities_module()

        with tempfile.TemporaryDirectory() as directory:
            target = utilities.os.path.join(directory, "missing", "target.png")

            with self.assertRaises(OSError):
                utilities.normalize_output_path("source.jpg", target, None)

    def test_discard_empty_file_removes_only_unwritten_reservation(self) -> None:
        utilities = _load_utilities_module()

        with tempfile.TemporaryDirectory() as directory:
            empty = utilities.os.path.join(directory, "empty.png")
            written = utilities.os.path.join(directory, "written.png")
            open(empty, "wb").close()
            with open(written, "wb") as handle:
                handle.write(b"image")

            utilities.discard_empty_file(empty)
            utilities.discard_empty_file(written)
            utilities.discard_empty_file(None)

            self.assertFalse(utilities.os.path.exists(empty))
            self.assertTrue(utilities.os.path.isfile(written))

    def test_move_temp_replaces_reserved_output_without_removing_it_first(self) -> None:
        utilities = _load_utilities_module()

        with tempfile.TemporaryDirectory() as directory:
            target = utilities.os.path.join(directory, "target.mp4")
            output = utilities.normalize_output_path("source.jpg", target, None)
            temp_output = utilities.get_temp_output_path(target)
            utilities.os.makedirs(utilities.os.path.dirname(temp_output), exist_ok=True)
            with open(temp_output, "wb") as handle:
                handle.write(b"video")

            with mock.patch.object(utilities.os, "remove") as remove:
                utilities.move_temp(target, output)

            remove.assert_not_called()
            with open(output, "rb") as handle:
                self.assertEqual(handle.read(), b"video")
            self.assertFalse(utilities.os.path.exists(temp_output))

    def test_output_directory_gets_generated_name(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(utilities.os.path, "isdir", return_value=True):
            self.assertEqual(
                utilities.normalize_output_path("source.jpg", "target.mp4", "out"),
                utilities.os.path.join("out", "source-target.mp4"),
            )

    def test_output_file_is_kept(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(utilities.os.path, "isdir", return_value=False):
            self.assertEqual(
                utilities.normalize_output_path("source.jpg", "target.mp4", "result.mp4"),
                "result.mp4",
            )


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
    def _run(self, orig, processed, keep_audio=True, starts=(0.0, 0.0), ffmpeg_results=None,
             output="out.mp4"):
        """Run finalize_output with probes and ffmpeg mocked.

        Returns (result, list of ffmpeg argument lists in call order).
        """
        utilities = _load_utilities_module()
        fake_modules = types.SimpleNamespace(globals=types.SimpleNamespace(keep_audio=keep_audio))
        durations = {"target.mp4": orig}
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
                mock.patch.object(utilities, "get_start_times", return_value=starts), \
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
        _, calls = self._run(orig=4.0, processed=4.0, starts=(0.0, 1.0))
        args = calls[0]

        video_input = args.index("temp.mp4")
        self.assertEqual(args[video_input - 3:video_input], ["-itsoffset", "1.0", "-i"])
        self.assertEqual(args[args.index("-t") + 1], "5.0")

    def test_late_video_start_survives_speed_correction(self) -> None:
        _, calls = self._run(orig=4.0, processed=2.0, starts=(0.0, 1.0))
        args = calls[0]

        offset = float(args[args.index("-itsoffset") + 1])
        scale = float(args[args.index("-itsscale") + 1])
        self.assertAlmostEqual(offset * scale, 1.0)

    def test_source_audio_is_never_shifted(self) -> None:
        # Audio starting 0.436 s after the video already carries that delay in
        # its own timestamps; shifting it again doubled it to 0.872 s.
        _, calls = self._run(orig=4.0, processed=4.0, starts=(0.0, 0.0))
        args = calls[0]

        self.assertNotIn("-itsoffset", args)
        self.assertEqual(args[args.index("target.mp4") - 1], "-i")
        self.assertEqual(args[args.index("-t") + 1], "4.0")

    def test_video_offset_is_measured_from_the_container_start(self) -> None:
        # Timeline starts at the audio's AAC priming (-0.023 s); video at 0.
        _, calls = self._run(orig=4.0, processed=4.0, starts=(-0.023, 0.0))
        args = calls[0]

        self.assertAlmostEqual(float(args[args.index("-itsoffset") + 1]), 0.023)
        self.assertEqual(args.index("-itsoffset") + 3, args.index("temp.mp4"))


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

    def test_duration_uses_packet_span_not_matroska_tag(self) -> None:
        # Video from 1.064 s to 5.064 s: the DURATION tag says 5.064 (its end
        # time), the packet span says 4.0.
        packets = "1.064000,0.040000\n3.000000,0.040000\n5.024000,0.040000\n"
        seconds, calls = self._duration(["N/A\n", packets])

        self.assertAlmostEqual(seconds, 4.0)
        self.assertFalse(any("stream_tags=DURATION" in command for command in calls))

    def test_packets_without_duration_assume_one_frame(self) -> None:
        packets = "".join(f"{i * 0.04:.6f},N/A\n" for i in range(100))
        seconds, _ = self._duration(["N/A\n", packets])

        self.assertAlmostEqual(seconds, 4.0)

    def test_duration_never_uses_container_duration(self) -> None:
        seconds, calls = self._duration(["N/A\n", ""])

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

    def test_start_times_read_container_then_video(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(utilities.subprocess, "check_output",
                               side_effect=["-0.023000\n", "1.087000\n"]) as check:
            self.assertEqual(utilities.get_start_times("demo.mkv"), (-0.023, 1.087))
        self.assertIn("format=start_time", check.call_args_list[0][0][0])
        self.assertIn("v:0", check.call_args_list[1][0][0])

    def test_unreadable_start_times_read_as_zero(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(utilities.subprocess, "check_output", return_value="N/A\n"):
            self.assertEqual(utilities.get_start_times("demo.mkv"), (0.0, 0.0))


def _run_pipe_reader_cmd(utilities):
    fake_globals = types.ModuleType("modules.globals")
    fake_globals.execution_threads = 0
    fake_globals.execution_providers = []
    fake_globals.many_faces = False

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.IMREAD_COLOR = 1
    fake_cv2.imdecode = lambda *args, **kwargs: None
    fake_cv2.imencode = lambda *args, **kwargs: (True, types.SimpleNamespace(tofile=lambda *_: None))

    fake_face_analyser = types.ModuleType("modules.face_analyser")
    fake_face_analyser.get_one_face = lambda *args, **kwargs: None

    fake_numpy = types.ModuleType("numpy")
    fake_numpy.uint8 = int
    fake_numpy.ndarray = object

    commands = []

    def fake_popen(cmd, **kwargs):
        commands.append(cmd)
        raise OSError("stop")

    with mock.patch.dict(
        sys.modules,
        {
            "modules.globals": fake_globals,
            "modules.face_analyser": fake_face_analyser,
            "modules.utilities": utilities,
            "cv2": fake_cv2,
            "numpy": fake_numpy,
        },
        clear=False,
    ):
        sys.modules.pop("modules", None)
        sys.modules.pop("modules.processors", None)
        sys.modules.pop("modules.processors.frame", None)
        sys.modules.pop("modules.processors.frame.core", None)
        frame_core = importlib.import_module("modules.processors.frame.core")
        with mock.patch.object(frame_core.subprocess, "Popen", side_effect=fake_popen):
            frame_core._run_pipe_pipeline(
                "demo.mp4", "temp.mp4", 25.0, "25/1", None, [], 2, 2, 12, 1, "libx264", []
            )
    return commands[0]


class ExtractFramesTests(unittest.TestCase):
    def test_leftover_frames_are_removed_before_extracting(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(
            utilities.subprocess, "check_output", return_value="-fps_mode  set framerate mode\n"
        ), \
                mock.patch.object(utilities, "get_temp_directory_path", return_value="tmp"), \
                mock.patch.object(utilities, "get_temp_frame_paths",
                                  return_value=["tmp/0001.png", "tmp/0002.png"]), \
                mock.patch.object(utilities.os, "remove") as remove, \
                mock.patch.object(utilities, "run_ffmpeg") as run:
            utilities.extract_frames("demo.mp4", "25/1")

        self.assertEqual([c.args[0] for c in remove.call_args_list], ["tmp/0001.png", "tmp/0002.png"])
        args = run.call_args[0][0]
        self.assertIn("fps=25/1,format=rgb24", args)
        self.assertEqual(args[args.index("-fps_mode") + 1], "passthrough")
        self.assertNotIn("-vsync", args)

    def test_only_the_generated_sequence_is_cleaned_up(self) -> None:
        utilities = _load_utilities_module()
        present = ["tmp/0001.png", "tmp/notes.png", "tmp/123.png", "tmp/0002.PNG", "tmp/12345.png"]

        with mock.patch.object(
            utilities.subprocess, "check_output", return_value="-fps_mode  set framerate mode\n"
        ), \
                mock.patch.object(utilities, "get_temp_directory_path", return_value="tmp"), \
                mock.patch.object(utilities, "get_temp_frame_paths", return_value=present), \
                mock.patch.object(utilities.os, "remove") as remove, \
                mock.patch.object(utilities, "run_ffmpeg"):
            utilities.extract_frames("demo.mp4", "25/1")

        self.assertEqual([c.args[0] for c in remove.call_args_list],
                         ["tmp/0001.png", "tmp/0002.PNG", "tmp/12345.png"])

    def test_extract_frames_uses_vsync_on_old_ffmpeg(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(
            utilities.subprocess, "check_output", return_value="-vsync  video sync method\n"
        ), \
                mock.patch.object(utilities, "get_temp_directory_path", return_value="tmp"), \
                mock.patch.object(utilities, "get_temp_frame_paths", return_value=[]), \
                mock.patch.object(utilities, "run_ffmpeg") as run:
            utilities.extract_frames("demo.mp4", "25/1")

        args = run.call_args[0][0]
        self.assertEqual(args[args.index("-vsync") + 1], "0")
        self.assertNotIn("-fps_mode", args)

    def test_passthrough_args_caches_probe_result(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(
            utilities.subprocess, "check_output", return_value="-fps_mode  set framerate mode\n"
        ) as check:
            self.assertEqual(utilities.get_ffmpeg_passthrough_args(), ("-fps_mode", "passthrough"))
            self.assertEqual(utilities.get_ffmpeg_passthrough_args(), ("-fps_mode", "passthrough"))

        check.assert_called_once()

    def test_passthrough_args_retries_after_a_failed_probe(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(
            utilities.subprocess, "check_output",
            side_effect=[FileNotFoundError("ffmpeg"), "-vsync  video sync method\n"],
        ) as check:
            self.assertEqual(utilities.get_ffmpeg_passthrough_args(), ("-fps_mode", "passthrough"))
            self.assertEqual(utilities.get_ffmpeg_passthrough_args(), ("-vsync", "0"))
            self.assertEqual(utilities.get_ffmpeg_passthrough_args(), ("-vsync", "0"))

        self.assertEqual(check.call_count, 2)

    def test_pipe_pipeline_uses_fps_mode_on_new_ffmpeg(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(
            utilities.subprocess, "check_output", return_value="-fps_mode  set framerate mode\n"
        ):
            reader_cmd = _run_pipe_reader_cmd(utilities)

        self.assertEqual(reader_cmd[reader_cmd.index("-fps_mode") + 1], "passthrough")
        self.assertNotIn("-vsync", reader_cmd)

    def test_pipe_pipeline_uses_vsync_on_old_ffmpeg(self) -> None:
        utilities = _load_utilities_module()

        with mock.patch.object(
            utilities.subprocess, "check_output", return_value="-vsync  video sync method\n"
        ):
            reader_cmd = _run_pipe_reader_cmd(utilities)

        self.assertEqual(reader_cmd[reader_cmd.index("-vsync") + 1], "0")
        self.assertNotIn("-fps_mode", reader_cmd)


if __name__ == "__main__":
    unittest.main()
