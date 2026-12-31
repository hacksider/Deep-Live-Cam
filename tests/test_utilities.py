from __future__ import annotations

import importlib
import os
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


class _TempFolder:
    """A real temp-frame folder; get_temp_directory_path points at it."""

    def __init__(self, utilities):
        self._dir = tempfile.TemporaryDirectory()
        self.path = self._dir.name
        self._patch = mock.patch.object(utilities, "get_temp_directory_path", return_value=self.path)

    def __enter__(self):
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()
        self._dir.cleanup()

    def file(self, name, data=b"x"):
        with open(os.path.join(self.path, name), "wb") as handle:
            handle.write(data)

    def read(self, name):
        with open(os.path.join(self.path, name), "rb") as handle:
            return handle.read()

    def listing(self):
        return sorted(os.listdir(self.path))

    def case_insensitive(self):
        self.file("case-probe")
        try:
            return os.path.exists(os.path.join(self.path, "CASE-PROBE"))
        finally:
            os.remove(os.path.join(self.path, "case-probe"))

    def symlink(self, name, target, test):
        try:
            os.symlink(target, os.path.join(self.path, name))
        except (OSError, NotImplementedError) as error:
            test.skipTest(f"cannot create symbolic links here: {error}")


def _names(paths):
    return sorted(os.path.basename(path) for path in paths)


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

    def test_only_the_generated_sequence_is_cleaned_up(self) -> None:
        utilities = _load_utilities_module()

        with _TempFolder(utilities) as folder, mock.patch.object(utilities, "run_ffmpeg", return_value=True):
            for name in ("0001.png", "0010.png", "notes.png", "0000.png", "00001.png", "123.png", "10000.png"):
                folder.file(name, name.encode())
            self.assertTrue(utilities.extract_frames("demo.mp4", "25/1"))
            self.assertEqual(folder.listing(), ["0000.png", "00001.png", "123.png", "notes.png"])
            self.assertEqual(folder.read("0000.png"), b"0000.png")

    def test_result_of_ffmpeg_is_returned(self) -> None:
        utilities = _load_utilities_module()

        with _TempFolder(utilities):
            for result in (True, False):
                with mock.patch.object(utilities, "run_ffmpeg", return_value=result):
                    self.assertIs(utilities.extract_frames("demo.mp4", "25/1"), result)

    def _assert_blocked(self, utilities, folder, untouched):
        with mock.patch.object(utilities, "run_ffmpeg") as run:
            self.assertFalse(utilities.extract_frames("demo.mp4", "25/1"))
        run.assert_not_called()
        self.assertEqual(folder.listing(), untouched)

    def test_directory_with_a_frame_name_stops_extraction_untouched(self) -> None:
        utilities = _load_utilities_module()

        for name in ("0005.png", "0011.png"):  # inside and just past a 10-frame sequence
            with _TempFolder(utilities) as folder:
                folder.file("0001.png", b"stale")
                os.mkdir(os.path.join(folder.path, name))
                folder.file(os.path.join(name, "keep.txt"))
                self._assert_blocked(utilities, folder, sorted(["0001.png", name]))
                self.assertEqual(folder.read("0001.png"), b"stale")
                self.assertTrue(os.path.isfile(os.path.join(folder.path, name, "keep.txt")))
                self.assertEqual(utilities.get_temp_frame_paths("demo.mp4"),
                                 [os.path.join(folder.path, "0001.png")])

    def test_uppercase_directory_blocks_only_where_it_is_the_frame_path(self) -> None:
        utilities = _load_utilities_module()

        with _TempFolder(utilities) as folder:
            os.mkdir(os.path.join(folder.path, "0011.PNG"))
            if folder.case_insensitive():
                self._assert_blocked(utilities, folder, ["0011.PNG"])
            else:
                with mock.patch.object(utilities, "run_ffmpeg", return_value=True):
                    self.assertTrue(utilities.extract_frames("demo.mp4", "25/1"))
                self.assertEqual(folder.listing(), ["0011.PNG"])
            self.assertEqual(utilities.get_temp_frame_paths("demo.mp4"), [])

    def test_symbolic_links_with_a_frame_name_are_left_alone(self) -> None:
        utilities = _load_utilities_module()

        with tempfile.TemporaryDirectory() as elsewhere:
            target = os.path.join(elsewhere, "picture.png")
            with open(target, "wb") as handle:
                handle.write(b"target")
            for name in ("0011.png", "0011.PNG", "0005.png"):
                with _TempFolder(utilities) as folder:
                    folder.symlink(name, target, self)
                    if name.endswith(".PNG") and not folder.case_insensitive():
                        continue  # a separate name there: FFmpeg never uses it
                    self._assert_blocked(utilities, folder, [name])
                    self.assertEqual(utilities.get_temp_frame_paths("demo.mp4"), [])
                    self.assertTrue(os.path.islink(os.path.join(folder.path, name)))
                with open(target, "rb") as handle:
                    self.assertEqual(handle.read(), b"target")

    def test_dangling_symbolic_link_creates_nothing(self) -> None:
        utilities = _load_utilities_module()

        with tempfile.TemporaryDirectory() as elsewhere:
            target = os.path.join(elsewhere, "missing.png")
            with _TempFolder(utilities) as folder:
                folder.symlink("0005.png", target, self)
                self._assert_blocked(utilities, folder, ["0005.png"])
            self.assertFalse(os.path.lexists(target))


class FramePathTests(unittest.TestCase):
    def test_generated_names(self) -> None:
        utilities = _load_utilities_module()
        # 0002.PNG: on Windows this is the same file FFmpeg writes frame 2 into.
        for name in ("0001.png", "0010.png", "9999.png", "10000.png", "123456.png", "0002.PNG"):
            self.assertTrue(utilities.is_generated_frame(f"tmp/{name}"), name)

    def test_names_the_exporter_never_writes(self) -> None:
        utilities = _load_utilities_module()
        for name in ("notes.png", "0000.png", "00001.png", "123.png",
                     "0001.jpg", "0001_copy.png", "010000.png", "\u00b2.png", "000\u00b2.png"):
            self.assertFalse(utilities.is_generated_frame(f"tmp/{name}"), name)

    def test_frame_paths_skip_other_pngs(self) -> None:
        utilities = _load_utilities_module()

        with _TempFolder(utilities) as folder:
            for name in ("0001.png", "notes.png", "0002.png", "00001.png", "0000.png", "notes.txt"):
                folder.file(name)
            self.assertEqual(_names(utilities.get_temp_frame_paths("demo.mp4")), ["0001.png", "0002.png"])

    def test_uppercase_extension_counts_only_when_it_is_the_frame_file(self) -> None:
        utilities = _load_utilities_module()

        with _TempFolder(utilities) as folder:
            folder.file("0001.png")
            folder.file("0002.PNG")
            frames = _names(utilities.get_temp_frame_paths("demo.mp4"))
            if folder.case_insensitive():  # Windows, macOS: FFmpeg writes frame 2 into 0002.PNG
                self.assertEqual(frames, ["0001.png", "0002.PNG"])
            else:
                self.assertEqual(frames, ["0001.png"])

    def test_uppercase_twin_on_a_case_sensitive_file_system_is_not_a_frame(self) -> None:
        utilities = _load_utilities_module()
        real_lstat = os.lstat

        def case_sensitive_lstat(path, *args, **kwargs):
            if path.endswith("0002.png"):
                raise FileNotFoundError(path)
            return real_lstat(path, *args, **kwargs)

        with _TempFolder(utilities) as folder, \
                mock.patch.object(utilities.os, "lstat", side_effect=case_sensitive_lstat):
            folder.file("0002.PNG")
            self.assertEqual(utilities.get_temp_frame_paths("demo.mp4"), [])
            self.assertEqual(utilities.get_frame_name_collisions("demo.mp4"), [])

    def test_missing_folder_has_no_frames(self) -> None:
        utilities = _load_utilities_module()
        missing = os.path.join("no", "such", "dir")

        with mock.patch.object(utilities, "get_temp_directory_path", return_value=missing):
            self.assertEqual(utilities.get_temp_frame_paths("demo.mp4"), [])
            self.assertEqual(utilities.get_frame_name_collisions("demo.mp4"), [])


class CreateVideoTests(unittest.TestCase):
    def test_frame_sequence_is_read_from_frame_1(self) -> None:
        utilities = _load_utilities_module()
        calls = []

        def fake_run(args):
            calls.append(args)
            return False  # fail the hardware encode so the fallback is built too

        fake_modules = types.SimpleNamespace(globals=types.SimpleNamespace(
            execution_providers=["CUDAExecutionProvider"], video_encoder="libx264", video_quality=18))
        with mock.patch.object(utilities, "modules", fake_modules), \
                mock.patch.object(utilities, "get_temp_directory_path", return_value="tmp"), \
                mock.patch.object(utilities, "get_temp_output_path", return_value="tmp/temp.mp4"), \
                mock.patch.object(utilities, "run_ffmpeg", side_effect=fake_run):
            utilities.create_video("demo.mp4", 25.0, "25/1")

        self.assertEqual(len(calls), 2)
        for args in calls:
            pattern = args.index("-i") + 1
            self.assertTrue(args[pattern].endswith("%04d.png"))
            self.assertEqual(args[args.index("-start_number") + 1], "1")
            self.assertLess(args.index("-start_number"), args.index("-i"))

if __name__ == "__main__":
    unittest.main()
