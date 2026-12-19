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


if __name__ == "__main__":
    unittest.main()
