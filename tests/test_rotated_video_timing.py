import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules import utilities  # noqa: E402


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", *args], check=True)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg and ffprobe are needed")
class RotatedVideoTimingTests(unittest.TestCase):
    def test_timing_of_a_rotated_video_that_starts_after_its_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            video, audio = os.path.join(folder, "video.mp4"), os.path.join(folder, "audio.m4a")
            ffmpeg("-f", "lavfi", "-i", "testsrc=size=64x64:rate=10:duration=2", "-c:v", "mpeg4", video)
            ffmpeg("-f", "lavfi", "-i", "sine=duration=3", "-c:a", "aac", audio)
            for rotation in (0, 90):
                target = os.path.join(folder, f"{rotation}.mp4")
                ffmpeg(
                    "-display_rotation", str(rotation), "-itsoffset", "1", "-i", video, "-i", audio,
                    "-map", "0:v", "-map", "1:a", "-c", "copy", target,
                )
                with self.subTest(rotation=rotation):
                    timeline, start = utilities.get_start_times(target)
                    self.assertAlmostEqual(start - timeline, 1, delta=0.05)
                    with patch.object(utilities.subprocess, "check_output", wraps=subprocess.check_output) as probe:
                        self.assertAlmostEqual(utilities.get_video_duration(target), 2, delta=0.05)
                    self.assertEqual(probe.call_count, 1)


if __name__ == "__main__":
    unittest.main()
