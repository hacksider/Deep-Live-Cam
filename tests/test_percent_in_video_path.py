import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import modules.globals  # noqa: E402
from modules import utilities  # noqa: E402


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is not installed")
class PercentInVideoPathTests(unittest.TestCase):
    def test_every_frame_is_extracted_and_encoded(self):
        names = ("plain.mp4", "100% real.mp4", "my%20clip.mp4", "my%20dance.mp4", "50%% off/clip.mp4")
        for name in names:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder, patch.multiple(
                modules.globals,
                video_encoder="libx264",
                video_quality=18,
                execution_providers=["CPUExecutionProvider"],
            ):
                target = os.path.join(folder, name)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10:duration=1", target],
                    check=True,
                )
                utilities.create_temp(target)
                utilities.extract_frames(target)
                self.assertEqual(len(utilities.get_temp_frame_paths(target)), 10)

                self.assertTrue(utilities.create_video(target, 10))
                encoded = utilities.get_temp_output_path(target)
                os.makedirs(folder + "/check")
                subprocess.run(
                    ["ffmpeg", "-v", "error", "-i", encoded, folder + "/check/%04d.png"],
                    check=True,
                )
                self.assertEqual(len(os.listdir(folder + "/check")), 10)


if __name__ == "__main__":
    unittest.main()
