import io
import sys
import unittest
from unittest.mock import Mock, patch

import modules.globals


class PipeCudaCacheTest(unittest.TestCase):
    def test_cache_cleanup_interval_and_provider(self):
        with patch.dict(sys.modules, {"modules.face_analyser": Mock()}):
            from modules.processors.frame import core

        for provider, expected in [("CUDAExecutionProvider", 2), ("CPUExecutionProvider", 0)]:
            with self.subTest(provider=provider):
                reader = Mock(stdout=io.BytesIO(bytes(101 * 3)))
                writer = Mock(returncode=0)
                torch = Mock()
                with (
                    patch.dict(sys.modules, {"torch": torch}),
                    patch.object(modules.globals, "execution_providers", [provider]),
                    patch.object(modules.globals, "many_faces", True),
                    patch.object(core.subprocess, "Popen", side_effect=[reader, writer]),
                    patch.object(core.os.path, "isfile", return_value=True),
                    patch.object(core, "tqdm"),
                ):
                    success = core._run_pipe_pipeline(
                        "input.mp4", "output.mp4", 30, "30", None, [],
                        1, 1, 3, 101, "libx264", [],
                    )
                self.assertTrue(success)
                self.assertEqual(writer.stdin.write.call_count, 101)
                self.assertEqual(torch.cuda.empty_cache.call_count, expected)
