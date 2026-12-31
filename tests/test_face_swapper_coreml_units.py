"""The swap model must leave the Neural Engine alone only while the webcam is on."""

import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import modules.globals
from modules.processors.frame import face_swapper

COREML = ["CoreMLExecutionProvider", "CPUExecutionProvider"]


class CoreMLUnitsTest(unittest.TestCase):
    def setUp(self):
        self.loads = []

        def fake_get_model(_path, providers):
            self.loads.append(providers)
            return object()

        for patcher in (
            patch.object(face_swapper, "FACE_SWAPPER", None),
            patch.object(face_swapper, "FACE_SWAPPER_COREML_UNITS", None),
            patch.object(face_swapper, "IS_APPLE_SILICON", True),
            patch.object(face_swapper, "_HAS_TORCH_CUDA", False),
            patch.object(face_swapper, "update_status", lambda *_: None),
            patch.object(face_swapper.os.path, "exists", lambda _p: True),
            patch("modules.onnx_optimize.optimize_for_coreml", lambda p: p),
            patch.object(face_swapper.insightface.model_zoo, "get_model", fake_get_model),
            patch.object(modules.globals, "execution_providers", COREML),
            patch.object(modules.globals, "webcam_preview_running", False),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _units(self):
        return [providers[0][1]["MLComputeUnits"] for providers in self.loads]

    def test_reloads_only_when_live_mode_starts_or_ends(self):
        for running in (False, True, False):
            modules.globals.webcam_preview_running = running
            first = face_swapper.get_face_swapper()
            self.assertIs(face_swapper.get_face_swapper(), first)
        self.assertEqual(self._units(), ["ALL", "CPUAndGPU", "ALL"])

    def test_other_providers_never_reload(self):
        modules.globals.execution_providers = ["CPUExecutionProvider"]
        first = face_swapper.get_face_swapper()
        modules.globals.webcam_preview_running = True
        self.assertIs(face_swapper.get_face_swapper(), first)
        self.assertEqual(self.loads, [["CPUExecutionProvider"]])


if __name__ == "__main__":
    unittest.main()
