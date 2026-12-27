import importlib
import sys
import types
import unittest
from unittest.mock import patch


def _build_import_stubs():
    return {
        "insightface": types.SimpleNamespace(
            app=types.SimpleNamespace(FaceAnalysis=object)
        ),
        "cv2": types.SimpleNamespace(
            IMREAD_COLOR=1,
            imread=lambda *_args, **_kwargs: None,
            imdecode=lambda *_args, **_kwargs: None,
            imencode=lambda *_args, **_kwargs: (
                True,
                types.SimpleNamespace(tofile=lambda *_a, **_k: None),
            ),
        ),
        "numpy": types.SimpleNamespace(
            uint8=object, fromfile=lambda *_args, **_kwargs: b""
        ),
        "tqdm": types.SimpleNamespace(
            tqdm=lambda iterable, **_kwargs: iterable
        ),
        "modules.typing": types.SimpleNamespace(Frame=object),
        "modules.cluster_analysis": types.SimpleNamespace(
            find_cluster_centroids=lambda *args, **kwargs: [],
            find_closest_centroid=lambda *args, **kwargs: (0, None),
        ),
        "modules.utilities": types.SimpleNamespace(
            get_temp_directory_path=lambda path: path,
            create_temp=lambda path: None,
            extract_frames=lambda path: None,
            clean_temp=lambda path: None,
            get_temp_frame_paths=lambda path: [],
        ),
        "modules.processors.frame._onnx_enhancer": types.SimpleNamespace(
            build_provider_config=lambda providers=None: list(
                providers
                if providers is not None
                else sys.modules["modules.globals"].execution_providers
            ),
        ),
    }


class FaceAnalyserProviderConfigTests(unittest.TestCase):
    def _run_with_isolated_face_analyser(self, providers):
        stubs = _build_import_stubs()
        had_globals = "modules.globals" in sys.modules
        prev_providers = (
            getattr(sys.modules["modules.globals"], "execution_providers", None)
            if had_globals
            else None
        )
        with patch.dict(sys.modules, stubs):
            sys.modules.pop("modules.face_analyser", None)
            try:
                face_analyser = importlib.import_module("modules.face_analyser")
                face_analyser.modules.globals.execution_providers = list(providers)
                return face_analyser.build_face_analyser_provider_config()
            finally:
                sys.modules.pop("modules.face_analyser", None)
                if had_globals and prev_providers is not None:
                    sys.modules["modules.globals"].execution_providers = prev_providers

    def test_uses_cpu_provider_for_directml_face_analysis(self):
        self.assertEqual(
            self._run_with_isolated_face_analyser(["DmlExecutionProvider"]),
            ["CPUExecutionProvider"],
        )

    def test_preserves_existing_provider_config_for_non_directml(self):
        self.assertEqual(
            self._run_with_isolated_face_analyser(["CUDAExecutionProvider"]),
            ["CUDAExecutionProvider"],
        )


if __name__ == "__main__":
    unittest.main()
