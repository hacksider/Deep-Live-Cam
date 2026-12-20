import importlib
import sys
import types
import unittest
from unittest.mock import MagicMock, patch


def _install_import_stubs():
    sys.modules.setdefault(
        "insightface",
        types.SimpleNamespace(app=types.SimpleNamespace(FaceAnalysis=object)),
    )
    sys.modules.setdefault(
        "cv2",
        types.SimpleNamespace(
            IMREAD_COLOR=1,
            imread=lambda *_args, **_kwargs: None,
            imdecode=lambda *_args, **_kwargs: None,
            imencode=lambda *_args, **_kwargs: (
                True,
                types.SimpleNamespace(tofile=lambda *_a, **_k: None),
            ),
        ),
    )
    sys.modules.setdefault(
        "numpy",
        types.SimpleNamespace(uint8=object, fromfile=lambda *_args, **_kwargs: b""),
    )
    sys.modules.setdefault(
        "tqdm",
        types.SimpleNamespace(tqdm=lambda iterable, **_kwargs: iterable),
    )
    sys.modules["modules.typing"] = types.SimpleNamespace(Frame=object)
    sys.modules["modules.cluster_analysis"] = types.SimpleNamespace(
        find_cluster_centroids=lambda *args, **kwargs: [],
        find_closest_centroid=lambda *args, **kwargs: (0, None),
    )
    sys.modules["modules.utilities"] = types.SimpleNamespace(
        get_temp_directory_path=lambda path: path,
        create_temp=lambda path: None,
        extract_frames=lambda path: None,
        clean_temp=lambda path: None,
        get_temp_frame_paths=lambda path: [],
    )


def _load_face_analyser():
    _install_import_stubs()
    sys.modules.pop("modules.face_analyser", None)
    return importlib.import_module("modules.face_analyser")


class Face:
    def __init__(self, left):
        self.bbox = [left, 0, 10, 10]


class GetOneFaceTests(unittest.TestCase):
    def test_uses_supplied_detected_faces_without_reanalysing_frame(self):
        face_analyser = _load_face_analyser()
        right = Face(20)
        left = Face(5)

        with patch.object(
            face_analyser,
            "_analyse_faces",
            side_effect=AssertionError("should not analyse"),
        ):
            self.assertIs(face_analyser.get_one_face("frame", [right, left]), left)

    def test_supplied_empty_detected_faces_returns_none(self):
        face_analyser = _load_face_analyser()

        with patch.object(
            face_analyser,
            "_analyse_faces",
            side_effect=AssertionError("should not analyse"),
        ):
            self.assertIsNone(face_analyser.get_one_face("frame", []))

    def test_without_supplied_faces_preserves_existing_detection_path(self):
        face_analyser = _load_face_analyser()
        right = Face(30)
        left = Face(3)

        with patch.object(face_analyser, "_is_dml", return_value=False), patch.object(
            face_analyser,
            "_analyse_faces",
            return_value=[right, left],
        ) as analyse:
            self.assertIs(face_analyser.get_one_face("frame"), left)

        analyse.assert_called_once_with("frame")


class TargetImageTests(unittest.TestCase):
    def test_skips_empty_boxes_and_clips_visible_faces(self):
        analyser = _load_face_analyser()
        frame = MagicMock(shape=(480, 640, 3))
        faces = [{"bbox": box} for box in [
            [-20, 20, -5, 140],
            [-20, 20, 15, 140],
            [650, 20, 700, 140],
            [20, -30, 50, -5],
            [20, 500, 50, 510],
            [20, 20, 20, 30],
            [30, 20, 10, 50],
            [600, 450, 700, 490],
        ]]
        with patch.object(analyser, "imread_unicode", return_value=frame), patch.object(
            analyser, "get_many_faces", return_value=faces
        ), patch.object(analyser.modules.globals, "source_target_map", []):
            analyser.get_unique_faces_from_target_image()
            entries = analyser.modules.globals.source_target_map
            self.assertEqual([entry["id"] for entry in entries], [0, 1])
            self.assertEqual([entry["target"]["face"] for entry in entries], [faces[1], faces[7]])
            self.assertEqual(
                [call.args[0] for call in frame.__getitem__.call_args_list],
                [(slice(20, 140), slice(0, 15)), (slice(450, 480), slice(600, 640))],
            )


if __name__ == "__main__":
    unittest.main()
