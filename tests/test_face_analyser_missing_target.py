"""Regression tests for unreadable target images/frames in the Map Faces path.

Issue #1640: imread_unicode() returns None for an unreadable file, and the None
frame was passed to get_many_faces()/InsightFace, which raised
``AttributeError: 'NoneType' object has no attribute 'shape'``.
"""
import importlib
import sys
import types
import unittest
from contextlib import contextmanager
from unittest.mock import patch


class _FakeFrame:
    def __getitem__(self, key):
        return ("crop", key)


class _FakeFace:
    def __init__(self, bbox=(0, 0, 10, 10), det_score=0.9):
        self.bbox = list(bbox)
        self.det_score = det_score
        self.normed_embedding = [0.1, 0.2]

    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        setattr(self, key, value)


@contextmanager
def _patched_face_analyser(frame_paths=(), cluster_centroids=None):
    centroids = [[0.0, 0.0]] if cluster_centroids is None else cluster_centroids

    def _fake_cluster_centroids(embeddings, *args, **kwargs):
        if not embeddings:
            raise ValueError("embeddings must not be empty")
        return centroids

    stubs = {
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
            uint8=object,
            fromfile=lambda *_args, **_kwargs: b"",
        ),
        "tqdm": types.SimpleNamespace(tqdm=lambda iterable, **_kwargs: iterable),
        "modules.typing": types.SimpleNamespace(Frame=object),
        "modules.cluster_analysis": types.SimpleNamespace(
            find_cluster_centroids=_fake_cluster_centroids,
            find_closest_centroid=lambda *args, **kwargs: (0, None),
        ),
        "modules.utilities": types.SimpleNamespace(
            get_temp_directory_path=lambda path: path,
            create_temp=lambda path: None,
            extract_frames=lambda path: None,
            clean_temp=lambda path: None,
            get_temp_frame_paths=lambda path: list(frame_paths),
        ),
    }
    with patch.dict(sys.modules, stubs, clear=False):
        sys.modules.pop("modules.face_analyser", None)
        try:
            yield importlib.import_module("modules.face_analyser")
        finally:
            sys.modules.pop("modules.face_analyser", None)


class MissingTargetTests(unittest.TestCase):
    def test_unreadable_target_image_returns_none_without_detection(self):
        with _patched_face_analyser() as fa:
            fa.modules.globals.target_path = "unreadable-without-extension"
            fa.modules.globals.source_target_map = [{"stale": True}]

            with patch.object(fa, "imread_unicode", return_value=None), patch.object(
                fa,
                "get_many_faces",
                side_effect=AssertionError("must not run detection on a None frame"),
            ):
                result = fa.get_unique_faces_from_target_image()

            self.assertIsNone(result)
            self.assertEqual(fa.modules.globals.source_target_map, [])

    def test_get_many_faces_none_frame_returns_none(self):
        with _patched_face_analyser() as fa:
            with patch.object(
                fa,
                "get_face_analyser",
                side_effect=AssertionError("must not initialise analyser"),
            ):
                self.assertIsNone(fa.get_many_faces(None))

    def test_video_path_skips_unreadable_frames_and_keeps_readable_one(self):
        frame2 = _FakeFrame()
        seen_paths = []

        def fake_imread(path, *_args, **_kwargs):
            seen_paths.append(path)
            if path == "frame1.png":
                return None
            return frame2

        def fake_many_faces(frame):
            self.assertIs(frame, frame2)
            return [_FakeFace()]

        with _patched_face_analyser(
            frame_paths=["frame1.png", "frame2.png"]
        ) as fa:
            fa.modules.globals.target_path = "target.mp4"

            with patch.object(fa, "imread_unicode", side_effect=fake_imread), patch.object(
                fa, "get_many_faces", side_effect=fake_many_faces
            ):
                result = fa.get_unique_faces_from_target_video()

            self.assertIsNone(result)
            self.assertEqual(seen_paths.count("frame1.png"), 1)
            # frame2 is read during extraction and again by default_target_face.
            self.assertEqual(seen_paths.count("frame2.png"), 2)
            maps = fa.modules.globals.source_target_map
            self.assertEqual(len(maps), 1)
            self.assertIn("target", maps[0])

    def test_video_default_target_falls_back_when_best_frame_unreadable(self):
        frame1 = _FakeFrame()
        frame2 = _FakeFrame()
        faces_by_frame = {
            id(frame1): [_FakeFace(bbox=(0, 0, 5, 5), det_score=0.5)],
            id(frame2): [_FakeFace(bbox=(0, 0, 9, 9), det_score=0.9)],
        }
        read_counts = {"frame1.png": 0, "frame2.png": 0}

        def fake_imread(path, *_args, **_kwargs):
            read_counts[path] += 1
            if path == "frame2.png" and read_counts[path] > 1:
                return None  # best frame cannot be re-read by default_target_face
            return frame1 if path == "frame1.png" else frame2

        def fake_many_faces(frame):
            return faces_by_frame[id(frame)]

        with _patched_face_analyser(
            frame_paths=["frame1.png", "frame2.png"]
        ) as fa:
            fa.modules.globals.target_path = "target.mp4"
            fa.modules.globals.source_target_map = []

            with patch.object(fa, "imread_unicode", side_effect=fake_imread), patch.object(
                fa, "get_many_faces", side_effect=fake_many_faces
            ):
                result = fa.get_unique_faces_from_target_video()

            self.assertIsNone(result)
            maps = fa.modules.globals.source_target_map
            self.assertEqual(len(maps), 1)
            self.assertIn("target", maps[0])
            self.assertEqual(maps[0]["target"]["face"]["det_score"], 0.5)

    def test_video_path_all_frames_unreadable_returns_none(self):
        with _patched_face_analyser(
            frame_paths=["frame1.png", "frame2.png"]
        ) as fa:
            fa.modules.globals.target_path = "target.mp4"
            fa.modules.globals.source_target_map = []

            with patch.object(fa, "imread_unicode", return_value=None), patch.object(
                fa,
                "get_many_faces",
                side_effect=AssertionError("must not run detection on a None frame"),
            ):
                result = fa.get_unique_faces_from_target_video()

            self.assertIsNone(result)
            self.assertEqual(fa.modules.globals.source_target_map, [])

    def test_readable_target_image_still_populates_map(self):
        frame = _FakeFrame()
        face = _FakeFace()

        with _patched_face_analyser() as fa:
            fa.modules.globals.target_path = "target.png"
            fa.modules.globals.source_target_map = []

            with patch.object(fa, "imread_unicode", return_value=frame), patch.object(
                fa, "get_many_faces", return_value=[face]
            ):
                fa.get_unique_faces_from_target_image()

            maps = fa.modules.globals.source_target_map
            self.assertEqual(len(maps), 1)
            self.assertEqual(maps[0]["id"], 0)
            self.assertIs(maps[0]["target"]["face"], face)


if __name__ == "__main__":
    unittest.main()
