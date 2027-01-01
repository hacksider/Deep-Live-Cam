"""The NSFW check must hand opennsfw2 an RGB frame.

Frames in the pipeline are BGR, and ``opennsfw2.preprocess_image`` expects an
RGB ``PIL.Image`` (it flips to BGR and subtracts the VGG mean itself). The
model is stubbed, so nothing is downloaded and only the channel order on the
way in is exercised.
"""
import importlib
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import modules  # noqa: E402
import modules.globals  # noqa: E402


def _predicter_stubs(seen, nsfw=False):
    """Stubs for the imports modules.predicter needs, recording the model input.

    opennsfw2 is stubbed even when the real package is installed, so that no
    model is ever built.
    """

    def preprocess_image(pil_image, _preprocessing):
        seen.append(np.array(pil_image))
        return np.zeros((224, 224, 3), dtype=np.float32)

    insightface = types.ModuleType("insightface")
    insightface_app = types.ModuleType("insightface.app")
    insightface_common = types.ModuleType("insightface.app.common")
    insightface_common.Face = type("Face", (), {})

    return {
        "opennsfw2": types.SimpleNamespace(
            Preprocessing=types.SimpleNamespace(YAHOO="YAHOO"),
            preprocess_image=preprocess_image,
            make_open_nsfw_model=lambda: types.SimpleNamespace(
                predict=lambda _views: [(0.0, 1.0) if nsfw else (1.0, 0.0)]
            ),
        ),
        "insightface": insightface,
        "insightface.app": insightface_app,
        "insightface.app.common": insightface_common,
    }


def _bgr_blue():
    """A pure-blue frame as OpenCV produces it: (B, G, R) = (255, 0, 0)."""
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[:, :, 0] = 255
    return frame


def _load_stubbed_predicter(test, seen, nsfw=False):
    """Import a fresh modules.predicter against the stubs for one test.

    patch.dict puts sys.modules back exactly as it was, and patch.object puts
    back (or removes) the ``predicter`` attribute that the import sets on the
    ``modules`` package, so a later ``from modules import predicter`` never
    sees the stubbed copy.
    """
    for patcher in (
        patch.dict(sys.modules, _predicter_stubs(seen, nsfw), clear=False),
        patch.object(modules, "predicter", None, create=True),
    ):
        patcher.start()
        test.addCleanup(patcher.stop)
    sys.modules.pop("modules.predicter", None)
    return importlib.import_module("modules.predicter")


class PredictFrameChannelOrderTest(unittest.TestCase):
    def setUp(self):
        self._seen = []
        self._color_correction = modules.globals.color_correction
        self.addCleanup(self._restore_color_correction)
        self._predicter = _load_stubbed_predicter(self, self._seen)

    def _restore_color_correction(self):
        modules.globals.color_correction = self._color_correction

    def _channels_reaching_the_model(self):
        self._predicter.predict_frame(_bgr_blue())
        self.assertEqual(len(self._seen), 1)
        return [int(channel) for channel in self._seen[0][0, 0]]

    def test_blue_frame_stays_blue_with_color_correction_off(self):
        """The default. Without the conversion the model is told blue is red."""
        modules.globals.color_correction = False
        self.assertEqual(self._channels_reaching_the_model(), [0, 0, 255])

    def test_stubbed_predicter_does_not_outlive_the_test(self):
        """Cleanup must also restore the attribute on the modules package."""
        stubbed = self._predicter
        self.doCleanups()
        self.assertIsNot(getattr(modules, "predicter", None), stubbed)
        self.assertIsNot(sys.modules.get("modules.predicter"), stubbed)


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 not installed")
class PreviewNsfwChannelOrderTest(unittest.TestCase):
    """The preview must hand the predictor the same channel order either way.

    get_video_frame returns RGB when Color Correction is on and BGR when it is
    off, so this reads a real blue clip through it rather than feeding the
    predictor directly.
    """

    def setUp(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        import modules.ui as ui

        self._app = QApplication.instance() or QApplication([])
        self._seen = []
        _load_stubbed_predicter(self, self._seen, nsfw=True)

        saved = {
            name: getattr(modules.globals, name)
            for name in ("color_correction", "nsfw_filter", "source_path", "target_path")
        }
        self.addCleanup(lambda: [setattr(modules.globals, k, v) for k, v in saved.items()])

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        clip = os.path.join(tmp.name, "blue.avi")
        writer = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 32))
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        frame[:, :, 0] = 255  # pure blue in BGR
        for _ in range(3):
            writer.write(frame)
        writer.release()

        modules.globals.nsfw_filter = True
        modules.globals.source_path = clip  # only checked for being set
        modules.globals.target_path = clip
        self._window = ui.PreviewWindow()
        self.addCleanup(self._window.deleteLater)

    def _channels_reaching_preprocessing(self):
        self._window.refresh_frame(1)
        self.assertEqual(len(self._seen), 1)
        return self._seen[0].reshape(-1, 3).mean(axis=0)

    def _assert_blue(self, rgb):
        red, green, blue = rgb
        self.assertGreater(blue, 200, rgb)
        self.assertLess(red, 50, rgb)
        self.assertLess(green, 50, rgb)

    def test_blue_clip_reaches_preprocessing_as_blue_with_color_correction_off(self):
        modules.globals.color_correction = False
        self._assert_blue(self._channels_reaching_preprocessing())

    def test_blue_clip_reaches_preprocessing_as_blue_with_color_correction_on(self):
        modules.globals.color_correction = True
        self._assert_blue(self._channels_reaching_preprocessing())

    def test_blue_still_reaches_preprocessing_as_blue_with_color_correction_on(self):
        """Stills come from imread_unicode, which is BGR whatever the setting."""
        still = os.path.join(os.path.dirname(modules.globals.target_path), "blue.png")
        cv2.imwrite(still, _bgr_blue())
        modules.globals.target_path = still
        modules.globals.color_correction = True
        self._assert_blue(self._channels_reaching_preprocessing())


if __name__ == "__main__":
    unittest.main()
