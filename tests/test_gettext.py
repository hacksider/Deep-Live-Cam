"""Tests for LanguageManager locale loading, reset, and fallback behavior."""
import importlib.util
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import mock_open, patch


ROOT_DIR = Path(__file__).parent.parent
GETTEXT_PATH = ROOT_DIR / "modules" / "gettext.py"
ZH_LOCALE_PATH = ROOT_DIR / "locales" / "zh.json"


def _load_gettext_module():
    # Load directly so pure-stdlib tests do not trigger modules/__init__.py's cv2 import.
    spec = importlib.util.spec_from_file_location("dlc_gettext_under_test", GETTEXT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


LanguageManager = _load_gettext_module().LanguageManager


class LanguageManagerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ZH_LOCALE_PATH, "r", encoding="utf-8") as handle:
            zh_data = json.load(handle)
        cls.sample_key = "Preview"
        cls.sample_translation = zh_data[cls.sample_key]

    def test_switching_back_to_english_clears_translations_and_resets_language(self):
        manager = LanguageManager("zh")
        self.assertEqual(manager.current_language, "zh")
        self.assertEqual(manager._(self.sample_key), self.sample_translation)

        loaded = manager.load_language("en")
        self.assertTrue(loaded)
        self.assertEqual(manager.current_language, "en")
        self.assertEqual(manager.translations, {})
        self.assertEqual(manager._(self.sample_key), self.sample_key)

    def test_overlapping_language_loads_leave_a_matching_catalog(self):
        manager = LanguageManager()
        closing, resume = Event(), Event()
        source = mock_open(read_data='{"Preview": "sample translation"}')

        def pause_before_close(*_):
            closing.set()
            if not resume.wait(5):
                raise TimeoutError("English reset did not finish")

        source.return_value.__exit__.side_effect = pause_before_close
        with patch("builtins.open", source), ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(manager.load_language, "sample")
            try:
                self.assertTrue(closing.wait(5))
                self.assertTrue(manager.load_language("en"))
            finally:
                resume.set()
            self.assertTrue(pending.result(timeout=5))

        self.assertIn(
            (manager.current_language, manager.translations),
            [("en", {}), ("sample", {"Preview": "sample translation"})],
        )

    def test_unknown_default_language_falls_back_to_english(self):
        manager = LanguageManager("nonexistent-locale")
        self.assertEqual(manager.current_language, "en")
        self.assertEqual(manager.translations, {})

    def test_unknown_language_after_load_preserves_previous_state(self):
        manager = LanguageManager("zh")
        loaded = manager.load_language("nonexistent-locale")
        self.assertFalse(loaded)
        self.assertEqual(manager.current_language, "zh")
        self.assertEqual(manager._(self.sample_key), self.sample_translation)

    def test_translate_missing_key_honors_empty_string_default(self):
        manager = LanguageManager("en")
        self.assertEqual(manager._("missing_key", default=""), "")
        self.assertEqual(manager._("missing_key", default="Fallback"), "Fallback")
        self.assertEqual(manager._("missing_key"), "missing_key")


if __name__ == "__main__":
    unittest.main()
