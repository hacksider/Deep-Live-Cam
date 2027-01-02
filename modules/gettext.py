import json
from pathlib import Path
from threading import Lock

class LanguageManager:
    def __init__(self, default_language="en"):
        self._language_lock = Lock()
        self.current_language = "en"
        self.translations = {}
        self.load_language(default_language)

    def load_language(self, language_code) -> bool:
        """load language file"""
        translations = {}
        if language_code != "en":
            try:
                file_path = Path(__file__).parent.parent / f"locales/{language_code}.json"
                with open(file_path, "r", encoding="utf-8") as file:
                    translations = json.load(file)
            except FileNotFoundError:
                print(f"Language file not found: {language_code}")
                return False

        # Keep concurrent loads from interleaving their final assignments.
        with self._language_lock:
            self.translations = translations
            self.current_language = language_code
        return True

    def _(self, key, default=None) -> str:
        """get translate text"""
        return self.translations.get(key, default if default is not None else key)
