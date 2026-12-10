import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from dialog_txt.models import TranscriptionOptions
from dialog_txt.settings import load_app_settings, save_app_settings
from dialog_txt.storage import read_session_language, read_session_metadata, write_session_language, write_session_metadata
from dialog_txt.ui_mixins.transcription import TranscriptionMixin


class RecordingLanguageTests(unittest.TestCase):
    def test_new_recording_language_survives_settings_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            save_app_settings({"whisper_language": "ru", "recording_language": "en"}, path)
            settings = load_app_settings(path)
            self.assertEqual(settings["recording_language"], "en")
            self.assertEqual(settings["whisper_language"], "ru")

    def test_old_settings_use_whisper_language_for_new_recordings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text('{"whisper_language": "en"}', encoding="utf-8")
            self.assertEqual(load_app_settings(path)["recording_language"], "en")

    def test_language_survives_reload_and_preserves_other_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            write_session_metadata(session, {"short_name": "Meeting"})
            self.assertEqual(read_session_language(session, "ru"), "ru")
            write_session_language(session, "en")
            self.assertEqual(read_session_language(session, "ru"), "en")
            self.assertEqual(read_session_metadata(session)["short_name"], "Meeting")
            write_session_language(session, "auto")
            self.assertEqual(read_session_language(session, "ru"), "auto")

    def test_each_transcription_uses_its_recording_language(self):
        options = TranscriptionOptions("faster-whisper", "model", "cpu", "ru", "A", "B", 5, True, "auto", False, False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app = Mock()
            app.recorder = None
            app._is_transcription_running.return_value = False
            app.transcription_library_var = Mock(get=Mock(return_value="faster-whisper"))
            app.auto_select_model_var = Mock(get=Mock(return_value=False))
            app.transcription_mode_var = Mock(get=Mock(return_value="network"))
            app.cancel_transcription_event = Mock()
            app.progress = Mock()
            app.progress_label = Mock()
            app._current_transcription_options.return_value = options
            app._session_transcription_options = TranscriptionMixin._session_transcription_options.__get__(app)
            app.ui_language = "ru"
            app.transcription_batch_id = "batch"
            for language in ("en", "auto"):
                session = root / language
                session.mkdir()
                write_session_language(session, language)
                with patch("dialog_txt.ui_mixins.transcription.resolve_track_paths", return_value=(session / "a", session / "b")), patch("dialog_txt.ui_mixins.transcription.threading.Thread") as thread:
                    result = TranscriptionMixin._start_transcription(app, session)
                self.assertEqual(result, "started")
                self.assertEqual(thread.call_args.kwargs["args"][1].language, language)
            self.assertEqual(options.language, "ru")

            app.auto_select_model_var.get.return_value = True
            expected = (
                ("en", "local-asr", "Qwen3-ASR 1.7B (en)"),
                ("ru", "local-asr", "GigaAM v4 RNNT (ru)"),
                ("auto", "auto", "auto"),
                ("fr", "faster-whisper", "turbo"),
            )
            for language, library, model in (*expected, (None, "auto", "auto")):
                with self.subTest(language=language):
                    session = root / (language or "legacy")
                    session.mkdir(exist_ok=True)
                    if language:
                        write_session_language(session, language)
                    with patch("dialog_txt.ui_mixins.transcription.resolve_track_paths", return_value=(session / "a", session / "b")), patch("dialog_txt.ui_mixins.transcription.threading.Thread") as thread:
                        result = TranscriptionMixin._start_transcription(app, session)
                    self.assertEqual(result, "started")
                    dispatched = thread.call_args.kwargs["args"][1]
                    self.assertEqual((dispatched.language, dispatched.transcription_library, dispatched.model_name),
                                     (language or "auto", library, model))

    def test_queue_finishes_current_model_before_switching(self):
        options = TranscriptionOptions("faster-whisper", "turbo", "cpu", "ru", "A", "B", 5, True, "auto", False, False)
        with tempfile.TemporaryDirectory() as directory:
            app = TranscriptionMixin()
            app.recorder = None
            app.current_transcription_session = None
            app.transcription_thread = None
            app.transcription_queue_model = None
            app.transcription_queue = []
            app._current_transcription_options = Mock(return_value=options)
            app.auto_select_model_var = Mock(get=Mock(return_value=True))
            app._start_transcription = Mock(return_value="started")
            app._refresh_recordings = Mock()
            sessions = []
            for index, language in enumerate(("en", "ru", "en", "fr", "ru", "de", "en")):
                session = Path(directory) / str(index)
                session.mkdir()
                write_session_language(session, language)
                sessions.append(session)
            app.transcription_queue[:] = sessions[:-1]
            app.transcription_queue_keys = {str(session) for session in app.transcription_queue}

            app._start_next_transcription_from_queue()
            app.transcription_queue.append(sessions[-1])
            app.transcription_queue_keys.add(str(sessions[-1]))
            while app.transcription_queue:
                app._start_next_transcription_from_queue()

            dispatched = [call.args[0] for call in app._start_transcription.call_args_list]
            self.assertEqual(dispatched, [sessions[index] for index in (0, 2, 6, 1, 4, 3, 5)])


if __name__ == "__main__":
    unittest.main()

