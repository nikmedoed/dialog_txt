import json
import tempfile
import unittest
from pathlib import Path

from dialog_txt.asr_worker import write_transcript
from dialog_txt.queue_engine import ModelProcess, QueueState


class QueueTests(unittest.TestCase):
    def test_estimated_progress_weights_duration_and_current_fraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = QueueState(root / "queue.json")
            state.enqueue([root / name for name in ("done.wav", "run.wav", "wait.wav")], "v4", "auto")
            finished, running, pending = state.jobs
            finished.state = "done"
            finished.duration = 60
            running.state = "running"
            running.duration = 180
            pending.duration = 60
            self.assertEqual(state.batch_progress(0.5), (50, 1, 3, 0))

    def test_new_files_using_active_model_go_before_other_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = QueueState(root / "queue.json")
            first, second, third, fourth, fifth = [root / f"{i}.wav" for i in range(5)]
            state.enqueue([first], "v4", "ru")
            state.jobs[0].state = "running"
            state.enqueue([second], "qwen", "en")
            state.enqueue([third], "whisper", "en")
            state.enqueue([fourth], "v4", "en")
            state.enqueue([fifth], "qwen", "ru")

            self.assertEqual([job.source for job in state.pending("v4")],
                             [str(p) for p in (fourth, second, fifth, third)])
    def test_restart_keeps_settings_with_an_empty_queue(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "queue.json"
            settings = {"model": "whisper", "language": "en"}
            path.write_text(json.dumps({
                "settings": settings,
                "jobs": [{"state": "running"}, {"state": "queued"}, {"state": "done"}],
            }), encoding="utf-8")
            state = QueueState(path)
            settings["existing_txt"] = "version"
            self.assertEqual(state.settings, settings)
            self.assertEqual(state.jobs, [])
            state.enqueue([path.with_name("new.mp4")], "whisper", "en")
            state.save_settings()
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"settings": settings})
            restored = QueueState(state.path)
            self.assertEqual(restored.settings, settings)
            self.assertEqual(restored.jobs, [])

    def test_existing_transcripts_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = {"id": "test"}
            audio = root / "Запись {1}.m4a"
            first = write_transcript(job, audio, ["First"])
            second = write_transcript(job, audio, ["Second"])
            third = write_transcript(job, audio, ["Third"])
            self.assertEqual(first.name, "Запись {1}.txt")
            self.assertEqual(second.name, "Запись {1}_v2.txt")
            self.assertEqual(third.name, "Запись {1}_v3.txt")
            self.assertEqual(first.read_text(encoding="utf-8").strip(), "First")
            self.assertEqual(second.read_text(encoding="utf-8").strip(), "Second")
            self.assertEqual(third.read_text(encoding="utf-8").strip(), "Third")

    def test_skip_and_overwrite_existing_transcript(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "video.mp4"
            state = QueueState(root / "queue.json")
            state.enqueue([source], "v4", "ru", existing_txt="skip")
            output = write_transcript({"id": "first", "existing_txt": "skip"}, source, ["First"])
            self.assertEqual(output, source.with_suffix(".txt"))
            self.assertIsNone(ModelProcess(root / "logs").recognize(state.jobs[0], None, None))
            self.assertIsNone(write_transcript({"id": "second", "existing_txt": "skip"}, source, ["Second"]))
            self.assertEqual(output.read_text(encoding="utf-8"), "First\n")
            self.assertEqual(write_transcript({"id": "third", "existing_txt": "overwrite"}, source, ["Third"]), output)
            self.assertEqual(output.read_text(encoding="utf-8"), "Third\n")
            self.assertEqual(list(root.glob("*.txt")), [output])


if __name__ == "__main__":
    unittest.main()
