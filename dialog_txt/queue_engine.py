from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

from .mode_launcher import PROJECT_ROOT


MODELS = {
    "qwen": "Qwen 1.7B",
    "v4": "GigaAM v4",
    "multilingual": "GigaAM Multi",
    "whisper": "Whisper L-v3",
}
LANGUAGES = {"auto": "Авто", "ru": "ru", "en": "en"}
EXISTING_TXT_OPTIONS = {"skip": "Пропустить", "overwrite": "Переписать", "version": "Версия"}
AUDIO_EXTENSIONS = {
    ".3gp", ".aac", ".aif", ".aifc", ".aiff", ".amr", ".avi", ".caf", ".flac", ".m2ts",
    ".m4a", ".m4b", ".m4v", ".mka", ".mkv", ".mov", ".mp2", ".mp3", ".mp4", ".mpeg",
    ".mpg", ".mts", ".mxf", ".oga", ".ogg", ".opus", ".ts", ".wav", ".webm", ".wma", ".wmv",
}
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def iter_media_candidates(paths):
    for path in paths:
        if not path.is_dir():
            yield path
            continue
        for folder, directories, filenames in path.walk():
            directories[:] = sorted(
                name for name in directories if not (folder / name).is_junction()
            )
            for name in sorted(filenames):
                source = folder / name
                if source.suffix.lower() in AUDIO_EXTENSIONS and not source.is_symlink():
                    yield source


def audio_duration(source: Path) -> float:
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
        "stream=duration:format=duration", "-of", "json", str(source),
    ], capture_output=True, creationflags=CREATE_NO_WINDOW, timeout=30)
    if probe.returncode:
        raise RuntimeError(probe.stderr.decode("utf-8", errors="replace").strip())
    audio = json.loads(probe.stdout)
    if not audio.get("streams"):
        raise ValueError("В файле нет аудиодорожки.")
    for value in (audio["streams"][0].get("duration"), audio.get("format", {}).get("duration")):
        try:
            duration = float(value)
        except (TypeError, ValueError):
            continue
        if 0 < duration < float("inf"):
            return duration
    return 0


@dataclass
class Job:
    source: str
    model: str
    language: str
    batch: int
    id: str
    state: str = "queued"
    result: str = ""
    error: str = ""
    duration: float = 0
    detected_language: str = ""
    existing_txt: str = "version"


class QueueState:
    def __init__(self, path: Path):
        self.path = path
        self.jobs: list[Job] = []
        self.settings = {"model": "v4", "language": "auto", "existing_txt": "version"}
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.settings.update({key: data["settings"][key] for key in self.settings if key in data["settings"]})

    def save_settings(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps({
            "settings": self.settings,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(self.path)

    @property
    def batch(self) -> int:
        return self.jobs[-1].batch if self.jobs else 0

    def enqueue(self, paths: list[Path], model: str, language: str,
                durations: dict[Path, float] | None = None, *, existing_txt: str = "version") -> int:
        active = {
            (os.path.normcase(job.source), job.model, job.language)
            for job in self.jobs if job.state in ("queued", "running")
        }
        batch = self.batch if active else self.batch + 1
        count = 0
        for path in paths:
            source = str(path.resolve())
            key = (os.path.normcase(source), model, language)
            if key not in active:
                self.jobs.append(Job(source, model, language, batch, uuid.uuid4().hex,
                                     duration=(durations or {}).get(path, 0), existing_txt=existing_txt))
                active.add(key)
                count += 1
        return count

    def pending(self, loaded_model: str | None) -> list[Job]:
        groups: dict[str, list[Job]] = {}
        for job in self.jobs:
            if job.state == "queued":
                groups.setdefault(job.model, []).append(job)
        first = groups.pop(loaded_model, [])
        return [*first, *(job for jobs in groups.values() for job in jobs)]

    def batch_progress(self, current_fraction: float) -> tuple[float, int, int, int]:
        jobs = [job for job in self.jobs if job.batch == self.batch]
        known = [job.duration for job in jobs if job.duration > 0]
        estimated_duration = median(known) if known else 1
        complete = failed = 0
        addressed = total = 0.0
        for job in jobs:
            duration = job.duration or estimated_duration
            total += duration
            if job.state in ("done", "failed", "skipped"):
                complete += 1
                failed += job.state == "failed"
                addressed += duration
            elif job.state == "running":
                addressed += duration * current_fraction
        return (100 * addressed / total if total else 0), complete, len(jobs), failed


def worker_python(model: str) -> Path:
    python = Path(sys.executable).with_name("python.exe") if os.name == "nt" else Path(sys.executable)
    if model == "whisper":
        return python
    candidates = [python]
    try:
        result = subprocess.run(["uv", "tool", "dir"], check=True, capture_output=True,
                                encoding="utf-8", creationflags=CREATE_NO_WINDOW, timeout=5)
        tools_dir = Path(result.stdout.strip())
        if result.stdout.strip() and tools_dir.is_dir():
            executable = "Scripts/python.exe" if os.name == "nt" else "bin/python"
            candidates.extend(folder / executable for folder in sorted(tools_dir.iterdir()))
    except (OSError, subprocess.SubprocessError):
        pass
    modules = ("torch", "gigaam", "qwen_asr") if model == "qwen" else ("torch", "gigaam")
    probe = "import importlib.util,sys; sys.exit(not all(importlib.util.find_spec(m) for m in sys.argv[1:]))"
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            if subprocess.run([str(candidate), "-c", probe, *modules],
                              capture_output=True, creationflags=CREATE_NO_WINDOW,
                              timeout=5).returncode == 0:
                return candidate
        except (OSError, subprocess.TimeoutExpired):
            continue
    raise RuntimeError(f"Для {MODELS[model]} нужны пакеты {', '.join(modules)} в одном окружении. "
                       "Установите движок по разделу Qwen3-ASR и GigaAM в README.")


def worker_command(model: str) -> list[str]:
    return [str(worker_python(model)), "-u", "-m", "dialog_txt.asr_worker", model]


def worker_environment() -> dict[str, str]:
    return {**os.environ, "PYTHONIOENCODING": "utf-8", "DIALOG_QUEUE_PYTHON": sys.executable}


class ModelProcess:
    """A child process owns exactly one model and accepts multiple file requests."""

    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.model: str | None = None
        self.process: subprocess.Popen | None = None
        self.log: Path | None = None

    def _start(self, model: str):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log = self.log_dir / f"{model}.log"
        command = worker_command(model)
        with self.log.open("w", encoding="utf-8") as stderr:
            self.process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                text=True, encoding="utf-8", cwd=PROJECT_ROOT,
                env=worker_environment(),
                creationflags=CREATE_NO_WINDOW,
            )
        self.model = model

    def recognize(self, job: Job, on_progress, on_metadata) -> str | None:
        if job.existing_txt == "skip" and Path(job.source).with_suffix(".txt").exists():
            return None
        if self.process is None or self.process.poll() is not None or self.model != job.model:
            self.close()
            self._start(job.model)
        process = self.process
        try:
            process.stdin.write(json.dumps({**asdict(job), "report_metadata": True}, ensure_ascii=False) + "\n")
            process.stdin.flush()
            for line in process.stdout:
                if not line.startswith("ASR "):
                    continue
                event = json.loads(line[4:])
                if event["type"] == "progress":
                    on_progress(event["percent"], event["message"])
                elif event["type"] == "metadata":
                    on_metadata(event)
                elif event["type"] == "done":
                    return event["path"]
                else:
                    raise RuntimeError(event["message"])
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(f"Движок завершился. Журнал: {self.log}") from exc
        raise RuntimeError(f"Движок завершился. Журнал: {self.log}")

    def close(self):
        process, self.process = self.process, None
        self.model = None
        if process is None:
            return
        if process.poll() is None:
            process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=CREATE_NO_WINDOW)
                if process.poll() is None:
                    process.kill()
                process.wait()
        process.stdin.close()
        process.stdout.close()
