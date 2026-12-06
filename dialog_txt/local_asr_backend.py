from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
from pathlib import Path

from .models import TranscriptSegment, TranscriptionCancelled


def recognize_track(
    audio_path: Path,
    model: str,
    device: str,
    speaker: str,
    cancel_event: threading.Event,
) -> tuple[list[TranscriptSegment], str]:
    if cancel_event.is_set():
        raise TranscriptionCancelled()
    executable = shutil.which("local-asr")
    if not executable or not shutil.which("ffmpeg"):
        raise RuntimeError("local-asr and ffmpeg must be available in PATH on the transcription machine. See README.")

    with tempfile.TemporaryDirectory(prefix="dialog-txt-local-asr-") as work_dir:
        output = Path(work_dir) / "track.txt"
        log_path = Path(work_dir) / "process.log"
        command = [
            executable, model, str(audio_path.resolve()), "-o", str(output),
            "--device", "cuda" if device == "gpu" else device,
        ]
        with log_path.open("wb") as log, subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            start_new_session=os.name != "nt",
        ) as process:
            while process.poll() is None:
                if cancel_event.wait(0.2):
                    if os.name == "nt":
                        # The uv launcher runs Python as a child process.
                        stopped = subprocess.run(
                            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NO_WINDOW,
                        )
                        if stopped.returncode and process.poll() is None:
                            process.kill()
                    else:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    raise TranscriptionCancelled()
        if cancel_event.is_set():
            raise TranscriptionCancelled()
        if process.returncode:
            details = log_path.read_text(encoding="utf-8", errors="replace").strip()
            raise RuntimeError(f"local-asr ({model}) exited with code {process.returncode}:\n{details[-4000:]}")

        result = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
        segments = [
            TranscriptSegment(float(item["start"]), float(item["end"]), speaker, item["text"].strip())
            for item in result["segments"] if item["text"].strip()
        ]
        return segments, result["device"]
