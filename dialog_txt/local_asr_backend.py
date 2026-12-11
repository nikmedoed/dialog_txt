from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
from pathlib import Path

from .mode_launcher import PROJECT_ROOT
from .queue_engine import worker_command, worker_environment
from .models import TranscriptSegment, TranscriptionCancelled


def recognize_track(
    audio_path: Path,
    model: str,
    device: str,
    speaker: str,
    cancel_event: threading.Event,
    *,
    language: str,
) -> tuple[list[TranscriptSegment], str]:
    if cancel_event.is_set():
        raise TranscriptionCancelled()
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg must be available in PATH on the transcription machine.")

    with tempfile.TemporaryDirectory(prefix="dialog-txt-local-asr-") as work_dir:
        request = Path(work_dir) / "request.json"
        output = Path(work_dir) / "events.log"
        log_path = Path(work_dir) / "process.log"
        request.write_text(json.dumps({
            "source": str(audio_path.resolve()), "language": language, "segments_only": True,
        }) + "\n", encoding="utf-8")
        env = worker_environment()
        env["DIALOG_QUEUE_DEVICE"] = "cuda" if device == "gpu" else device
        with request.open("rb") as stdin, output.open("wb") as stdout, log_path.open("wb") as log, subprocess.Popen(
            worker_command(model), stdin=stdin, stdout=stdout, stderr=log,
            cwd=PROJECT_ROOT, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            start_new_session=os.name != "nt",
        ) as process:
            while process.poll() is None:
                if cancel_event.wait(0.2):
                    if os.name == "nt":
                        # The worker may still be running FFmpeg.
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
        for line in output.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.startswith("ASR "):
                continue
            result = json.loads(line[4:])
            if result["type"] == "error":
                raise RuntimeError(result["message"])
            if result["type"] == "done" and process.returncode == 0:
                return [
                    TranscriptSegment(start, end, speaker, text.strip())
                    for start, end, text in result["segments"] if text.strip()
                ], result["device"]
        details = log_path.read_text(encoding="utf-8", errors="replace").strip()
        raise RuntimeError(f"ASR ({model}) exited with code {process.returncode}:\n{details[-4000:]}")
