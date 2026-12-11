from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import traceback
import wave
from pathlib import Path

from .queue_engine import CREATE_NO_WINDOW, MODELS, audio_duration


def send(event_type: str, **fields):
    print("ASR " + json.dumps({"type": event_type, **fields}, ensure_ascii=False), flush=True)


def progress(percent: float, message: str):
    send("progress", percent=round(percent, 1), message=message)


def to_wav(source: Path, target: Path) -> float:
    try:
        duration = audio_duration(source)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        # Duration only drives the decoding progress bar. FFmpeg can still
        # read the audio, and the resulting WAV supplies the actual duration.
        duration = 0

    progress(1, "Читаю аудио")
    with subprocess.Popen([
        "ffmpeg", "-nostdin", "-v", "error", "-progress", "pipe:1", "-i", str(source),
        "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-rf64", "never", str(target),
    ], stdout=subprocess.PIPE, text=True, encoding="utf-8", creationflags=CREATE_NO_WINDOW) as process:
        for line in process.stdout:
            key, _, value = line.strip().partition("=")
            if key == "out_time_us" and duration > 0 and value != "N/A":
                progress(1 + 9 * min(1, int(value) / 1_000_000 / duration), "Читаю аудио")
        if process.wait():
            raise RuntimeError("FFmpeg не смог прочитать аудио. Подробности в журнале модели.")
    with wave.open(str(target), "rb") as audio_file:
        return audio_file.getnframes() / audio_file.getframerate()


def read_pcm(wav: Path, limit_seconds: int | None = None):
    import numpy as np

    with wave.open(str(wav), "rb") as audio_file:
        limit = limit_seconds * audio_file.getframerate() if limit_seconds else audio_file.getnframes()
        samples = audio_file.readframes(limit)
    return np.frombuffer(samples, dtype="<i2").astype(np.float32) / 32768


def detect_language(wav: Path) -> str:
    python = Path(os.getenv("DIALOG_QUEUE_PYTHON", sys.executable))
    if os.name == "nt" and python.name.lower() == "pythonw.exe":
        python = python.with_name("python.exe")
    process = subprocess.run(
        [str(python), "-m", "dialog_txt.asr_worker", "--detect-language", str(wav)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=CREATE_NO_WINDOW, timeout=120,
    )
    language = process.stdout.strip()
    if process.returncode or language not in ("ru", "en"):
        print(process.stderr, file=sys.stderr)
        raise RuntimeError("Не удалось определить язык. Укажите ru или en для записи.")
    return language


def language_from_audio(wav: Path) -> str:
    from faster_whisper import WhisperModel

    detector = WhisperModel("tiny", device="cpu", compute_type="int8")
    audio = read_pcm(wav, limit_seconds=90)
    if not audio.size:
        return "ru"
    _, _, probabilities = detector.detect_language(audio=audio, language_detection_segments=3)
    return max((code for code, _ in probabilities if code in ("ru", "en")),
               key=dict(probabilities).__getitem__)


class Recognizer:
    def __init__(self, key: str):
        self.key = key
        self.model = None
        self.vad = None
        self.device = None
        self.requested_device = os.getenv("DIALOG_QUEUE_DEVICE", "auto").lower()

    def load(self):
        if self.key == "whisper":
            import ctranslate2

            cuda = ctranslate2.get_cuda_device_count() > 0
            self.load_whisper("cuda" if self.requested_device == "cuda" or
                              (self.requested_device == "auto" and cuda) else "cpu")
            return

        import gigaam
        import torch

        cuda = torch.cuda.is_available()
        device = "cuda" if self.requested_device == "cuda" or (self.requested_device == "auto" and cuda) else "cpu"
        self.device = torch.device(device)
        if self.key == "qwen":
            from qwen_asr import Qwen3ASRModel

            model = Qwen3ASRModel.from_pretrained(
                "Qwen/Qwen3-ASR-1.7B", device_map=str(self.device),
                dtype=torch.bfloat16 if cuda and device == "cuda" else torch.float32,
                max_inference_batch_size=1, max_new_tokens=512,
                local_files_only=True,
            )
        else:
            model_id = "v4_rnnt" if self.key == "v4" else "multilingual_v2_rnnt"
            model = gigaam.load_model(model_id, device=str(self.device))
        self.vad = gigaam.load_model("vad", device=str(self.device))
        self.model = model

    def load_whisper(self, device: str):
        from faster_whisper import WhisperModel

        self.device = device
        self.model = WhisperModel("large-v3", device=device,
                                  compute_type="int8_float16" if device == "cuda" else "int8")

    def recognize(self, wav: Path, seconds: float, language: str) -> list[tuple[float, float, str]]:
        if self.model is None:
            progress(11, f"Загружаю {MODELS[self.key]}")
            try:
                self.load()
            except RuntimeError as exc:
                if self.key != "whisper" or self.device != "cuda" or self.requested_device != "auto":
                    raise
                print(f"CUDA initialization failed: {exc}", file=sys.stderr)
                progress(11, "Загружаю Faster-Whisper на CPU")
                self.load_whisper("cpu")
        if not seconds:
            return []
        if self.key == "whisper":
            return self.recognize_whisper(wav, seconds, language)
        return self.recognize_segments(wav, seconds, language)

    def recognize_whisper(self, wav: Path, seconds: float, language: str) -> list[tuple[float, float, str]]:
        audio = read_pcm(wav)
        result = []
        for attempt in range(2):
            progress(15, f"Распознаю · {str(self.device).upper()}")
            try:
                segments, _ = self.model.transcribe(audio, language=language, vad_filter=True)
                for segment in segments:
                    result.append((segment.start, segment.end, segment.text))
                    progress(15 + 83 * min(1, segment.end / seconds), f"Распознаю · {str(self.device).upper()}")
                return result
            except RuntimeError as exc:
                if attempt or self.device != "cuda" or self.requested_device != "auto":
                    raise
                print(f"CUDA inference failed: {exc}", file=sys.stderr)
            result.clear()
            self.model = None
            progress(15, "Повторяю распознавание на CPU")
            self.load_whisper("cpu")
        return result

    def recognize_segments(self, wav: Path, seconds: float, language: str) -> list[tuple[float, float, str]]:
        import torch
        from gigaam.vad_utils import segment_audio_file

        progress(15, "Нахожу речь")
        chunks, boundaries = segment_audio_file(
            str(wav), 16000, device=self.device, strict_limit_duration=30,
            vad=lambda audio: self.vad.speech_probs(audio).numpy(),
        )
        result = []
        with torch.inference_mode():
            for chunk, (start, end) in zip(chunks, boundaries, strict=True):
                if self.key == "qwen":
                    text = self.model.transcribe(
                        audio=(chunk.numpy(), 16000), language={"ru": "Russian", "en": "English"}[language],
                    )[0].text
                else:
                    # This is the same forward/decode path as transcribe_longform
                    # with batch size 1, exposing progress at each VAD boundary.
                    signal = chunk.unsqueeze(0).to(self.device, dtype=torch.float32)
                    lengths = torch.tensor([chunk.numel()], dtype=torch.long, device=self.device)
                    encoded, encoded_lengths = self.model(signal, lengths, language)
                    text = self.model._decode(encoded, encoded_lengths, lengths, False)["e2e"][0][0]
                result.append((float(start), float(end), text))
                progress(15 + 83 * min(1, end / seconds), f"Распознаю · {str(self.device).upper()}")
        return result


def write_transcript(job: dict, source: Path, parts: list[str]) -> Path | None:
    output = source.with_suffix(".txt")
    policy = job.get("existing_txt", "version")
    text = "\n".join(part.strip() for part in parts if part.strip())
    temp = source.parent / f".{job['id']}.part"
    try:
        temp.write_text(text + "\n" if text else "", encoding="utf-8")
        if policy == "overwrite":
            return temp.replace(output)
        version = 1
        while True:
            try:
                if os.name == "nt":
                    temp.rename(output)
                else:
                    output.hardlink_to(temp)
                return output
            except FileExistsError:
                if policy == "skip":
                    return None
                version += 1
                output = source.with_name(f"{source.stem}_v{version}.txt")
    finally:
        temp.unlink(missing_ok=True)


def main():
    recognizer = Recognizer(sys.argv[1])
    for line in sys.stdin:
        try:
            job = json.loads(line)
            source = Path(job["source"])
            if not source.is_file():
                raise FileNotFoundError(f"Файл не найден: {source}")
            with tempfile.TemporaryDirectory(prefix="dialog-asr-") as directory:
                wav = Path(directory) / "audio.wav"
                duration = to_wav(source, wav)
                if job.get("report_metadata"):
                    send("metadata", duration=duration)
                language = job["language"]
                if language == "auto":
                    progress(10, "Определяю язык")
                    language = detect_language(wav)
                    if job.get("report_metadata"):
                        send("metadata", language=language)
                segments = recognizer.recognize(wav, duration, language)
            if job.get("segments_only"):
                send("done", segments=segments, device=str(recognizer.device))
                continue
            progress(99, "Сохраняю TXT")
            output = write_transcript(job, source, [text for _, _, text in segments])
            send("done", path=str(output) if output is not None else None)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            send("error", message=str(exc))


if __name__ == "__main__":
    if sys.argv[1] == "--detect-language":
        print(language_from_audio(Path(sys.argv[2])))
    else:
        main()
