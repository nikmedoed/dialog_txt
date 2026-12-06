import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

QWEN = "Qwen/Qwen3-ASR-1.7B"
MODELS = {"multilingual": "multilingual_v2_rnnt", "v4": "v4_rnnt"}


def recognize(args, wav, device):
    if args.model == "qwen":
        from qwen_asr import Qwen3ASRModel
        from gigaam.vad_utils import segment_audio_file
        import torch

        model = Qwen3ASRModel.from_pretrained(
            QWEN, device_map=device,
            dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
            max_inference_batch_size=1, max_new_tokens=512,
            local_files_only=not args.download,
        )
        audio, boundaries = segment_audio_file(
            str(wav), 16000, device=torch.device(device), strict_limit_duration=30,
        )
        for chunk, (start, end) in zip(audio, boundaries, strict=True):
            text = model.transcribe(audio=(chunk.numpy(), 16000), language="English")[0].text
            yield {"start": start, "end": end, "text": text}
    else:
        import gigaam

        model = gigaam.load_model(MODELS[args.model], device=device, language="ru")
        result = model.transcribe_longform(str(wav), fr_batch_size=1, language="ru")
        for segment in result["e2e"].segments:
            yield {"start": segment.start, "end": segment.end, "text": segment.text}


def main():
    parser = argparse.ArgumentParser(description="Offline transcription of a local audio or video file")
    parser.add_argument("model", choices=["qwen", *MODELS])
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="Transcript path (.txt); a .json with segments is also written")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--download", action="store_true", help="Allow Qwen to download model files")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    output = args.output or args.input.with_name(f"{args.input.stem}.{args.model}.txt")
    if output.suffix.lower() != ".txt":
        parser.error("Output path must end in .txt")
    metadata = output.with_suffix(".json")
    if any(path.resolve() == args.input.resolve() for path in (output, metadata)):
        parser.error("Output path would overwrite the input")
    output.parent.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    import torch

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    started = perf_counter()
    print(f"Model: {args.model} | device: {device}", flush=True)
    with tempfile.TemporaryDirectory(prefix="local-asr-") as directory:
        wav = Path(directory) / "audio.wav"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(args.input.resolve()),
             "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
            check=True,
        )
        segments = list(recognize(args, wav, device))

    elapsed = round(perf_counter() - started, 2)
    output.write_text("\n".join(segment["text"] for segment in segments) + "\n", encoding="utf-8")
    metadata.write_text(
        json.dumps({"model": args.model, "device": device, "elapsed_seconds": elapsed, "segments": segments},
                   ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"{len(segments)} segments in {elapsed:.1f}s. {output}")


if __name__ == "__main__":
    main()
