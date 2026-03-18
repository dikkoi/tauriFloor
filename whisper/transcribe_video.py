import json
import sys
import subprocess
from pathlib import Path
import time
import logging
import warnings


import torch
from transformers import pipeline

logging.getLogger("transformers").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

import warnings
warnings.filterwarnings("ignore")

def extract_audio_if_needed(input_path: Path) -> Path:
    video_ext = [".mp4", ".mov", ".mkv", ".avi"]

    if input_path.suffix.lower() not in video_ext:
        return input_path

    wav_path = input_path.with_suffix(".wav")

    print("Извлекаю аудио через ffmpeg...")

    subprocess.run([
        "ffmpeg",
        "-i", str(input_path),
        "-ac", "1",
        "-ar", "16000",
        str(wav_path),
        "-y"
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if not wav_path.exists():
        print("Ошибка: ffmpeg не смог создать wav")
        sys.exit(1)

    return wav_path


def main():
    t_total_0 = time.perf_counter()
    if len(sys.argv) < 2:
        print("Использование: python transcribe_video.py <video_or_audio_file>")
        sys.exit(1)

    input_path = Path(sys.argv[1])
    if not input_path.exists():
        print(f"Файл не найден: {input_path}")
        sys.exit(1)

    t_ffmpeg_0 = time.perf_counter()
    audio_path = extract_audio_if_needed(input_path)
    t_ffmpeg_1 = time.perf_counter()

    model_name = "openai/whisper-small"

    device = 0 if torch.cuda.is_available() else -1
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32


    # проверю что все через видео карту делается
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    t_model_0 = time.perf_counter()
    pipe = pipeline(
        task="automatic-speech-recognition",
        model=model_name,
        dtype=torch_dtype,
        device=device,
        chunk_length_s=30,
        ignore_warning=True
    )
    t_model_1 = time.perf_counter()
    # 👉 ТАЙМЕР ТОЛЬКО ВОКРУГ pipe()
    t0 = time.perf_counter()

    result = pipe(
        str(audio_path),
        return_timestamps=True,
        generate_kwargs={
            "task": "transcribe",
            "language": "russian",
        },
    )

    t1 = time.perf_counter()

    chunks = []
    for chunk in result.get("chunks", []):
        text = (chunk.get("text") or "").strip()
        ts = chunk.get("timestamp")
        if not ts or len(ts) != 2:
            continue

        start, end = ts
        chunks.append({
            "text": text,
            "start": round(float(start), 2) if start is not None else None,
            "end": round(float(end), 2) if end is not None else None,
        })

    output = {
        "source": str(input_path),
        "full_text": result.get("text", "").strip(),
        "chunks": chunks,
    }

    out_path = input_path.with_suffix(input_path.suffix + ".json")
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    # 👉 ДЛИТЕЛЬНОСТЬ БЕЗ wave (через ffmpeg)
    duration = 0
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration", "-of",
             "default=noprint_wrappers=1:nokey=1", str(audio_path)],
            capture_output=True,
            text=True
        )
        duration = float(probe.stdout.strip())
    except:
        duration = 0

    elapsed = t1 - t0
    ratio = elapsed / duration if duration > 0 else 0

    

    t_total_1 = time.perf_counter()

    print("\n=== ДЕТАЛИ ===")
    print(f"ffmpeg: {t_ffmpeg_1 - t_ffmpeg_0:.2f} сек")
    print(f"load model: {t_model_1 - t_model_0:.2f} сек")
    print(f"inference: {t1 - t0:.2f} сек")
    print(f"TOTAL: {t_total_1 - t_total_0:.2f} сек")
    print("\n=== ВРЕМЯ ===")
    print(f"Обработка заняла: {elapsed:.2f} сек")
    print(f"Длина аудио: {duration:.2f} сек")
    print(f"Коэффициент realtime: x{ratio:.2f}")

    print(f"\nГотово: {out_path}")


if __name__ == "__main__":
    main()