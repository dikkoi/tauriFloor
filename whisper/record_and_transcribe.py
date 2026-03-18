import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
import tempfile
import time

from faster_whisper import WhisperModel


SAMPLE_RATE = 16000


def record_audio():
    print("Нажми Enter чтобы начать запись...")
    input()

    print("Запись... Нажми Enter чтобы остановить")
    recording = []

    def callback(indata, frames, time, status):
        recording.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback):
        input()

    audio = np.concatenate(recording, axis=0)
    # ВАЖНО
    audio = audio.astype(np.float32)
    audio = audio / np.max(np.abs(audio))
    return audio


def main():
    audio = record_audio()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        write(f.name, SAMPLE_RATE, audio)
        wav_path = f.name

    print("Обрабатываю...")

    # 👉 выбираем модель
    model = WhisperModel(
        "small",          # можно "small"
        device="cuda",    # потом можно "cuda"
        compute_type="float16"  # важно для скорости на CPU
    )

    segments, info = model.transcribe(
    wav_path,
    language="ru",
    beam_size=5,
    best_of=5,
    vad_filter=True,  # Убирает мусор и тишину, помогает не терять слова
    vad_parameters=dict(min_silence_duration_ms=500),
    temperature=0
)

    t0 = time.perf_counter()

    full_text = ""
    for segment in segments:
        print(f"[{segment.start:.2f} - {segment.end:.2f}] {segment.text}")
        full_text += segment.text + " "

    t1 = time.perf_counter()

    elapsed = t1 - t0
    audio_duration = len(audio) / SAMPLE_RATE
    ratio = elapsed / audio_duration if audio_duration > 0 else 0

    print("\n=== ВРЕМЯ ===")
    print(f"Обработка заняла: {elapsed:.2f} сек")
    print(f"Длина аудио: {audio_duration:.2f} сек")
    print(f"Коэффициент realtime: x{ratio:.2f}")


if __name__ == "__main__":
    main()