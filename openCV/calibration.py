import cv2
import numpy as np
import csv
import time
from pathlib import Path

# ===== ПАПКА/ВЫХОД =====
VIDEO_DIR = Path("test video")
OUTPUT_CSV = "laser_technical.csv"

# ===== ПАРАМЕТРЫ =====
FRAME_STRIDE = 1
CENTER_ROI_FRAC = 0.40

MIN_MASK_PIXELS = 200
JUMP_PX = 12
MIN_STABLE_FRAMES_EVENT = 2
MAX_GAP_FRAMES = 1

IGNORE_TOP_PX = 150   # сколько пикселей сверху игнорировать
# ===== ExG (2G - R - B) =====
EXG_THR = 60
EXG_G_MIN = 60


def safe_stats(arr):
    if len(arr) == 0:
        return (np.nan, np.nan, np.nan, np.nan, np.nan)
    a = np.array(arr, dtype=float)
    return (
        float(np.median(a)),
        float(np.mean(a)),
        float(np.std(a)),
        float(np.min(a)),
        float(np.max(a)),
    )


def mask_exg(roi_bgr):
    b = roi_bgr[:, :, 0].astype(np.int16)
    g = roi_bgr[:, :, 1].astype(np.int16)
    r = roi_bgr[:, :, 2].astype(np.int16)
    exg = 2 * g - r - b
    m = (g >= EXG_G_MIN) & (exg >= EXG_THR)
    return (m.astype(np.uint8) * 255), exg


def process_video(video_path: Path, rows: list):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[SKIP] Не удалось открыть видео: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    frame_id = 0

    # Сегментация событий (ON/OFF) по ExG
    laser_on = False
    event_id = 0
    event_start_frame = None
    event_start_time = None
    gap_frames = 0

    # Буферы события
    y_values = []
    mask_counts = []
    stable_frames = 0
    frames_used = 0
    last_y = None
    band_values = []
    y10_values = []
    y90_values = []
    y_weighted_values = []
    # Метаданные ROI (в CSV)
    roi_x0 = 0
    roi_x1 = 0

    def reset_event_buffers():
        nonlocal y_values, mask_counts, stable_frames, frames_used, last_y
        nonlocal band_values, y10_values, y90_values, y_weighted_values

        y_values = []
        mask_counts = []
        band_values = []
        y10_values = []
        y90_values = []
        y_weighted_values = []

        stable_frames = 0
        frames_used = 0
        last_y = None

    def finalize_event(event_end_frame, event_end_time):
        # Валидация события: должно быть хотя бы N стабильных кадров
        if stable_frames < MIN_STABLE_FRAMES_EVENT:
            return

        duration = event_end_time - event_start_time

        y_med, y_mean, y_std, y_min, y_max = safe_stats(y_values)
        m_med, m_mean, m_std, m_min, m_max = safe_stats(mask_counts)
        band_med, band_mean, band_std, band_min, band_max = safe_stats(band_values)
        y10_med, y10_mean, y10_std, y10_min, y10_max = safe_stats(y10_values)
        y90_med, y90_mean, y90_std, y90_min, y90_max = safe_stats(y90_values)
        yw_med, yw_mean, yw_std, yw_min, yw_max = safe_stats(y_weighted_values)
        rows.append([
            video_path.name,
            event_id,
            event_start_time, event_end_time, duration,
            event_start_frame, event_end_frame,
            frames_used, stable_frames,
            y_med, y_mean, y_std, y_min, y_max,
            yw_med, yw_mean, yw_std, yw_min, yw_max,
            band_med, band_mean, band_std, band_min, band_max,
            y10_med, y10_mean, y10_std, y10_min, y10_max,
            y90_med, y90_mean, y90_std, y90_min, y90_max,
            m_med, m_mean, m_std, m_min, m_max,
            FRAME_STRIDE, CENTER_ROI_FRAC, roi_x0, roi_x1,
            MIN_MASK_PIXELS, JUMP_PX, MAX_GAP_FRAMES,
            EXG_THR, EXG_G_MIN
        ])

        print(
            f"[{video_path.name}] event #{event_id}: start={event_start_time:.3f}s end={event_end_time:.3f}s "
            f"dur={duration:.3f}s | y_med={y_med:.3f}px frames_used={frames_used} stable={stable_frames}"
        )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        if frame_id % FRAME_STRIDE != 0:
            continue

        t = frame_id / fps

        h, w = frame.shape[:2]
        roi_w = int(w * CENTER_ROI_FRAC)
        roi_x0 = (w - roi_w) // 2
        roi_x1 = roi_x0 + roi_w
        roi = frame[:, roi_x0:roi_x1]

        # --- ExG детект ---
        # --- ExG детект ---
        m, exg = mask_exg(roi)

        # игнорируем верхнюю часть кадра
        cut = min(IGNORE_TOP_PX, m.shape[0])
        m[:cut, :] = 0

        ys, xs = np.where(m > 0)
        mask_count = int(len(ys))
        detected = mask_count > MIN_MASK_PIXELS

        if detected:
            if not laser_on:
                laser_on = True
                event_id += 1
                event_start_frame = frame_id
                event_start_time = t
                gap_frames = 0
                reset_event_buffers()

            gap_frames = 0

            mask_counts.append(mask_count)
            # --- диагностика толщины полосы (в пикселях) ---
            y10 = float(np.percentile(ys, 10))
            y90 = float(np.percentile(ys, 90))
            band = y90 - y10

            y10_values.append(y10)
            y90_values.append(y90)
            band_values.append(band)

            # --- центр по яркости (ExG), чтобы меньше зависеть от толщины ---
            w = exg[ys, xs].astype(np.float32)
            np.maximum(w, 0, out=w)
            w_sum = float(w.sum())
            if w_sum > 0:
                y_weighted = float((ys.astype(np.float32) * w).sum() / w_sum)
            else:
                y_weighted = float(np.median(ys))  # fallback

            y_weighted_values.append(y_weighted)
            # позиция линии в кадре (robust)
            y = float(np.median(ys))

            if (last_y is None) or (abs(y - last_y) <= JUMP_PX):
                y_values.append(y)
                stable_frames += 1

            frames_used += 1
            last_y = y

        else:
            if laser_on:
                gap_frames += 1
                if gap_frames <= MAX_GAP_FRAMES:
                    continue

                laser_on = False
                event_end_frame = frame_id - gap_frames
                event_end_time = event_end_frame / fps
                finalize_event(event_end_frame, event_end_time)

    cap.release()

    # Закрытие события, если видео кончилось на ON
    if laser_on:
        event_end_frame = frame_id
        event_end_time = event_end_frame / fps
        finalize_event(event_end_frame, event_end_time)


def main():
    start_exec = time.time()
    rows = []

    videos = sorted(VIDEO_DIR.glob("*.mp4"))
    if not videos:
        raise RuntimeError(f"В папке '{VIDEO_DIR}' не найдено mp4 файлов")

    print(f"Найдено видео: {len(videos)}")
    for vp in videos:
        print(f"--- Processing: {vp.name}")
        process_video(vp, rows)

    with open(OUTPUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "video_file",
            "event_id",
            "start_time_s", "end_time_s", "duration_s",
            "start_frame", "end_frame",
            "frames_used", "stable_frames",

            "laser_y_median_px", "laser_y_mean_px", "laser_y_std_px", "laser_y_min_px", "laser_y_max_px",

            "laser_y_weighted_median_px", "laser_y_weighted_mean_px", "laser_y_weighted_std_px",
            "laser_y_weighted_min_px", "laser_y_weighted_max_px",

            "laser_band_median_px", "laser_band_mean_px", "laser_band_std_px", "laser_band_min_px", "laser_band_max_px",
            "laser_y10_median_px", "laser_y10_mean_px", "laser_y10_std_px", "laser_y10_min_px", "laser_y10_max_px",
            "laser_y90_median_px", "laser_y90_mean_px", "laser_y90_std_px", "laser_y90_min_px", "laser_y90_max_px",

            "mask_pixels_median", "mask_pixels_mean", "mask_pixels_std", "mask_pixels_min", "mask_pixels_max",

            "frame_stride", "center_roi_frac", "roi_x0", "roi_x1",
            "min_mask_pixels", "jump_px", "max_gap_frames",
            "exg_thr", "exg_g_min"
        ])
        w.writerows(rows)

    end_exec = time.time()
    print("\nГотово.")
    print("Файл:", OUTPUT_CSV)
    print("Событий записано:", len(rows))
    print("Время выполнения:", round(end_exec - start_exec, 2), "сек")


if __name__ == "__main__":
    main()