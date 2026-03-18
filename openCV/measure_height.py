import cv2
import numpy as np
import csv
import time
from pathlib import Path

# ============ ВХОД / ВЫХОД ============
VIDEO_DIR = "videos"
OUTPUT_MEASUREMENTS = "laser_measurements.csv"
OUTPUT_TECHNICAL = "laser_status.csv"

# ============ КАЛИБРОВКА ============
mm_per_px = 0.217
OFFSET_MM = -56.2   # теперь реально используется

# ============ СЕТКА ============
STEP_CM = 20

# ============ ОПТИМИЗАЦИЯ ============
FRAME_STRIDE = 1
CENTER_ROI_FRAC = 0.40

# ============ ДЕТЕКТ ============
MIN_MASK_PIXELS = 200
EXG_THRESHOLD = 60
MIN_G = 60
IGNORE_TOP_PX = 150

# ============ ЛОГИКА СОБЫТИЯ ============
MAX_GAP_FRAMES = 1          # сколько пустых кадров допускаем внутри события
MIN_EVENT_FRAMES = 1        # минимальная длина попытки, чтобы вообще считать её попыткой

# ============ ЛОГИКА СТАБИЛЬНОГО ХВОСТА ============
JUMP_PX = 12                # допуск по вертикали между соседними кадрами
MIN_STABLE_FRAMES = 2       # минимальная длина стабильной серии
USE_WEIGHTED_Y = True       # True = центр по ExG, False = обычная медиана по ys

# -----------------------------------------------------------------------------

def mask_exg(roi_bgr):
    b = roi_bgr[:, :, 0].astype(np.int16)
    g = roi_bgr[:, :, 1].astype(np.int16)
    r = roi_bgr[:, :, 2].astype(np.int16)
    exg = 2 * g - r - b
    mask = ((g >= MIN_G) & (exg >= EXG_THRESHOLD)).astype(np.uint8) * 255
    return mask, exg


def calc_frame_features(mask, exg):
    ys, xs = np.where(mask > 0)
    mask_count = int(len(ys))
    if mask_count == 0:
        return None

    y_med = float(np.median(ys))
    y10 = float(np.percentile(ys, 10))
    y90 = float(np.percentile(ys, 90))
    band = y90 - y10

    w = exg[ys, xs].astype(np.float32)
    np.maximum(w, 0, out=w)
    w_sum = float(w.sum())

    if w_sum > 0:
        y_weighted = float((ys.astype(np.float32) * w).sum() / w_sum)
    else:
        y_weighted = y_med

    return {
        "mask_count": mask_count,
        "y_med": y_med,
        "y_weighted": y_weighted,
        "y10": y10,
        "y90": y90,
        "band": band,
    }


def finalize_attempt(
    row_idx,
    col_idx,
    x_cm,
    y_cm,
    event_meta,
    last_good_segment,
    results,
    technical_results,
):
    """
    Каждое событие ON->OFF занимает колонку.
    Если последняя стабильная серия годная -> пишем число.
    Иначе -> MISS.
    """
    if event_meta["frames_detected"] < MIN_EVENT_FRAMES:
        # Слишком короткий шум, не считаем это полноценной попыткой.
        return False

    if last_good_segment is None or len(last_good_segment["ys"]) < MIN_STABLE_FRAMES:
        results.append([row_idx, col_idx, x_cm, y_cm, "MISS"])

        reason = event_meta["fail_reason"]
        if not reason:
            reason = "NO_STABLE"

        tech = (
            f"{reason}"
            f" | ev={event_meta['frames_detected']}f"
            f" | st=0f"
            f" | mask~{event_meta['mask_median']}"
        )
        technical_results.append([row_idx, col_idx, x_cm, y_cm, tech])
        return True

    ys_for_measure = last_good_segment["ys"]
    y_px = float(np.median(ys_for_measure))
    height_mm = round(y_px * mm_per_px + OFFSET_MM, 1)

    results.append([row_idx, col_idx, x_cm, y_cm, height_mm])

    tech = (
        f"OK"
        f" | y={y_px:.1f}px"
        f" | st={len(ys_for_measure)}f"
        f" | ev={event_meta['frames_detected']}f"
        f" | band~{last_good_segment['band_median']:.1f}"
        f" | mask~{last_good_segment['mask_median']}"
    )
    technical_results.append([row_idx, col_idx, x_cm, y_cm, tech])
    return True


def build_grid(records, step_cm):
    """
    records: [row_idx, col_idx, x_cm, y_cm, value]
    Возвращает прямоугольную матрицу как в вашем старом CSV.
    """
    matrix = {}
    row_to_y = {}
    col_to_x = {}
    max_row = -1
    max_col = -1

    for r_i, c_i, x_cm, y_cm, value in records:
        matrix.setdefault(r_i, {})[c_i] = value
        row_to_y[r_i] = y_cm
        col_to_x[c_i] = x_cm
        max_row = max(max_row, r_i)
        max_col = max(max_col, c_i)

    return matrix, row_to_y, col_to_x, max_row, max_col


def write_grid_csv(path, records, step_cm):
    matrix, row_to_y, col_to_x, max_row, max_col = build_grid(records, step_cm)

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)

        if max_col < 0:
            writer.writerow(["", ""])
            writer.writerow(["y_cm", "row_idx"])
            return

        header_x = ["", ""] + [col_to_x.get(c, c * step_cm) for c in range(max_col + 1)]
        header_cols = ["y_cm", "row_idx"] + [c for c in range(max_col + 1)]

        writer.writerow(header_x)
        writer.writerow(header_cols)

        for r in range(max_row + 1):
            y_cm = row_to_y.get(r, r * step_cm)
            row = [y_cm, r]
            for c in range(max_col + 1):
                row.append(matrix.get(r, {}).get(c, ""))
            writer.writerow(row)


def main():
    start_exec = time.time()

    video_files = sorted(Path(VIDEO_DIR).glob("*.mp4"))
    if not video_files:
        raise FileNotFoundError(f"В папке '{VIDEO_DIR}' не найдено .mp4 файлов")

    results = []           # [row_idx, col_idx, x_cm, y_cm, height_mm or MISS]
    technical_results = [] # [row_idx, col_idx, x_cm, y_cm, tech_string]

    total_attempts = 0
    total_ok = 0
    total_miss = 0

    for row_idx, video_path in enumerate(video_files):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Не удалось открыть: {video_path}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0

        frame_id = 0
        col_idx = 0

        # Состояние события ON/OFF
        laser_on = False
        gap_frames = 0

        # Метаданные всей попытки
        event_meta = None

        # Текущая стабильная серия
        current_segment = None

        # Последняя завершённая или текущая лучшая стабильная серия
        last_good_segment = None

        def reset_event_state():
            nonlocal gap_frames, event_meta, current_segment, last_good_segment
            gap_frames = 0
            event_meta = {
                "start_frame": None,
                "end_frame": None,
                "frames_detected": 0,
                "mask_counts": [],
                "fail_reason": "",
            }
            current_segment = {
                "ys": [],
                "mask_counts": [],
                "bands": [],
                "last_y": None,
            }
            last_good_segment = None

        def flush_current_segment_to_last_good():
            nonlocal current_segment, last_good_segment
            if len(current_segment["ys"]) >= MIN_STABLE_FRAMES:
                last_good_segment = {
                    "ys": current_segment["ys"][:],
                    "mask_median": int(round(np.median(current_segment["mask_counts"]))) if current_segment["mask_counts"] else 0,
                    "band_median": float(np.median(current_segment["bands"])) if current_segment["bands"] else float("nan"),
                }

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_id += 1
            if frame_id % FRAME_STRIDE != 0:
                continue

            h, w = frame.shape[:2]
            roi_w = int(w * CENTER_ROI_FRAC)
            x0 = (w - roi_w) // 2
            x1 = x0 + roi_w
            roi = frame[:, x0:x1]

            mask, exg = mask_exg(roi)
            mask = cv2.medianBlur(mask, 5)

            cut = min(IGNORE_TOP_PX, mask.shape[0])
            mask[:cut, :] = 0

            feat = calc_frame_features(mask, exg)
            laser_detected = feat is not None and feat["mask_count"] > MIN_MASK_PIXELS

            if laser_detected:
                y_now = feat["y_weighted"] if USE_WEIGHTED_Y else feat["y_med"]

                if not laser_on:
                    laser_on = True
                    reset_event_state()
                    event_meta["start_frame"] = frame_id

                gap_frames = 0
                event_meta["frames_detected"] += 1
                event_meta["mask_counts"].append(feat["mask_count"])

                # Проверяем, продолжает ли кадр текущую стабильную серию
                if current_segment["last_y"] is None:
                    current_segment["ys"].append(y_now)
                    current_segment["mask_counts"].append(feat["mask_count"])
                    current_segment["bands"].append(feat["band"])
                    current_segment["last_y"] = y_now
                else:
                    if abs(y_now - current_segment["last_y"]) <= JUMP_PX:
                        current_segment["ys"].append(y_now)
                        current_segment["mask_counts"].append(feat["mask_count"])
                        current_segment["bands"].append(feat["band"])
                        current_segment["last_y"] = y_now
                    else:
                        # Старая стабильная серия закончилась. Сохраняем её, если она была годной.
                        flush_current_segment_to_last_good()

                        # Начинаем новую серию с текущего кадра.
                        current_segment = {
                            "ys": [y_now],
                            "mask_counts": [feat["mask_count"]],
                            "bands": [feat["band"]],
                            "last_y": y_now,
                        }

            else:
                if laser_on:
                    gap_frames += 1
                    if gap_frames <= MAX_GAP_FRAMES:
                        continue

                    # Событие завершается
                    laser_on = False
                    event_meta["end_frame"] = frame_id - gap_frames

                    # Текущая серия перед выключением — самая важная, сохраняем её последней
                    flush_current_segment_to_last_good()

                    x_cm = col_idx * STEP_CM
                    y_cm = row_idx * STEP_CM

                    if event_meta["mask_counts"]:
                        event_meta["mask_median"] = int(round(np.median(event_meta["mask_counts"])))
                    else:
                        event_meta["mask_median"] = 0

                    if last_good_segment is None:
                        if event_meta["frames_detected"] < MIN_EVENT_FRAMES:
                            event_meta["fail_reason"] = "TOO_SHORT_EVENT"
                        else:
                            event_meta["fail_reason"] = "NO_STABLE"

                    counted = finalize_attempt(
                        row_idx=row_idx,
                        col_idx=col_idx,
                        x_cm=x_cm,
                        y_cm=y_cm,
                        event_meta=event_meta,
                        last_good_segment=last_good_segment,
                        results=results,
                        technical_results=technical_results,
                    )

                    if counted:
                        total_attempts += 1
                        if results[-1][4] == "MISS":
                            total_miss += 1
                        else:
                            total_ok += 1
                        col_idx += 1

        # Если видео закончилось на включенном лазере
        if laser_on:
            laser_on = False
            event_meta["end_frame"] = frame_id
            flush_current_segment_to_last_good()

            x_cm = col_idx * STEP_CM
            y_cm = row_idx * STEP_CM

            if event_meta["mask_counts"]:
                event_meta["mask_median"] = int(round(np.median(event_meta["mask_counts"])))
            else:
                event_meta["mask_median"] = 0

            if last_good_segment is None:
                if event_meta["frames_detected"] < MIN_EVENT_FRAMES:
                    event_meta["fail_reason"] = "TOO_SHORT_EVENT"
                else:
                    event_meta["fail_reason"] = "NO_STABLE_EOF"

            counted = finalize_attempt(
                row_idx=row_idx,
                col_idx=col_idx,
                x_cm=x_cm,
                y_cm=y_cm,
                event_meta=event_meta,
                last_good_segment=last_good_segment,
                results=results,
                technical_results=technical_results,
            )

            if counted:
                total_attempts += 1
                if results[-1][4] == "MISS":
                    total_miss += 1
                else:
                    total_ok += 1
                col_idx += 1

        cap.release()
        print(f"[{row_idx}] {video_path.name}: попыток = {col_idx}")

    # Пишем две сетки одной геометрии
    write_grid_csv(OUTPUT_MEASUREMENTS, results, STEP_CM)
    write_grid_csv(OUTPUT_TECHNICAL, technical_results, STEP_CM)

    end_exec = time.time()
    execution_time = end_exec - start_exec

    print("\nОбработка завершена")
    print("Папка видео:", VIDEO_DIR)
    print("Файл результатов:", OUTPUT_MEASUREMENTS)
    print("Файл техданных:", OUTPUT_TECHNICAL)
    print("Всего попыток:", total_attempts)
    print("Успешных замеров:", total_ok)
    print("Пропусков:", total_miss)
    print("Время выполнения:", round(execution_time, 2), "сек")


if __name__ == "__main__":
    main()