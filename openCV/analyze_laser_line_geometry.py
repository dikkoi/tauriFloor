#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
from pathlib import Path

import cv2
import numpy as np

MEDIA_DIR = "videos"
OUTPUT_CSV = "laser_line_geometry_diagnostics.csv"

FRAME_STRIDE = 1
CENTER_ROI_FRAC = 0.40
IGNORE_TOP_PX = 150

MIN_G = 60
EXG_THRESHOLD = 60
MIN_MASK_PIXELS = 120
MIN_POINTS_FOR_FIT = 12

# для поиска лучшей точки в столбце:
# "exg" -> максимум ExG
# "g" -> максимум G
# "intensity" -> максимум R+G+B
SIGNAL_MODES = ("exg", "g", "intensity")

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def safe_mean(arr):
    if len(arr) == 0:
        return np.nan
    return float(np.mean(arr))


def safe_std(arr):
    if len(arr) == 0:
        return np.nan
    return float(np.std(arr))


def safe_median(arr):
    if len(arr) == 0:
        return np.nan
    return float(np.median(arr))


def mad(arr):
    if len(arr) == 0:
        return np.nan
    med = np.median(arr)
    return float(np.median(np.abs(arr - med)))


def build_channels_and_mask(roi_bgr):
    b = roi_bgr[:, :, 0].astype(np.int16)
    g = roi_bgr[:, :, 1].astype(np.int16)
    r = roi_bgr[:, :, 2].astype(np.int16)

    exg = 2 * g - r - b
    intensity = r + g + b

    mask = ((g >= MIN_G) & (exg >= EXG_THRESHOLD)).astype(np.uint8) * 255
    mask = cv2.medianBlur(mask, 5)

    if IGNORE_TOP_PX > 0:
        cut = min(IGNORE_TOP_PX, mask.shape[0])
        mask[:cut, :] = 0

    return r, g, b, exg, intensity, mask


def bbox_from_mask(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return (np.nan, np.nan, np.nan, np.nan)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def get_signal_map(mode, exg, g, intensity):
    if mode == "exg":
        return exg
    if mode == "g":
        return g
    if mode == "intensity":
        return intensity
    raise ValueError(f"Unknown mode: {mode}")


def extract_column_ridge(mask, signal_map):
    """
    Для каждого x-столбца, где есть пиксели маски, берём y максимума signal_map.
    Возвращает x, y, score для сырого набора точек.
    """
    h, w = mask.shape
    xs_out = []
    ys_out = []
    scores_out = []

    for x in range(w):
        col_idx = np.where(mask[:, x] > 0)[0]
        if len(col_idx) == 0:
            continue

        vals = signal_map[col_idx, x]
        j = int(np.argmax(vals))
        y = int(col_idx[j])

        xs_out.append(x)
        ys_out.append(y)
        scores_out.append(float(vals[j]))

    if len(xs_out) == 0:
        return (
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
        )

    return (
        np.asarray(xs_out, dtype=np.float32),
        np.asarray(ys_out, dtype=np.float32),
        np.asarray(scores_out, dtype=np.float32),
    )


def fit_line_simple(xs, ys):
    if len(xs) < 2:
        return np.nan, np.nan
    k, b = np.polyfit(xs, ys, 1)
    return float(k), float(b)


def robust_line_from_points(xs, ys, scores=None):
    """
    1) Черновая медиана по y
    2) Отбрасываем грубые выбросы по |y - median_y|
    3) Черновая прямая
    4) Отбрасываем выбросы по остаткам (MAD)
    5) Финальная прямая
    """
    n = len(xs)
    empty = {
        "n_raw": n,
        "n_stage1": 0,
        "n_final": 0,
        "y_raw_median": np.nan,
        "y_raw_std": np.nan,
        "score_raw_mean": np.nan,
        "score_raw_std": np.nan,
        "k_pre": np.nan,
        "b_pre": np.nan,
        "k": np.nan,
        "b": np.nan,
        "resid_std": np.nan,
        "resid_mad": np.nan,
        "y_fit_x25": np.nan,
        "y_fit_x50": np.nan,
        "y_fit_x75": np.nan,
        "y_fit_center": np.nan,
        "y_final_median": np.nan,
        "y_final_std": np.nan,
        "score_final_mean": np.nan,
        "score_final_std": np.nan,
        "x_span_raw": np.nan,
        "x_span_final": np.nan,
        "inlier_fraction": np.nan,
        "status": "NO_POINTS",
    }

    if n == 0:
        return empty

    result = dict(empty)
    result["y_raw_median"] = safe_median(ys)
    result["y_raw_std"] = safe_std(ys)
    result["score_raw_mean"] = safe_mean(scores) if scores is not None else np.nan
    result["score_raw_std"] = safe_std(scores) if scores is not None else np.nan
    result["x_span_raw"] = float(xs.max() - xs.min()) if len(xs) else np.nan

    med_y = np.median(ys)
    mad_y = np.median(np.abs(ys - med_y))
    thr_y = max(8.0, 3.0 * float(mad_y))

    keep1 = np.abs(ys - med_y) <= thr_y
    xs1 = xs[keep1]
    ys1 = ys[keep1]
    sc1 = scores[keep1] if scores is not None else None
    result["n_stage1"] = int(len(xs1))

    if len(xs1) < MIN_POINTS_FOR_FIT:
        result["status"] = "TOO_FEW_STAGE1"
        return result

    k_pre, b_pre = fit_line_simple(xs1, ys1)
    result["k_pre"] = k_pre
    result["b_pre"] = b_pre

    resid = ys1 - (k_pre * xs1 + b_pre)
    mad_r = np.median(np.abs(resid - np.median(resid)))
    thr_r = max(4.0, 3.0 * float(mad_r))

    keep2 = np.abs(resid) <= thr_r
    xs2 = xs1[keep2]
    ys2 = ys1[keep2]
    sc2 = sc1[keep2] if sc1 is not None else None

    result["n_final"] = int(len(xs2))
    result["inlier_fraction"] = float(len(xs2) / max(1, len(xs)))
    result["resid_mad"] = float(mad_r)

    if len(xs2) < MIN_POINTS_FOR_FIT:
        result["status"] = "TOO_FEW_FINAL"
        return result

    k, b = fit_line_simple(xs2, ys2)
    result["k"] = k
    result["b"] = b

    resid2 = ys2 - (k * xs2 + b)
    result["resid_std"] = safe_std(resid2)

    x_min = float(xs2.min())
    x_max = float(xs2.max())
    x25 = x_min + 0.25 * (x_max - x_min)
    x50 = x_min + 0.50 * (x_max - x_min)
    x75 = x_min + 0.75 * (x_max - x_min)
    xc = 0.5 * (x_min + x_max)

    result["y_fit_x25"] = float(k * x25 + b)
    result["y_fit_x50"] = float(k * x50 + b)
    result["y_fit_x75"] = float(k * x75 + b)
    result["y_fit_center"] = float(k * xc + b)

    result["y_final_median"] = safe_median(ys2)
    result["y_final_std"] = safe_std(ys2)
    result["score_final_mean"] = safe_mean(sc2) if sc2 is not None else np.nan
    result["score_final_std"] = safe_std(sc2) if sc2 is not None else np.nan
    result["x_span_final"] = float(x_max - x_min)
    result["status"] = "OK"

    return result


def summarize_mask(mask, r, g, b, exg, intensity):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return {
            "mask_pixels": 0,
            "band_px": np.nan,
            "bbox_x0": np.nan,
            "bbox_y0": np.nan,
            "bbox_x1": np.nan,
            "bbox_y1": np.nan,
            "mean_r_mask": np.nan,
            "mean_g_mask": np.nan,
            "mean_b_mask": np.nan,
            "mean_exg_mask": np.nan,
            "mean_intensity_mask": np.nan,
            "white_like_fraction_mask": np.nan,
            "green_dominance_mask": np.nan,
        }

    x0, y0, x1, y1 = bbox_from_mask(mask)

    r_m = r[ys, xs].astype(np.float32)
    g_m = g[ys, xs].astype(np.float32)
    b_m = b[ys, xs].astype(np.float32)
    exg_m = exg[ys, xs].astype(np.float32)
    i_m = intensity[ys, xs].astype(np.float32)

    y10 = float(np.percentile(ys, 10))
    y90 = float(np.percentile(ys, 90))
    band_px = y90 - y10

    max_rgb = np.maximum.reduce([r_m, g_m, b_m])
    min_rgb = np.minimum.reduce([r_m, g_m, b_m])
    white_like = (max_rgb > 0) & ((min_rgb / np.maximum(max_rgb, 1.0)) > 0.80)
    white_like_fraction = float(np.mean(white_like)) if len(white_like) else np.nan

    green_dom = float(np.mean(g_m / np.maximum((r_m + b_m) / 2.0, 1.0)))

    return {
        "mask_pixels": int(len(xs)),
        "band_px": band_px,
        "bbox_x0": x0,
        "bbox_y0": y0,
        "bbox_x1": x1,
        "bbox_y1": y1,
        "mean_r_mask": safe_mean(r_m),
        "mean_g_mask": safe_mean(g_m),
        "mean_b_mask": safe_mean(b_m),
        "mean_exg_mask": safe_mean(exg_m),
        "mean_intensity_mask": safe_mean(i_m),
        "white_like_fraction_mask": white_like_fraction,
        "green_dominance_mask": green_dom,
    }


def analyze_mode(mode, mask, exg, g, intensity):
    signal_map = get_signal_map(mode, exg, g, intensity)
    xs, ys, scores = extract_column_ridge(mask, signal_map)
    fit = robust_line_from_points(xs, ys, scores)

    return {
        f"{mode}_points_raw": fit["n_raw"],
        f"{mode}_points_stage1": fit["n_stage1"],
        f"{mode}_points_final": fit["n_final"],
        f"{mode}_status": fit["status"],
        f"{mode}_raw_y_median": fit["y_raw_median"],
        f"{mode}_raw_y_std": fit["y_raw_std"],
        f"{mode}_raw_score_mean": fit["score_raw_mean"],
        f"{mode}_raw_score_std": fit["score_raw_std"],
        f"{mode}_k_pre": fit["k_pre"],
        f"{mode}_b_pre": fit["b_pre"],
        f"{mode}_k": fit["k"],
        f"{mode}_b": fit["b"],
        f"{mode}_resid_std": fit["resid_std"],
        f"{mode}_resid_mad": fit["resid_mad"],
        f"{mode}_fit_y_x25": fit["y_fit_x25"],
        f"{mode}_fit_y_x50": fit["y_fit_x50"],
        f"{mode}_fit_y_x75": fit["y_fit_x75"],
        f"{mode}_fit_y_center": fit["y_fit_center"],
        f"{mode}_final_y_median": fit["y_final_median"],
        f"{mode}_final_y_std": fit["y_final_std"],
        f"{mode}_final_score_mean": fit["score_final_mean"],
        f"{mode}_final_score_std": fit["score_final_std"],
        f"{mode}_x_span_raw": fit["x_span_raw"],
        f"{mode}_x_span_final": fit["x_span_final"],
        f"{mode}_inlier_fraction": fit["inlier_fraction"],
    }


def analyze_frame(frame_bgr):
    h, w = frame_bgr.shape[:2]
    roi_w = max(1, int(w * CENTER_ROI_FRAC))
    x0 = (w - roi_w) // 2
    x1 = x0 + roi_w

    roi = frame_bgr[:, x0:x1]
    r, g, b, exg, intensity, mask = build_channels_and_mask(roi)

    row = {
        "frame_w": w,
        "frame_h": h,
        "roi_x0": x0,
        "roi_x1": x1,
        "roi_w": roi_w,
    }

    row.update(summarize_mask(mask, r, g, b, exg, intensity))
    row["laser_detected"] = int(row["mask_pixels"] >= MIN_MASK_PIXELS)

    for mode in SIGNAL_MODES:
        row.update(analyze_mode(mode, mask, exg, g, intensity))

    # удобные разницы между методами
    row["delta_center_exg_vs_g"] = (
        row["exg_fit_y_center"] - row["g_fit_y_center"]
        if row["exg_fit_y_center"] == row["exg_fit_y_center"] and row["g_fit_y_center"] == row["g_fit_y_center"]
        else np.nan
    )
    row["delta_center_exg_vs_intensity"] = (
        row["exg_fit_y_center"] - row["intensity_fit_y_center"]
        if row["exg_fit_y_center"] == row["exg_fit_y_center"] and row["intensity_fit_y_center"] == row["intensity_fit_y_center"]
        else np.nan
    )
    row["delta_center_g_vs_intensity"] = (
        row["g_fit_y_center"] - row["intensity_fit_y_center"]
        if row["g_fit_y_center"] == row["g_fit_y_center"] and row["intensity_fit_y_center"] == row["intensity_fit_y_center"]
        else np.nan
    )

    return row


def iter_media_files(media_dir: Path):
    if not media_dir.exists():
        return []
    files = []
    for p in sorted(media_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS.union(IMAGE_EXTS):
            files.append(p)
    return files


def analyze_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return [{
            "source_file": path.name,
            "source_type": "image",
            "item_index": 0,
            "item_time_s": np.nan,
            "analysis_note": "read_failed",
        }]
    row = analyze_frame(img)
    row.update({
        "source_file": path.name,
        "source_type": "image",
        "item_index": 0,
        "item_time_s": np.nan,
        "analysis_note": "image_full_frame",
    })
    return [row]


def analyze_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return [{
            "source_file": path.name,
            "source_type": "video",
            "item_index": -1,
            "item_time_s": np.nan,
            "analysis_note": "open_failed",
        }]

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = np.nan

    rows = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % FRAME_STRIDE != 0:
            continue

        row = analyze_frame(frame)
        row.update({
            "source_file": path.name,
            "source_type": "video",
            "item_index": frame_idx,
            "item_time_s": (frame_idx / fps) if fps == fps else np.nan,
            "analysis_note": "video_frame",
        })
        rows.append(row)

    cap.release()
    if not rows:
        rows.append({
            "source_file": path.name,
            "source_type": "video",
            "item_index": -1,
            "item_time_s": np.nan,
            "analysis_note": "no_frames",
        })
    return rows


def main():
    media_dir = Path(MEDIA_DIR)
    files = iter_media_files(media_dir)
    if not files:
        raise FileNotFoundError(f"В папке '{MEDIA_DIR}' не найдено фото/видео")

    all_rows = []

    for path in files:
        if path.suffix.lower() in IMAGE_EXTS:
            rows = analyze_image(path)
        else:
            rows = analyze_video(path)

        all_rows.extend(rows)
        print(f"Готово: {path.name} -> строк: {len(rows)}")

    fieldnames = [
        "source_file", "source_type", "item_index", "item_time_s", "analysis_note",
        "frame_w", "frame_h", "roi_x0", "roi_x1", "roi_w",
        "laser_detected", "mask_pixels", "band_px",
        "bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1",
        "mean_r_mask", "mean_g_mask", "mean_b_mask", "mean_exg_mask", "mean_intensity_mask",
        "white_like_fraction_mask", "green_dominance_mask",
    ]

    for mode in SIGNAL_MODES:
        fieldnames.extend([
            f"{mode}_status",
            f"{mode}_points_raw", f"{mode}_points_stage1", f"{mode}_points_final",
            f"{mode}_raw_y_median", f"{mode}_raw_y_std",
            f"{mode}_raw_score_mean", f"{mode}_raw_score_std",
            f"{mode}_k_pre", f"{mode}_b_pre",
            f"{mode}_k", f"{mode}_b",
            f"{mode}_resid_std", f"{mode}_resid_mad",
            f"{mode}_fit_y_x25", f"{mode}_fit_y_x50", f"{mode}_fit_y_x75", f"{mode}_fit_y_center",
            f"{mode}_final_y_median", f"{mode}_final_y_std",
            f"{mode}_final_score_mean", f"{mode}_final_score_std",
            f"{mode}_x_span_raw", f"{mode}_x_span_final",
            f"{mode}_inlier_fraction",
        ])

    fieldnames.extend([
        "delta_center_exg_vs_g",
        "delta_center_exg_vs_intensity",
        "delta_center_g_vs_intensity",
    ])

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)

    print(f"\nСохранено: {OUTPUT_CSV}")
    print(f"Всего файлов: {len(files)}")
    print(f"Всего строк: {len(all_rows)}")


if __name__ == "__main__":
    main()
