#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
from pathlib import Path

import cv2
import numpy as np

MEDIA_DIR = "videos"
OUTPUT_CSV = "laser_profile_diagnostics.csv"

FRAME_STRIDE = 1
CENTER_ROI_FRAC = 0.40
IGNORE_TOP_PX = 150

MIN_G = 60
EXG_THRESHOLD = 60
MIN_MASK_PIXELS = 120

CORE_TOP_EXG_FRAC = 0.15
CORE_TOP_BRIGHT_FRAC = 0.15

WRITE_ONLY_DETECTIONS = False

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def build_mask_and_channels(roi_bgr):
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

    return mask, r, g, b, exg, intensity


def percentile_top_mask(base_mask, score_map, frac):
    ys, xs = np.where(base_mask > 0)
    if len(ys) == 0:
        return np.zeros_like(base_mask, dtype=np.uint8)

    scores = score_map[ys, xs].astype(np.float32)
    frac = float(np.clip(frac, 0.001, 1.0))
    thr = np.percentile(scores, 100 * (1.0 - frac))

    out = np.zeros_like(base_mask, dtype=np.uint8)
    sel = scores >= thr
    out[ys[sel], xs[sel]] = 255
    return out


def weighted_y_from_mask(mask, weight_map=None):
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return np.nan

    if weight_map is None:
        return float(np.median(ys))

    w = weight_map[ys, xs].astype(np.float32)
    np.maximum(w, 0, out=w)
    s = float(w.sum())
    if s <= 0:
        return float(np.median(ys))
    return float((ys.astype(np.float32) * w).sum() / s)


def max_peak_y(mask, value_map):
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return np.nan
    vals = value_map[ys, xs]
    i = int(np.argmax(vals))
    return float(ys[i])


def fit_line_slope(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) < 10:
        return np.nan

    pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)]).reshape(-1, 1, 2)
    line = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).reshape(-1)

    vx = float(line[0])
    vy = float(line[1])

    if abs(vx) < 1e-6:
        return np.inf
    return vy / vx


def safe_mean(arr):
    if len(arr) == 0:
        return np.nan
    return float(np.mean(arr))


def safe_std(arr):
    if len(arr) == 0:
        return np.nan
    return float(np.std(arr))


def bbox_from_mask(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return (np.nan, np.nan, np.nan, np.nan)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def analyze_cross_sections(mask, exg, g, intensity):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return {
            "x25": np.nan, "x50": np.nan, "x75": np.nan,
            "y_exg_x25": np.nan, "y_exg_x50": np.nan, "y_exg_x75": np.nan,
            "y_g_x25": np.nan, "y_g_x50": np.nan, "y_g_x75": np.nan,
            "y_i_x25": np.nan, "y_i_x50": np.nan, "y_i_x75": np.nan,
        }

    x_min, x_max = int(xs.min()), int(xs.max())
    if x_max <= x_min:
        sample_xs = [x_min, x_min, x_min]
    else:
        sample_xs = [
            int(round(x_min + 0.25 * (x_max - x_min))),
            int(round(x_min + 0.50 * (x_max - x_min))),
            int(round(x_min + 0.75 * (x_max - x_min))),
        ]

    out = {"x25": sample_xs[0], "x50": sample_xs[1], "x75": sample_xs[2]}

    for tag, x in zip(["25", "50", "75"], sample_xs):
        col_mask = mask[:, x] > 0
        col_ys = np.where(col_mask)[0]
        if len(col_ys) == 0:
            out[f"y_exg_x{tag}"] = np.nan
            out[f"y_g_x{tag}"] = np.nan
            out[f"y_i_x{tag}"] = np.nan
            continue

        exg_vals = exg[col_ys, x]
        g_vals = g[col_ys, x]
        i_vals = intensity[col_ys, x]

        out[f"y_exg_x{tag}"] = float(col_ys[int(np.argmax(exg_vals))])
        out[f"y_g_x{tag}"] = float(col_ys[int(np.argmax(g_vals))])
        out[f"y_i_x{tag}"] = float(col_ys[int(np.argmax(i_vals))])

    return out


def analyze_frame(frame_bgr):
    h, w = frame_bgr.shape[:2]
    roi_w = max(1, int(w * CENTER_ROI_FRAC))
    x0 = (w - roi_w) // 2
    x1 = x0 + roi_w

    roi = frame_bgr[:, x0:x1]
    mask, r, g, b, exg, intensity = build_mask_and_channels(roi)

    ys, xs = np.where(mask > 0)
    mask_count = int(len(xs))
    laser_detected = mask_count >= MIN_MASK_PIXELS

    row = {
        "roi_x0": x0,
        "roi_x1": x1,
        "roi_w": roi_w,
        "frame_h": h,
        "frame_w": w,
        "laser_detected": int(laser_detected),
        "mask_pixels": mask_count,
    }

    if mask_count == 0:
        row.update({
            "bbox_x0": np.nan, "bbox_y0": np.nan, "bbox_x1": np.nan, "bbox_y1": np.nan,
            "y_median_mask": np.nan,
            "y_weighted_exg": np.nan,
            "y_core_exg": np.nan,
            "y_core_bright": np.nan,
            "y_peak_green": np.nan,
            "y_peak_exg": np.nan,
            "y_peak_intensity": np.nan,
            "band_px": np.nan,
            "slope_dy_dx": np.nan,
            "mean_r_mask": np.nan, "mean_g_mask": np.nan, "mean_b_mask": np.nan,
            "mean_exg_mask": np.nan, "mean_intensity_mask": np.nan,
            "mean_r_core_exg": np.nan, "mean_g_core_exg": np.nan, "mean_b_core_exg": np.nan,
            "mean_exg_core_exg": np.nan, "mean_intensity_core_exg": np.nan,
            "core_white_fraction": np.nan,
            "core_green_dominance": np.nan,
            "y_std_mask": np.nan,
            "y_std_core_exg": np.nan,
            "x25": np.nan, "x50": np.nan, "x75": np.nan,
            "y_exg_x25": np.nan, "y_exg_x50": np.nan, "y_exg_x75": np.nan,
            "y_g_x25": np.nan, "y_g_x50": np.nan, "y_g_x75": np.nan,
            "y_i_x25": np.nan, "y_i_x50": np.nan, "y_i_x75": np.nan,
        })
        return row

    bbox_x0, bbox_y0, bbox_x1, bbox_y1 = bbox_from_mask(mask)

    y_median_mask = float(np.median(ys))
    y_weighted_exg = weighted_y_from_mask(mask, exg)

    exg_core_mask = percentile_top_mask(mask, exg, CORE_TOP_EXG_FRAC)
    bright_core_mask = percentile_top_mask(mask, intensity, CORE_TOP_BRIGHT_FRAC)

    y_core_exg = weighted_y_from_mask(exg_core_mask, exg)
    y_core_bright = weighted_y_from_mask(bright_core_mask, intensity)

    y_peak_green = max_peak_y(mask, g)
    y_peak_exg = max_peak_y(mask, exg)
    y_peak_intensity = max_peak_y(mask, intensity)

    y10 = float(np.percentile(ys, 10))
    y90 = float(np.percentile(ys, 90))
    band_px = y90 - y10
    slope_dy_dx = fit_line_slope(mask)

    r_mask = r[ys, xs]
    g_mask = g[ys, xs]
    b_mask = b[ys, xs]
    exg_mask = exg[ys, xs]
    intensity_mask = intensity[ys, xs]

    ys_core, xs_core = np.where(exg_core_mask > 0)
    if len(xs_core) > 0:
        r_core = r[ys_core, xs_core].astype(np.float32)
        g_core = g[ys_core, xs_core].astype(np.float32)
        b_core = b[ys_core, xs_core].astype(np.float32)
        exg_core_vals = exg[ys_core, xs_core].astype(np.float32)
        intensity_core_vals = intensity[ys_core, xs_core].astype(np.float32)

        max_rgb = np.maximum.reduce([r_core, g_core, b_core])
        min_rgb = np.minimum.reduce([r_core, g_core, b_core])
        white_like = (max_rgb > 0) & ((min_rgb / np.maximum(max_rgb, 1.0)) > 0.80)
        core_white_fraction = float(np.mean(white_like)) if len(white_like) else np.nan

        core_green_dominance = float(np.mean(g_core / np.maximum((r_core + b_core) / 2.0, 1.0)))
        y_std_core_exg = safe_std(ys_core)
    else:
        r_core = np.array([], dtype=np.float32)
        g_core = np.array([], dtype=np.float32)
        b_core = np.array([], dtype=np.float32)
        exg_core_vals = np.array([], dtype=np.float32)
        intensity_core_vals = np.array([], dtype=np.float32)
        core_white_fraction = np.nan
        core_green_dominance = np.nan
        y_std_core_exg = np.nan

    xs_info = analyze_cross_sections(mask, exg, g, intensity)

    row.update({
        "bbox_x0": bbox_x0, "bbox_y0": bbox_y0, "bbox_x1": bbox_x1, "bbox_y1": bbox_y1,
        "y_median_mask": y_median_mask,
        "y_weighted_exg": y_weighted_exg,
        "y_core_exg": y_core_exg,
        "y_core_bright": y_core_bright,
        "y_peak_green": y_peak_green,
        "y_peak_exg": y_peak_exg,
        "y_peak_intensity": y_peak_intensity,
        "band_px": band_px,
        "slope_dy_dx": slope_dy_dx,
        "mean_r_mask": safe_mean(r_mask),
        "mean_g_mask": safe_mean(g_mask),
        "mean_b_mask": safe_mean(b_mask),
        "mean_exg_mask": safe_mean(exg_mask),
        "mean_intensity_mask": safe_mean(intensity_mask),
        "mean_r_core_exg": safe_mean(r_core),
        "mean_g_core_exg": safe_mean(g_core),
        "mean_b_core_exg": safe_mean(b_core),
        "mean_exg_core_exg": safe_mean(exg_core_vals),
        "mean_intensity_core_exg": safe_mean(intensity_core_vals),
        "core_white_fraction": core_white_fraction,
        "core_green_dominance": core_green_dominance,
        "y_std_mask": safe_std(ys),
        "y_std_core_exg": y_std_core_exg,
    })
    row.update(xs_info)
    return row


def iter_media_files(media_dir: Path):
    if not media_dir.exists():
        return []
    files = []
    for p in sorted(media_dir.iterdir()):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in VIDEO_EXTS or ext in IMAGE_EXTS:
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
            "laser_detected": 0,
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
            "laser_detected": 0,
        }]

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = np.nan

    rows = []
    analyzed_count = 0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % FRAME_STRIDE != 0:
            continue

        analyzed_count += 1
        row = analyze_frame(frame)

        if WRITE_ONLY_DETECTIONS and not row["laser_detected"]:
            continue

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
            "analysis_note": f"no_rows_written_analyzed={analyzed_count}",
            "laser_detected": 0,
        })

    return rows


def main():
    media_dir = Path(MEDIA_DIR)
    files = iter_media_files(media_dir)
    if not files:
        raise FileNotFoundError(f"В папке '{MEDIA_DIR}' не найдено фото/видео")

    all_rows = []

    for path in files:
        ext = path.suffix.lower()
        if ext in IMAGE_EXTS:
            rows = analyze_image(path)
        else:
            rows = analyze_video(path)

        all_rows.extend(rows)
        print(f"Готово: {path.name} -> строк: {len(rows)}")

    fieldnames = [
        "source_file", "source_type", "item_index", "item_time_s", "analysis_note",
        "frame_w", "frame_h", "roi_x0", "roi_x1", "roi_w",
        "laser_detected", "mask_pixels",
        "bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1",
        "y_median_mask", "y_weighted_exg", "y_core_exg", "y_core_bright",
        "y_peak_green", "y_peak_exg", "y_peak_intensity",
        "band_px", "slope_dy_dx",
        "mean_r_mask", "mean_g_mask", "mean_b_mask", "mean_exg_mask", "mean_intensity_mask",
        "mean_r_core_exg", "mean_g_core_exg", "mean_b_core_exg",
        "mean_exg_core_exg", "mean_intensity_core_exg",
        "core_white_fraction", "core_green_dominance",
        "y_std_mask", "y_std_core_exg",
        "x25", "x50", "x75",
        "y_exg_x25", "y_exg_x50", "y_exg_x75",
        "y_g_x25", "y_g_x50", "y_g_x75",
        "y_i_x25", "y_i_x50", "y_i_x75",
    ]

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