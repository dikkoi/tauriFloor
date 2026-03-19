import csv
import json
import re
from pathlib import Path
import cv2
import numpy as np

# =========================
# ПАРАМЕТРЫ ДЕТЕКТА (УЖЕСТОЧЕННЫЕ)
# =========================
VIDEO_DIR = "videos"
OUTPUT_CSV = "laser_technical_fixed.csv"
DEBUG_DIR = Path("debug_frames_fixed")
DEBUG_FRAMES_DIR = DEBUG_DIR / "frames"
DEBUG_MASKS_DIR = DEBUG_DIR / "masks"

FRAME_STRIDE = 1
CENTER_ROI_FRAC = 0.40
IGNORE_TOP_PX = 150

EXG_THRESHOLD = 60
MIN_MASK_PIXELS = 150  # Чуть подняли порог

# =========================
# ЛОГИКА ИЗМЕРИТЕЛЬНОГО ПЛАТО
# =========================
MAX_GAP_FRAMES = 1
MIN_EVENT_FRAMES = 5    # Минимум 5 кадров на всё событие
MIN_STABLE_FRAMES = 4   # Минимум 4 кадра для "полки"

# Пороги стабильности (на сколько может измениться параметр между соседними кадрами)
JUMP_Y_PX = 1.5         # Было 12.0! Теперь очень жестко для Y
JUMP_BAND_PX = 3.0      # Стабильность ширины луча
JUMP_MASK_FRAC = 0.2    # Площадь маски не должна гулять более чем на 20%

# Финальные допуски для статуса OK (на всем плато)
STATUS_MAX_Y_STD = 1.0  # СКО по Y на плато не больше 1 пикселя
STATUS_MIN_X_SPAN = 100 # Луч должен быть широким

def get_laser_component(components):
    """
    Выбор компоненты, наиболее похожей на лазерный луч (Рекомендация 5).
    Ищем самый 'горизонтально-вытянутый' объект.
    """
    best_c = None
    best_score = -1
    
    for c in components:
        w = c['w']
        h = c['h']
        area = c['area']
        aspect_ratio = w / max(1, h)
        
        # Лазер должен быть широким (aspect_ratio > 5) и иметь вменяемую площадь
        if w < 50: continue 
        
        # Скоринг: приоритет широким и тонким объектам
        score = w * aspect_ratio
        if score > best_score:
            best_score = score
            best_c = c
            
    return best_c

def find_stable_plateau(event_frames):
    """
    Ищет внутри события самое длинное стабильное 'окно' (Рекомендация 7).
    """
    if not event_frames:
        return []

    all_stable_sequences = []
    current_seq = [event_frames[0]]

    for i in range(1, len(event_frames)):
        prev = current_seq[-1]['analysis']
        curr = event_frames[i]['analysis']
        
        # Проверка многомерной стабильности (Рекомендация 2)
        dy = abs(curr['y_weighted_exg'] - prev['y_weighted_exg'])
        dband = abs(curr['band_px'] - prev['band_px'])
        dmask = abs(curr['mask_pixels'] - prev['mask_pixels']) / max(1, prev['mask_pixels'])
        
        if dy <= JUMP_Y_PX and dband <= JUMP_BAND_PX and dmask <= JUMP_MASK_FRAC:
            current_seq.append(event_frames[i])
        else:
            if len(current_seq) >= MIN_STABLE_FRAMES:
                all_stable_sequences.append(current_seq)
            current_seq = [event_frames[i]]
            
    if len(current_seq) >= MIN_STABLE_FRAMES:
        all_stable_sequences.append(current_seq)

    if not all_stable_sequences:
        return []

    # Берем самую длинную последовательность (полку)
    best_plateau = max(all_stable_sequences, key=len)
    return best_plateau

def finalize_event(event_frames, event_idx, video_name, writer):
    """
    Обработка накопленного события с выделением плато.
    """
    # 1. Выделяем стабильное плато (полку)
    plateau = find_stable_plateau(event_frames)
    
    # Решаем, что использовать для расчетов. Если плато не нашли - событие BAD.
    source_frames = plateau if plateau else event_frames
    
    if not source_frames:
        return

    # 2. Выбор репрезентативного кадра - строго СЕРЕДИНА ПЛАТО (Рекомендация 3)
    rep_idx = len(source_frames) // 2
    rep = source_frames[rep_idx]
    
    # 3. Сбор статистики по плато
    y_values = [f['analysis']['y_weighted_exg'] for f in source_frames]
    y_std = np.std(y_values) if len(y_values) > 1 else 999
    y_final = np.median(y_values)
    
    avg_mask = np.mean([f['analysis']['mask_pixels'] for f in source_frames])
    avg_band = np.mean([f['analysis']['band_px'] for f in source_frames])
    avg_span = np.mean([f['analysis']['exg_x_span_final'] for f in source_frames])

    # 4. Проверка качества (Рекомендация 6, 8)
    status = "OK"
    fail_reasons = []
    
    if not plateau:
        status = "BAD"
        fail_reasons.append("No_stable_plateau")
    if y_std > STATUS_MAX_Y_STD:
        status = "BAD"
        fail_reasons.append(f"High_Y_std_{y_std:.2f}")
    if avg_span < STATUS_MIN_X_SPAN:
        status = "BAD"
        fail_reasons.append("Too_short_line")
    if len(event_frames) < MIN_EVENT_FRAMES:
        status = "BAD"
        fail_reasons.append("Too_short_event")

    # Формируем строку для CSV (упрощено для примера)
    row = {
        "video_file": video_name,
        "event_id": event_idx,
        "start_frame": event_frames[0]['frame_idx'],
        "end_frame": event_frames[-1]['frame_idx'],
        "frames_used": len(event_frames),
        "stable_frames": len(plateau),
        "status": status,
        "fail_reason": ";".join(fail_reasons),
        "y_weighted_exg": y_final,
        "laser_y_std_px": y_std,
        "band_px": avg_band,
        "mask_pixels_mean": avg_mask,
        # ... остальные поля из твоего оригинала ...
    }
    
    # Сохраняем дебаг-кадры только для репрезентативного кадра плато
    # (здесь должен быть твой код сохранения изображений из rep)
    
    writer.writerow(row)

# В функции process_video нужно заменить вызов laser_component = min(...) на:
# components = get_all_components(mask)
# laser_component = get_laser_component(components)