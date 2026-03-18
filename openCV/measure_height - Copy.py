import cv2
import numpy as np
import csv
import time

video = "VID_20260304_183100.mp4"
output = "laser_measurements.csv"

mm_per_px = 0.09306569343065714   # твой коэффициент

start_exec = time.time()

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS)

laser_visible = False
laser_values = []
start_time = None
start_frame_id = None

results = []

frame_id = 0

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    # читаем каждый 3-й кадр
    if frame_id % 3 != 0:
        continue

    time_sec = frame_id / fps

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower = np.array([35,40,60])
    upper = np.array([90,255,255])

    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.medianBlur(mask,5)

    ys, xs = np.where(mask > 0)

    laser_detected = len(ys) > 200

    if laser_detected:

        laser_y = float(np.mean(ys))

        if not laser_visible:
            laser_visible = True
            start_time = time_sec
            start_frame_id = frame_id
            laser_values = []

        laser_values.append(laser_y)

    else:

        if laser_visible:
            laser_visible = False

            end_time = time_sec
            end_frame_id = frame_id

            avg_y = float(np.mean(laser_values))
            median_y = float(np.median(laser_values))

            height_mm_avg = round(avg_y * mm_per_px, 1)
            height_mm_median = round(median_y * mm_per_px, 1)

            results.append([
                start_time,
                end_time,
                end_time - start_time,
                avg_y,
                median_y,
                height_mm_avg,
                height_mm_median,
                start_frame_id,
                end_frame_id
            ])

cap.release()

with open(output,"w",newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "laser_start_sec",
        "laser_end_sec",
        "duration_sec",
        "avg_laser_y_px",
        "median_laser_y_px",
        "height_mm_from_avg",
        "height_mm_from_median",
        "frame_start_id",
        "frame_end_id"
    ])

    writer.writerows(results)

end_exec = time.time()
execution_time = end_exec - start_exec

print("Обработка завершена")
print("Файл результатов:", output)
print("Найдено включений лазера:", len(results))
print("Время выполнения:", round(execution_time,2),"сек")