import cv2
import numpy as np
import glob
import os

data = np.load("camera_calibration.npz")

cameraMatrix = data["cameraMatrix"]
distCoeffs = data["distCoeffs"]

images = glob.glob("test/*.jpg")

os.makedirs("result", exist_ok=True)

for path in images:

    img = cv2.imread(path)

    if img is None:
        print("Не удалось открыть:", path)
        continue

    und = cv2.undistort(img, cameraMatrix, distCoeffs)

    diff = cv2.absdiff(img, und)
    diff = cv2.convertScaleAbs(diff, alpha=8)

    name = os.path.basename(path)
    base = os.path.splitext(name)[0]

    print("Файл:", name)

    cv2.imwrite(f"result/{base}_original.jpg", img)
    cv2.imwrite(f"result/{base}_undistorted.jpg", und)
    cv2.imwrite(f"result/{base}_difference.jpg", diff)

print("Готово. Результаты в папке result.")