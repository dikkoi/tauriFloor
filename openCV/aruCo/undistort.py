import cv2
import numpy as np
import glob
import os

data = np.load("camera_calibration.npz")

cameraMatrix = data["cameraMatrix"]
distCoeffs = data["distCoeffs"]

images = glob.glob("test/*.jpg")

for path in images:

    img = cv2.imread(path)

    if img is None:
        print("Не удалось открыть:", path)
        continue

    undistorted = cv2.undistort(img, cameraMatrix, distCoeffs)

    name = os.path.basename(path)

    cv2.imshow("original", img)
    cv2.imshow("undistorted", undistorted)

    print("Показано:", name)

    key = cv2.waitKey(0)

    if key == 27:  # ESC чтобы выйти
        break

cv2.destroyAllWindows()