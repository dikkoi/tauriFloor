import cv2
import numpy as np
import glob
import os
import shutil

# ===== параметры =====

pattern_size = (7,5)
square_size = 25.0

image_folder = "calibration/*.jpg"
error_folder = "calibration/ошибки"

bad_threshold = 2.5
min_good_frames = 8

# =====================


def compute_frame_error(objp, imgp, rvec, tvec, K, dist):

    projected, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)

    err = cv2.norm(imgp, projected, cv2.NORM_L2) / np.sqrt(len(projected))
    return float(err)


def estimate_reason(img, corners):

    h, w = img.shape[:2]

    xs = corners[:,:,0]
    ys = corners[:,:,1]

    minx = xs.min()
    maxx = xs.max()
    miny = ys.min()
    maxy = ys.max()

    board_w = maxx-minx
    board_h = maxy-miny

    reasons = []

    # маленькая шахматка
    area_ratio = (board_w*board_h)/(w*h)
    if area_ratio < 0.12:
        reasons.append("шахматка_слишком_маленькая")

    # около края
    margin = min(minx, miny, w-maxx, h-maxy)
    if margin < 30:
        reasons.append("шахматка_у_края")

    # сильная перспектива
    ratio = max(board_w,board_h)/max(1,min(board_w,board_h))
    if ratio > 3:
        reasons.append("сильный_наклон")

    # размытие
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    blur = cv2.Laplacian(gray,cv2.CV_64F).var()
    if blur < 80:
        reasons.append("размытие")

    if not reasons:
        reasons.append("неочевидно")

    return "+".join(reasons)


def main():

    os.makedirs(error_folder,exist_ok=True)

    objp = np.zeros((pattern_size[0]*pattern_size[1],3),np.float32)
    objp[:,:2] = np.mgrid[0:pattern_size[0],0:pattern_size[1]].T.reshape(-1,2)
    objp *= square_size

    objpoints=[]
    imgpoints=[]
    images_used=[]
    corners_store=[]
    image_store=[]

    images = sorted(glob.glob(image_folder))

    print("\nПоиск шахматки:\n")

    for fname in images:

        img = cv2.imread(fname)
        if img is None:
            continue

        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

        ret,corners = cv2.findChessboardCorners(gray,pattern_size)

        if not ret:
            print(os.path.basename(fname),"→ шахматка не найдена")
            continue

        corners2 = cv2.cornerSubPix(
            gray,corners,(11,11),(-1,-1),
            (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,0.001)
        )

        objpoints.append(objp.copy())
        imgpoints.append(corners2)
        images_used.append(fname)
        corners_store.append(corners2)
        image_store.append(img)

        print(os.path.basename(fname),"→ OK")

    print("\nНайдено кадров:",len(images_used))

    if len(images_used)<5:
        print("слишком мало кадров")
        return

    # первая калибровка

    ret,K,dist,rvecs,tvecs = cv2.calibrateCamera(
        objpoints,imgpoints,gray.shape[::-1],None,None
    )

    print("\nRMS черновой:",ret)

    good_obj=[]
    good_img=[]
    good_files=[]

    print("\nПроверка кадров:\n")

    for i in range(len(objpoints)):

        err = compute_frame_error(
            objpoints[i],
            imgpoints[i],
            rvecs[i],
            tvecs[i],
            K,
            dist
        )

        fname = images_used[i]
        name = os.path.basename(fname)

        if err > bad_threshold:

            reason = estimate_reason(image_store[i],corners_store[i])

            newname = f"ошибка_{err:.2f}_{reason}_{name}"
            dst = os.path.join(error_folder,newname)

            shutil.move(fname,dst)

            print(f"{name} → ПЛОХО ({err:.2f}) причина: {reason}")

        else:

            print(f"{name} → OK ({err:.2f})")

            good_obj.append(objpoints[i])
            good_img.append(imgpoints[i])
            good_files.append(fname)

    print("\nОсталось хороших:",len(good_files))

    if len(good_obj)<min_good_frames:
        print("мало хороших кадров")
        return

    flags = cv2.CALIB_RATIONAL_MODEL

    ret,K,dist,rvecs,tvecs = cv2.calibrateCamera(
        good_obj,
        good_img,
        gray.shape[::-1],
        None,
        None,
        flags=flags
    )

    print("\nФИНАЛЬНЫЙ RMS:",ret)

    np.savez(
        "camera_calibration.npz",
        cameraMatrix=K,
        distCoeffs=dist
    )

    print("\nкалибровка сохранена")


if __name__=="__main__":
    main()