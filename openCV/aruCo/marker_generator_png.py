import cv2
import cv2.aruco as aruco

dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

# 2x2 маркера
board = aruco.GridBoard((2, 2), 0.03, 0.06, dictionary)

img = board.generateImage((1200, 1200), marginSize=20, borderBits=1)

cv2.imwrite("aruco_board.png", img)