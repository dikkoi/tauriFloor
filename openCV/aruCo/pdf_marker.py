import cv2
import cv2.aruco as aruco
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from PIL import Image

marker_size_mm = 30
gap_mm = 60
marker_px = 2000

dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

c = canvas.Canvas("aruco_target.pdf", pagesize=A4)

page_w, page_h = A4
center_x = page_w / 2
center_y = page_h / 2

offset = (marker_size_mm + gap_mm) / 2 * mm

positions = [
    (center_x - offset, center_y + offset),
    (center_x + offset, center_y + offset),
    (center_x - offset, center_y - offset),
    (center_x + offset, center_y - offset),
]

for i, (x, y) in enumerate(positions):

    marker = aruco.generateImageMarker(dictionary, i, marker_px)

    pil_img = Image.fromarray(marker)
    img_reader = ImageReader(pil_img)

    c.drawImage(
        img_reader,
        x,
        y,
        marker_size_mm * mm,
        marker_size_mm * mm
    )

c.save()