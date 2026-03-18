from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm

# параметры
square_size_mm = 25
squares_x = 8
squares_y = 6

square = square_size_mm * mm

# альбомный A4
page_w, page_h = landscape(A4)

board_w = squares_x * square
board_h = squares_y * square

c = canvas.Canvas("chessboard_calibration.pdf", pagesize=landscape(A4))

start_x = (page_w - board_w) / 2
start_y = (page_h - board_h) / 2

for y in range(squares_y):
    for x in range(squares_x):

        if (x + y) % 2 == 0:
            c.setFillColorRGB(0,0,0)
        else:
            c.setFillColorRGB(1,1,1)

        c.rect(
            start_x + x*square,
            start_y + y*square,
            square,
            square,
            stroke=0,
            fill=1
        )

c.save()
print("PDF создан: chessboard_calibration.pdf")