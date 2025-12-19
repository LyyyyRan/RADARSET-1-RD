import numpy as np
import cv2 as cv

# Read Data && Image:
# FocusedData = np.load('./FocusedData/SimpleRD-RADARSET-1.npy')  # Na, Nr = 4096, 3414
FocusedImg = cv.imread('./Data_.jpg')

# print(FocusedData[4095, 3413])
# print(FocusedData[4000, 3000])

# view shape:
Na, Nr = 4096, 3414
v_Na, v_Nr = 410 * 1.5, 340 * 1.5
v_Na, v_Nr = int(v_Na), int(v_Nr)
FocusedImg_view = cv.resize(FocusedImg, [v_Nr, v_Na])

# For View:
FocusedImg_view[FocusedImg_view > 50.] = 50.  # to [0., 50.] val domain
FocusedImg_view = FocusedImg_view * 255. / 50.  # to [0., 255.] val domain
FocusedImg_view = np.uint8(FocusedImg_view)  # from Float 2 u8

# Bounding Box:
x1, y1, x2, y2 = 1790, 3020, 1915, 3150


# x1, y1, x2, y2 = int(Nr/2)-1, int(Na/2)-1, Nr, Na

v_x1, v_y1, v_x2, v_y2 = x1 * v_Nr / Nr, y1 * v_Na / Na, x2 * v_Nr / Nr, y2 * v_Na / Na
v_x1, v_y1, v_x2, v_y2 = int(v_x1), int(v_y1), int(v_x2), int(v_y2)
width = 40


# ROI = FocusedData[y1:y2, x1:x2].copy()
ROI_view = FocusedImg[y1:y2, x1:x2].copy()
ROI_view[ROI_view > 50] = 50
ROI_view = ROI_view * 255. / 50.
ROI_view = np.uint8(ROI_view)

print(ROI_view.max())
print(ROI_view[0, 0])

# ROI_view =

cv.rectangle(FocusedImg_view, (v_x1, v_y1), (v_x2, v_y2), (0, 0, 255), 1)

cv.imshow('ROI', ROI_view)
cv.imshow('Origin', FocusedImg_view)
cv.waitKey(0)
cv.destroyAllWindows()

if __name__ == '__main__':
    pass
