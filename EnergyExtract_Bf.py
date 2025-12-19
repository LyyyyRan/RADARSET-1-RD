import numpy as np
import cv2 as cv

# Read Data && Image:
FocusedData = np.load('./FocusedData/SimpleRD-RADARSET-1.npy')  # Na, Nr = 4096, 3414
FocusedImg = cv.imread('./results/SimpleRD-RADARSET-1-Result.jpg')

# view shape:
Na, Nr = 4096, 3414
v_Na, v_Nr = 410 * 1.5, 340 * 1.5
v_Na, v_Nr = int(v_Na), int(v_Nr)
FocusedImg = cv.resize(FocusedImg, [v_Na, v_Nr])

# For View:
FocusedImg[FocusedImg > 50.] = 50.  # to [0., 50.] val domain
FocusedImg = FocusedImg * 255. / 50.  # to [0., 255.] val domain
FocusedImg = np.uint8(FocusedImg)  # from Float 2 u8

# Bounding Box:
x1, y1, x2, y2 = 2180, 2510, 2290, 2620
xAa1, yAa1, xAa2, yAa2 = 2209, 2510, 2263, 2620  # azimuth
xAr1, yAr1, xAr2, yAr2 = 2180, 2544, 2290, 2585  # range

# View BBox:
v_x1, v_y1, v_x2, v_y2 = x1 * v_Nr / Nr, y1 * v_Na / Na, x2 * v_Nr / Nr, y2 * v_Na / Na
v_x1, v_y1, v_x2, v_y2 = int(v_x1), int(v_y1), int(v_x2), int(v_y2)

# View A in BBox:
v_xAa1, v_yAa1, v_xAa2, v_yAa2 = xAa1 * v_Nr / Nr, yAa1 * v_Na / Na, xAa2 * v_Nr / Nr, yAa2 * v_Na / Na
v_xAa1, v_yAa1, v_xAa2, v_yAa2 = int(v_xAa1), int(v_yAa1), int(v_xAa2), int(v_yAa2)
v_xAr1, v_yAr1, v_xAr2, v_yAr2 = xAr1 * v_Nr / Nr, yAr1 * v_Na / Na, xAr2 * v_Nr / Nr, yAr2 * v_Na / Na
v_xAr1, v_yAr1, v_xAr2, v_yAr2 = int(v_xAr1), int(v_yAr1), int(v_xAr2), int(v_yAr2)

img_show = cv.rectangle(FocusedImg.copy(), [v_x1, v_y1], [v_x2, v_y2], thickness=1, color=[0, 0, 255])
bbox_show = FocusedImg[v_y1:v_y2 + 1, v_x1:v_x2 + 1]

# A:
bbox_showA = cv.rectangle(FocusedImg.copy(), [v_xAa1, v_yAa1], [v_xAa2, v_yAa2], thickness=1, color=[0, 0, 255])
bbox_showA = cv.rectangle(bbox_showA, [v_xAr1, v_yAr1], [v_xAr2, v_yAr2], thickness=1, color=[0, 0, 255])[v_y1:v_y2 + 1, v_x1:v_x2 + 1]

# to view:
bbox_show = cv.resize(bbox_show, [bbox_show.shape[1] * 20, bbox_show.shape[0] * 20])
bbox_showA = cv.resize(bbox_showA, [bbox_showA.shape[1] * 20, bbox_showA.shape[0] * 20])

bbox_showAa = FocusedImg[v_yAa1:v_yAa2, v_xAa1:v_xAa2]
bbox_showAr = FocusedImg[v_yAr1:v_yAr2, v_xAr1:v_xAr2]
bbox_showAa = cv.resize(bbox_showAa, [bbox_showAa.shape[1] * 20, bbox_showAa.shape[0] * 20])
bbox_showAr = cv.resize(bbox_showAr, [bbox_showAr.shape[1] * 20, bbox_showAr.shape[0] * 20])

# cv.imshow('Focused Image', FocusedImg)
cv.imshow('BBox Image', img_show)
cv.imshow('BBox', bbox_show)
cv.imshow('A', bbox_showA)
cv.imshow('A Azimuth', bbox_showAa)
cv.imshow('A Range', bbox_showAr)




# release:
cv.waitKey(0)
cv.destroyAllWindows()

if __name__ == '__main__':
    pass
