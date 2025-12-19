import cv2 as cv
import numpy as np

# Data = np.zeros(shape=(300, 400), dtype=np.complex128)
Data = cv.imread('E:/SAR_Project/PyProject/RD/results/SincRD-RADARSET-1-Result.jpg')
npData = np.zeros([400, 300])
print('Origin shape:', Data.shape)
print('OriginNP shape:', npData.shape)

# New shape:
Na, Nr = 400, 300  # Origin: (4096, 3414)

Data = cv.resize(Data, [Nr, Na])  # difference of cv && np
print('Data.shape:', Data.shape)
print('Data.dtype:', Data.dtype)

# ROI Index:
Data_l = Data[:, 0:int(Nr / 2)]  # a:b == [a, b] instead of [a, b-1]
print('Data_L.shape', Data_l.shape)
Data_rd = Data[200:400, 150:300]
print('Data_RightDown shape', Data_rd.shape)

# Pixel Index: x == A_index, y == R_index
Data[int(Na / 2) - 1, int(Nr / 2) - 1] = (
    255, 0, 0)  # from zero on && Data[Columns, Rows], in another word: Data[Na, Nr]
npData[int(Na / 2) - 1, int(Nr / 2) - 1] = 255

# ROI SetVal:
Data[int(Na / 2):, 0:int(Nr)] = (0, 0, 255)  # a:b == [a, b] instead of [a, b-1]
print('len(Data > 10):', len(Data == (0, 0, 255)))

# print('Data_l[299, 199]:', Data_l[299, 199])  # matlab_matrix[300, 200]

cv.imshow('Data', Data)
cv.imshow('npData', npData)
cv.imshow('Data_L', Data_l)
cv.imshow('Data_RightDown', Data_rd)
cv.waitKey(0)
cv.destroyAllWindows()
