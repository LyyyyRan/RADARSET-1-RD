import cv2 as cv
import numpy as np

# Read Data:
Data = cv.imread('E:/SAR_Project/PyProject/RD/results/SincRD-RADARSET-1-Result.jpg')
Data = cv.cvtColor(Data, cv.COLOR_BGR2GRAY)

# New shape:
Na, Nr = 400, 300  # Origin: (4096, 3414)
width = 40

# Exception:
assert (Na % 2) == 0, 'Na % 2 != 0'
assert (Nr % 2) == 0, 'Nr % 2 != 0'
assert (width % 2) == 0, 'width % 2 != 0'

# reshape Data:
Data = cv.resize(Data, [Nr, Na])  # difference of cv && np

# Split:
Data_LeftUp = Data[0:int((Na - width) / 2), 0:int((Nr - width) / 2)]  # [0:180, 0:130]
Data_LeftDown = Data[Na - int((Na - width) / 2) - 1:Na - 1, 0:int((Nr - width) / 2)]  # [219:399, 0:130]
Data_RightUp = Data[0:int((Na - width) / 2), Nr - int((Nr - width) / 2):]  # [0:180, 170:]  == [0:180, 170:299]
Data_RightDown = Data[Na - int((Na - width) / 2) - 1:Na - 1,
                 Nr - int((Nr - width) / 2):]  # [219:399, 170:] == [219:399, 170:299]

# SetVal tobe 0:
QA = Data.copy()
QA[0:int((Na - width) / 2), 0:int((Nr - width) / 2)] = 0
QA[Na - int((Na - width) / 2) - 1:Na - 1, 0:int((Nr - width) / 2)] = 0
QA[0:int((Na - width) / 2), Nr - int((Nr - width) / 2):] = 0
QA[Na - int((Na - width) / 2) - 1:Na - 1, Nr - int((Nr - width) / 2):] = 0

# print(Data_LeftUp.shape)  # (180, 130, 3)
# print(Data_LeftDown.shape)  # (180, 130, 3)
# print(Data_RightUp.shape)  # (180, 130, 3)
# print(Data_RightDown.shape)  # (180, 130, 3)
# so QA shape == (40, 40, 3)

# DN^2:
QA_Part = QA ** 2
Data_LeftUp = Data_LeftUp ** 2
Data_LeftDown = Data_LeftDown ** 2
Data_RightUp = Data_RightUp ** 2
Data_RightDown = Data_RightDown ** 2

# sum(DN^2)
QA_Part = QA_Part.sum()  # A
QB_Part = Data_LeftUp.sum() + Data_LeftDown.sum() + Data_RightUp.sum() + Data_RightDown.sum()  # B

# NumB:
NumB = 0
NumB += int(Data_LeftUp.shape[0]) * int(Data_LeftUp.shape[1])
NumB += int(Data_LeftDown.shape[0]) * int(Data_LeftDown.shape[1])
NumB += int(Data_RightUp.shape[0]) * int(Data_RightUp.shape[1])
NumB += int(Data_RightDown.shape[0]) * int(Data_RightDown.shape[1])

# NumAll:
NumAll = int(Data.shape[0]) * int(Data.shape[1])

# NumA:
NumA = NumAll - NumB

# Energy:
Energy = (QA_Part - QB_Part * NumA / NumB) / NumAll
Energy_dB = 10. * np.log10(Energy)  # to dB
print(Energy_dB)

cv.imshow('Data', Data)
cv.imshow('QA', QA)
cv.waitKey(0)
cv.destroyAllWindows()
