import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

''' ******************************** Config Plot Figure Params ******************************** '''
# Num of Points to Sinc:
Nsinc = 4

# C * ln(1 + x):
Clog_C = 38.  # delta = 38. * np.log(1 + 255) == 210.71674289022337 == 211


# Function for img enhance:
def EnhanceFunc(img):
    return Clog_C * np.log(1 + img)


# Paths && Names:
algorithm_name = 'SincRD'
platform_name = 'RADARSET-1'

# Params for figure:
figure_size = (9, 10)
fontsize, labelsize = 12, 10

''' ******************************** Get Origin Data from Matlab ******************************** '''
OriginData_dict = loadmat('./RADARSET-1/OriginData.mat')  # load matlab matrix as dict
dictkeys = list(OriginData_dict.keys())  # load keys of dict

# Get Origin Data:
OriginData = OriginData_dict[dictkeys[-1]]  # get np.array by keyword

''' ******************************** Config SAR Params (RADARSAT-1)******************************** '''
c = 299790000  # 光速

# Params from Book(P149 Table A.1)
Fr = 32317000  # 距离向采样率(快时间)
Kr = -7.2135e11  # 线性调频率
Tr = 4.175e-5  # 脉冲持续时间
f0 = 5.3e9  # 雷达频率
lamda = c / f0  # 波长 λ
Fa = 1.25698e3  # 方位向采样率(慢时间) == prf
V_radar = 7062  # 等效雷达速度
Ka = 1733  # 方位向调频率
f_nc = -6900  # 多普勒中心频率

# Origin Data Params:
R0 = 9.88647462e5  # 最近点斜距

''' ******************************** Pre-deal ******************************** '''
# Get shape:
Na, Nr = OriginData.shape
# print('Azimuth width: {}, Range width: {}'.format(Na, Nr))

# How much need 2 pad:
pad_a, pad_r = int(np.around(Na / 6.)), int(np.around(Nr / 3.))
# print('size for padding: [{}, {}]'.format(pad_a, pad_r))

# Data Padding:
Data_pad = np.pad(OriginData, [[pad_a, pad_a], [pad_r, pad_r]])  # matlab: padarray(OriginData, [pad_a, pad_r])
# print('data shape after padding:', Data_pad.shape)

# Update Shape:
Na, Nr = Data_pad.shape

''' ******************************** Elements X && Y for Range && Azimuth ******************************** '''
# t for Range direction (Fast t):
tr_axis = np.arange(0, Nr, 1)  # matlab: tr_axis = 0:Nr-1
tr_axis = tr_axis / Fr + 2 * R0 / c  # 距离向时间轴(快时间)
tr_axis = np.expand_dims(tr_axis, axis=0)  # (Nr, ) to (1, Nr)

# f for Range direction:
fr_gap = Fr / Nr
fr_axis = np.fft.fftshift(np.arange(-Nr / 2, Nr / 2, 1)) * fr_gap  # 距离向频率轴
fr_axis = np.expand_dims(fr_axis, axis=0)  # (Nr, ) to (1, Nr)

# t for Azimuth direction (Slow t):
ta_axis = np.arange(-Na / 2, Na / 2, 1) / Fa  # 方位向时间轴
ta_axis = np.expand_dims(ta_axis, axis=1)  # (Na, ) to (Na, 1)

# f for Azimuth direction (Doppler Frequency):
ta_gap = Fa / Na
fa_axis = f_nc + np.fft.fftshift(np.arange(-Na / 2, Na / 2, 1)) * ta_gap  # 方位向频率轴
fa_axis = np.expand_dims(fa_axis, axis=1)  # (Na, ) to (Na, 1)

# 原图展示 (after padding)
plt.figure(0, figsize=figure_size)

plt.subplot(2, 2, 1)
plt.imshow(EnhanceFunc(np.abs(Data_pad)))
plt.tick_params(axis='both', which='major', labelsize=labelsize)
plt.xlabel('Range')
plt.ylabel('Azimuth')
plt.title('[OriginEcho + Padding]', fontsize=fontsize)

''' ******************************** Pulse Compression (Range) ******************************** '''
# 方位向下变频: 去除载波得到基带信号
DownConversion_Component = np.exp(-2j * np.pi * f_nc * ta_axis)

# Point-Wise Multiply:
Data = Data_pad * DownConversion_Component

# FFT over Range direction (FFT_Y):
Data = np.fft.fft(Data, axis=1)  # s(t_r, t_a) to S(f, t_a)

# Matched Filter over Range direction:
H_r = np.exp(1j * np.pi / Kr * fr_axis ** 2)  # exp(-j * pi * ( (f**2) / (K) ))

# Matched Filtering over Range direction:
Data = Data * H_r  # S(f, t_a) * H_r(f)

# 距离向脉冲压缩后
plt.subplot(2, 2, 2)
plt.imshow(EnhanceFunc(np.abs(np.fft.ifft(Data, axis=1))))
plt.tick_params(axis='both', which='major', labelsize=labelsize)
plt.xlabel('Range')
plt.ylabel('Azimuth')
plt.title('[After PulseCompress_R]', fontsize=fontsize)

''' ******************************** RCMC && Pulse Compression (Azimuth) ******************************** '''
# FFT over Azimuth direction (FFT_X):
Data = np.fft.fft(Data, axis=0)  # S(f, t_a) to S(f, f_a)

# # Factor of RCMC:
# D = lamda ** 2 * R0 / 8. / V_radar ** 2. * fa_axis ** 2  # 1/8 * (λ/V)^2 * r * fa^2
# G = np.exp(4j * np.pi / c * fa_axis * D)
#
# # Simple RCMC:
# Data = Data * G

# Get a empty array:
Data_tmp = np.zeros_like(Data, dtype=Data.dtype)

# print(Data.shape)
assert (Nsinc % 2. == 0.), 'len(Nsinc): {}, that (Nsinc % 2) != 0'.format(Data.shape)

# RCMC:
for na in range(1, Na + 1):  # 总共有 Na 个方位采样
    # (na - Na / 2) * PRF / Na: 不同方位向的多普勒频率不一样
    this_fa = ((na - Na / 2.) * Fa / Na)

    for nr in range(Nsinc, Nr + 1):  # 每个方位采样上有 Nr 个距离采样
        # 距离迁移量: R0 + (nr - Nr / 2) * C / (2 * Fr) 每个距离向点 nr 的 R0 更新;
        this_R0 = (R0 + (nr - Nr / 2.) * c / (2 * Fr))

        # d(R):
        delta_R = (1 / 8.) * (lamda / V_radar) ** 2 * this_R0 * this_fa ** 2
        RCM = 2 * delta_R * Fr / c  # 此处为delta_R/DY，距离徒动了几个距离单元

        # 分解为 RCM: Integers + decimals:
        Integer_RMC = np.around(RCM)  # 距离徒动量的整数部分
        decimal_RCM = RCM - Integer_RMC  # 距离徒动量的小数部分

        # array index for python is from 0 on, while matrix index for matlab is from 1 on
        # matlab idx to python idx:
        na_idx, nr_idx = na - 1, nr - 1

        # Sinc:
        for idx in range(int(- Nsinc / 2 - 1), int(Nsinc / 2)):
            if nr + RCM + idx > Nr:  # 判断是否超出边界
                Data_tmp[na_idx, nr_idx] = Data_tmp[na_idx, nr_idx] + Data[na_idx, Nr - 1] * np.sinc(1 * (-idx + RCM))
            else:
                Data_tmp[na_idx, nr_idx] = Data_tmp[na_idx, nr_idx] + Data[na_idx, nr_idx + int(Integer_RMC) + idx] * np.sinc(1 * (-idx + decimal_RCM))

    # Processing: n/N
    print('processing: {}/{}'.format(na, Na))

# pop value:
Data = Data_tmp
Data_tmp = None  # release 0

# IFFT over Range direction (IFFT_Y): Back to Range-Doppler Domain
Data = np.fft.ifft(Data, axis=1)

# 距离徙动矫正后
plt.subplot(2, 2, 3)
plt.imshow(EnhanceFunc(np.abs(Data)))
plt.tick_params(axis='both', which='major', labelsize=labelsize)
plt.xlabel('Range')
plt.ylabel('Azimuth')
plt.title('[After RCMC]', fontsize=fontsize)

# Matched Filter over Azimuth direction:
H_a = np.exp(-1j * np.pi / Ka * fa_axis ** 2)  # exp(-j * pi * ( (f_a**2) / (Ka) ))

# S(r, f_a) * H_a(f)
Data = Data * H_a

# IFFT over Azimuth direction (IFFT_X): Back to Range-Azimuth Domain
Data = np.fft.ifft(Data, axis=0)

# 方位向脉冲压缩后
plt.subplot(2, 2, 4)
plt.imshow(EnhanceFunc(np.abs(Data)))
plt.tick_params(axis='both', which='major', labelsize=labelsize)
plt.xlabel('Range')
plt.ylabel('Azimuth')
plt.title('[After PulseCompress_A]', fontsize=fontsize)

# save figure 0:
plt.savefig('./results/{}-{}-intermediate.png'.format(algorithm_name, platform_name))

''' ******************************** Some Deal for vision ******************************** '''
# 根据实际观感，距离向做合适的循环位移:
Data = np.roll(np.abs(Data), shift=-3193, axis=0)

# 上下镜像:
Data = np.flipud(Data)

# get Mod:
Data = np.abs(Data)

# Adaptive Enhance:
Data = EnhanceFunc(Data)
Data = np.uint8(Data)

# Round && Float to Byte:
DataShow = Data
cv.imwrite('./results/{}-{}-Result.jpg'.format(algorithm_name, platform_name), DataShow)  # Save as jpg

# Final Results:
plt.figure(1)
plt.imshow(Data)
plt.xlabel('Range')
plt.ylabel('Azimuth')
plt.title('[ResultImage]')
plt.savefig('./results/{}-{}-Result.png'.format(algorithm_name, platform_name))

# plt show
plt.show()

# Run:
if __name__ == '__main__':
    pass
