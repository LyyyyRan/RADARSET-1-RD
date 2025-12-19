import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

img_dict = loadmat('./image.mat')  # load matlab matrix as dict
dictkeys = list(img_dict.keys())  # load keys of dict

# Get Origin Data:
img = img_dict[dictkeys[-1]]  # get np.array by keyword

img = np.fft.fftshift(img, axes=1)

plt.imshow(255-img, cmap='gray')
plt.show()

if __name__ == '__main__':
    pass

