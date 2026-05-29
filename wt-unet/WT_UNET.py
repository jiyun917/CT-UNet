import pylab
import pywt
import scipy.linalg
from numba import jit
import IPython
import cv2 as cv
import numpy as np
from obspy.io.segy.segy import _read_segy
import math
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import tensorflow as tf
from scipy.signal import correlate
import numpy as np
import math
import sys
sys.path.append("/home/jiyun/workspace")
from udct import *
from scipy.ndimage import gaussian_filter
from collections import defaultdict


gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.set_visible_devices([gpus[0]], 'GPU')  # 1번 GPU만 인식
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)  # cuDNN 초기화 안정화
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(f"{len(gpus)} Physical GPUs, {len(logical_gpus)} Logical GPU(s) available.")
    except RuntimeError as e:
        print("Error:", e)


stream = _read_segy('/home/jiyun/workspace/SEG_C3NA_ffid_1201-2400.sgy')

source_number = stream.traces[0].header.energy_source_point_number
s_x = stream.traces[0].header.source_coordinate_x
s_y = stream.traces[0].header.source_coordinate_y
source_coordinate_xs = []
source_coordinate_ys = []

gather_tmp = []
gathers = []
for trace in stream.traces:    
    if trace.header.energy_source_point_number == source_number:
        gather_tmp.append(trace.data)
    else:
        gather_tmp = np.array(gather_tmp)
        nx, _ = gather_tmp.shape
        if nx == 544:
            source_coordinate_xs.append(s_x)
            source_coordinate_ys.append(s_y)
            gather_tmp = gather_tmp.reshape(1, 8, -1, 625)
            gathers.append(gather_tmp)
            
        source_number += 1
        gather_tmp = []
        gather_tmp.append(trace.data)
        s_x = trace.header.source_coordinate_x
        s_y = trace.header.source_coordinate_y
        
gathers = np.concatenate(gathers, axis=0)

source_coordinate_xs = np.array(source_coordinate_xs)
source_coordinate_ys = np.array(source_coordinate_ys)

# remove garbage sections
indices_to_remove = [380, 383, 385]

gathers = np.delete(gathers, indices_to_remove, axis=0)
source_coordinate_xs = np.delete(source_coordinate_xs, indices_to_remove)
source_coordinate_ys = np.delete(source_coordinate_ys, indices_to_remove)

gathers_copy = gathers[:500].copy() 
ns, nst, nr, nt = gathers_copy.shape  # 857 sources, 8 streams, 68 receivers, 625 samples


np.random.seed(0)
shuffled_indices = np.random.permutation(ns)

train_indices = shuffled_indices[:int(ns*0.7)]
valid_indices = shuffled_indices[int(ns*0.7):int(ns*0.9) ]
test_indices = shuffled_indices[int(ns*0.9): ]

train_data = gathers_copy[train_indices]
valid_data = gathers_copy[valid_indices]
test_data = gathers_copy[test_indices]
print(train_data.shape, valid_data.shape, test_data.shape)


def get_patches(data, nx= 64, ny=256, n_samples_per_source=5):
    ns, nst, nr, nt = data.shape
    np.random.seed(1)
    x, y = [], []    
    for source in range(ns):
        random_y_indices = np.random.choice(nt-ny, n_samples_per_source)
        for y_index in random_y_indices:
            str_index = np.random.randint(nst)
            x_index = np.random.randint(nr-nx)
            patch = data[source, str_index, x_index:x_index+nx, y_index:y_index+ny] 
            
            # patch = patch/(np.max(np.abs(patch)))            # scaling  #TODO: try different scaling
#             patch = (patch - np.min(patch))/(np.max(patch)-np.min(patch))
            y.append(patch)
            patch_removed = patch.copy()
            patch_removed[::3] = 0
            patch_removed[1::3] = 0
            # patch_removed[2::4] = 0
            # patch_removed[3::5] = 0
            x.append(patch_removed)
    return np.array(x)[...,np.newaxis], np.array(y)[...,np.newaxis]


x_train, y_train = get_patches(train_data)
x_valid, y_valid = get_patches(valid_data)
x_test, y_test = get_patches(test_data)


x_train = np.squeeze(x_train, axis=-1)
y_train = np.squeeze(y_train, axis=-1)
x_valid = np.squeeze(x_valid, axis=-1)
y_valid = np.squeeze(y_valid, axis=-1)   
x_test = np.squeeze(x_test, axis=-1)
y_test = np.squeeze(y_test, axis=-1)

# =========================
# Wavelet (기본 2D DWT level=1) - 업샘플 없이 사용
# 입력 (64,256) -> 출력 계수 (32,128)
# 채널 스택: (LL, LH, HL, HH) => (32,128,4)
# =========================
def dwt2_stack4(data, wavelet="db2", mode="periodization"):
    """
    data: (N,64,256)
    return: (N,32,128,4) channels=[LL,LH,HL,HH]
    """
    N, H, W = data.shape
    out = np.empty((N, H//2, W//2, 4), dtype=np.float32)
    for i in range(N):
        LL, (LH, HL, HH) = pywt.dwt2(data[i], wavelet=wavelet, mode=mode)
        out[i, :, :, 0] = LL
        out[i, :, :, 1] = LH
        out[i, :, :, 2] = HL
        out[i, :, :, 3] = HH
    return out

WAVELET = "db2"
MODE = "periodization"

x_train_w = dwt2_stack4(x_train, wavelet=WAVELET, mode=MODE)
y_train_w = dwt2_stack4(y_train, wavelet=WAVELET, mode=MODE)
x_valid_w = dwt2_stack4(x_valid, wavelet=WAVELET, mode=MODE)
y_valid_w = dwt2_stack4(y_valid, wavelet=WAVELET, mode=MODE)
x_test_w  = dwt2_stack4(x_test,  wavelet=WAVELET, mode=MODE)
y_test_w  = dwt2_stack4(y_test,  wavelet=WAVELET, mode=MODE)

print("Wavelet stacked:", x_train_w.shape, y_train_w.shape)  # (N,32,128,4)

# =========================
# Scaling
# =========================
class Scaler:
    def __init__(self, data):
        self.scale_factor = np.max(np.abs(data))

    def scale(self, data):
        return data / (self.scale_factor + 1e-12)

    def inverse(self, data):
        return data * self.scale_factor

# 원본 스케일 (model0용)
scaler0 = Scaler(x_train)
x_train = scaler0.scale(x_train); y_train = scaler0.scale(y_train)
x_valid = scaler0.scale(x_valid); y_valid = scaler0.scale(y_valid)
x_test  = scaler0.scale(x_test);  y_test  = scaler0.scale(y_test)

# 웨이블릿 스케일 (modelW용)
scalerW = Scaler(x_train_w)
x_train_w = scalerW.scale(x_train_w); y_train_w = scalerW.scale(y_train_w)
x_valid_w = scalerW.scale(x_valid_w); y_valid_w = scalerW.scale(y_valid_w)
x_test_w  = scalerW.scale(x_test_w);  y_test_w  = scalerW.scale(y_test_w)

# =========================
# Keras imports (원래 코드 유지)
# =========================
from tensorflow.keras.layers import Dense, Input, Activation, Flatten, Layer
from tensorflow.keras.layers import BatchNormalization,Add,Dropout, Cropping2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import LeakyReLU, ReLU, Conv2D, MaxPooling2D, BatchNormalization, Conv2DTranspose, UpSampling2D, concatenate
from tensorflow.keras import callbacks, layers, models
from tensorflow.keras import backend as K
from tensorflow.keras.losses import mean_absolute_error
from tensorflow.keras.initializers import GlorotUniform, Zeros, Ones

import os, json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model, model_from_json
from tensorflow.keras.optimizers import Adam

import tensorflow as tf
from tensorflow.keras import layers, models

def build_unet(input_shape):
    inputs = tf.keras.Input(shape=input_shape)

    # Encoder
    c1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(p2)
    c3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c3)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    c4 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(p3)
    c4 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c4)
    p4 = layers.MaxPooling2D((2, 2))(c4)

    # Bottleneck (deeper)
    bn = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(p4)
    bn = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(bn)

    # Decoder
    u4 = layers.Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same')(bn)
    u4 = layers.Concatenate()([u4, c4])
    c5 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(u4)
    c5 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c5)

    u3 = layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c5)
    u3 = layers.Concatenate()([u3, c3])
    c6 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(u3)
    c6 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c6)

    u2 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c6)
    u2 = layers.Concatenate()([u2, c2])
    c7 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(u2)
    c7 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c7)

    u1 = layers.Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(c7)
    u1 = layers.Concatenate()([u1, c1])
    c8 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(u1)
    c8 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(c8)

    outputs = layers.Conv2D(input_shape[-1], (1, 1), activation='linear')(c8)

    return models.Model(inputs, outputs)
# =========================
# Train config
# =========================
learning_rate = 0.001
batch_size = 128
epochs = 1000

# steps (원본/웨이블릿 샘플 수 동일하므로 그대로 사용)
train_steps = len(x_train) // batch_size
valid_steps = len(x_valid) // batch_size
if len(x_train) % batch_size != 0:
    train_steps += 1
if len(x_valid) % batch_size != 0:
    valid_steps += 1

# =========================
# 모델: 2개만 생성 (model0 + modelW)
# =========================
strategy = tf.distribute.MirroredStrategy()
with strategy.scope():
    # 원본 도메인 모델
    model0 = build_unet((64, 256, 1))

    # 웨이블릿 도메인 모델 (LL,LH,HL,HH 4채널 / 32x128)
    # 템플릿은 아무 UNet 계열(.h5) 하나를 써도 되는데,
    # 여기서는 model3_75.h5를 템플릿으로 사용(구조만 가져옴)
    modelW = build_unet((32, 128, 4))
    modelW_4 = Model(
    inputs=modelW.input,
    outputs=Conv2D(4, (1, 1), padding="same", name="wavelet_out4")(modelW.output))

    model0.compile(optimizer=Adam(learning_rate=learning_rate), loss='mean_squared_error', metrics=['mae'])
    modelW_4.compile(optimizer=Adam(learning_rate=learning_rate),
                    loss="mean_squared_error",
                    metrics=["mae"])
# =========================
# Callbacks (2개만)
# =========================
out_dir = "/home/jiyun/workspace/curvelet_synthetic/wt_unet"
os.makedirs(out_dir, exist_ok=True)

checkpoint_cb0 = callbacks.ModelCheckpoint(os.path.join(out_dir, "irregular_model0.h5"), save_best_only=True)
early_stopping_cb0 = callbacks.EarlyStopping(patience=10, restore_best_weights=True)

checkpoint_cbW = callbacks.ModelCheckpoint(os.path.join(out_dir, "irregular_model1.h5"), save_best_only=True)
early_stopping_cbW = callbacks.EarlyStopping(patience=10, restore_best_weights=True)

# =========================
# fit (2번만)
# =========================

# model0: (N,64,256) -> (N,64,256,1)
history0 = model0.fit(
    x_train[..., None],
    y_train[..., None],
    validation_data=(x_valid[..., None], y_valid[..., None]),
    epochs=epochs,
    steps_per_epoch=train_steps,
    validation_steps=valid_steps,
    callbacks=[checkpoint_cb0, early_stopping_cb0],
    verbose=2
)

# modelW: (N,32,128,4)
historyW = modelW_4.fit(
    x_train_w,
    y_train_w,
    validation_data=(x_valid_w, y_valid_w),
    epochs=epochs,
    steps_per_epoch=train_steps,
    validation_steps=valid_steps,
    callbacks=[checkpoint_cbW, early_stopping_cbW],
    verbose=2
)