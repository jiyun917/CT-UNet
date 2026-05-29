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



import math
from udct import *
from scipy.ndimage import gaussian_filter
from collections import defaultdict

# from read_gpr import *
# from GPR_preprocessing import *

import numpy as np
from collections import defaultdict

def generate_curvelet_arrays_from_data(data, ucurv_obj, data_name="data", set_globals=True):
    """
    1. data로부터 imband_results 생성
    2. shape이 같은 서브밴드끼리 묶어 data_name_ct_1, _ct_2 등의 넘파이 배열로 생성
    3. (옵션) 전역 변수로 등록하여 셀 외부에서 직접 접근 가능

    Args:
        data (np.ndarray): 입력 데이터 (N, H, W)
        ucurv_obj (ucurv): 커브렛 객체
        data_name (str): 변수 접두어 (e.g., 'x_train', 'y_test')
        set_globals (bool): True일 경우 생성된 배열을 전역 변수로 등록

    Returns:
        dict: {f"{data_name}_ct_1": array, ...}
    """
    # 1. 커브렛 변환
    imband_results = []
    for i in range(len(data)):
        dat = data[i]
        imband = ucurvfwd(dat, ucurv_obj)
        imband_results.append(imband)
    print(f"✔ Total samples processed: {len(imband_results)}")

    # 2. key별 shape 분류
    key_shape_map = {}
    for imband in imband_results:
        for k, v in imband.items():
            key_shape_map[k] = v.shape
        break

    shape_to_keys = defaultdict(list)
    for k, shape in key_shape_map.items():
        shape_to_keys[shape].append(k)

    # 3. shape별 넘파이 배열 생성
    output_dict = {}
    for idx, (shape, keys) in enumerate(shape_to_keys.items(), 1):
        sample_list = []
        for imband in imband_results:
            sample_data = []
            for k in keys:
                if k in imband:
                    sample_data.append(imband[k])
            if len(sample_data) == len(keys):
                stacked = np.stack(sample_data, axis=-1)  # (H, W, C)
                sample_list.append(stacked)

        if sample_list:
            arr = np.stack(sample_list, axis=0)  # (N, H, W, C)
            varname = f"{data_name}_ct_{idx}"
            output_dict[varname] = arr
            if set_globals:
                globals()[varname] = arr
            print(f"✔ Created {varname}: shape = {arr.shape} (keys = {len(keys)})")

    return output_dict, imband_results, dict(shape_to_keys)

# 1. 커브렛 객체 정의
sz = [64, 256]
cfg = [[8,8]]
udct_obj = ucurv(sz, cfg)

# 2. y_test를 넣어서 결과 생성
result_arrays, imband, shape_to_keys = generate_curvelet_arrays_from_data(x_train, udct_obj, data_name = 'x_train')
result_arrays, imband, shape_to_keys = generate_curvelet_arrays_from_data(y_train, udct_obj, data_name = 'y_train')
result_arrays, imband, shape_to_keys = generate_curvelet_arrays_from_data(x_valid, udct_obj, data_name = 'x_valid')
result_arrays, imband, shape_to_keys = generate_curvelet_arrays_from_data(y_valid, udct_obj, data_name = 'y_valid')
result_arrays, imband, shape_to_keys = generate_curvelet_arrays_from_data(x_test, udct_obj, data_name = 'x_test')
result_arrays, imband, shape_to_keys  = generate_curvelet_arrays_from_data(y_test, udct_obj, data_name = 'y_test')


def split_complex_to_channels(complex_array):
    """
    복소수 배열을 입력받아 실수 부분과 허수 부분을 채널로 나누어 반환하는 함수.

    Parameters:
    complex_array (np.ndarray): 복소수를 포함하는 NumPy 배열.

    Returns:
    np.ndarray: 실수 부분과 허수 부분이 채널 방향으로 합쳐진 배열.
    """
    # 실수 부분 추출
    real_part = complex_array.real
    
    # 허수 부분 추출
    imag_part = complex_array.imag
    
    # 채널 방향으로 배열 합치기
    combined_data = np.concatenate([real_part, imag_part], axis=-1)
    
    return combined_data

x_train_ct_2 = split_complex_to_channels(x_train_ct_2)
y_train_ct_2 = split_complex_to_channels(y_train_ct_2)
x_valid_ct_2 = split_complex_to_channels(x_valid_ct_2)
y_valid_ct_2 = split_complex_to_channels(y_valid_ct_2)
x_test_ct_2 = split_complex_to_channels(x_test_ct_2)
y_test_ct_2 = split_complex_to_channels(y_test_ct_2)

x_train_ct_3 = split_complex_to_channels(x_train_ct_3)
y_train_ct_3 = split_complex_to_channels(y_train_ct_3)
x_valid_ct_3 = split_complex_to_channels(x_valid_ct_3)
y_valid_ct_3 = split_complex_to_channels(y_valid_ct_3)
x_test_ct_3 = split_complex_to_channels(x_test_ct_3)
y_test_ct_3 = split_complex_to_channels(y_test_ct_3)


np.save("/home/jiyun/workspace/curvelet_synthetic/result_all/data/irregular_x_test.npy", x_test)
np.save("/home/jiyun/workspace/curvelet_synthetic/result_all/data/irregular_y_test.npy", y_test)
np.save("/home/jiyun/workspace/curvelet_synthetic/result_all/data/irregular_x_test_ct_1.npy", x_test_ct_1)
np.save("/home/jiyun/workspace/curvelet_synthetic/result_all/data/irregular_y_test_ct_1.npy", y_test_ct_1)
np.save("/home/jiyun/workspace/curvelet_synthetic/result_all/data/irregular_x_test_ct_2.npy", x_test_ct_2)
np.save("/home/jiyun/workspace/curvelet_synthetic/result_all/data/irregular_y_test_ct_2.npy", y_test_ct_2)
np.save("/home/jiyun/workspace/curvelet_synthetic/result_all/data/irregular_x_test_ct_3.npy", x_test_ct_3)
np.save("/home/jiyun/workspace/curvelet_synthetic/result_all/data/irregular_y_test_ct_3.npy", y_test_ct_3)

class Scaler:
    def __init__(self, data):
        self.scale_factor = np.max(np.abs(data))

    def scale(self, data):
        return data/self.scale_factor
    
    def inverse(self, data):
        return data * self.scale_factor
    
scaler0 = Scaler(x_train)
scaler1 = Scaler(x_train_ct_1)
scaler2 = Scaler(x_train_ct_2)
scaler3 = Scaler(x_train_ct_3)

x_train = scaler0.scale(x_train)
y_train = scaler0.scale(y_train)
x_valid = scaler0.scale(x_valid)
y_valid = scaler0.scale(y_valid)
x_test = scaler0.scale(x_test)
y_test = scaler0.scale(y_test)

x_train_ct_1 = scaler1.scale(x_train_ct_1)
y_train_ct_1 = scaler1.scale(y_train_ct_1)
x_valid_ct_1 = scaler1.scale(x_valid_ct_1)
y_valid_ct_1 = scaler1.scale(y_valid_ct_1)
x_test_ct_1 = scaler1.scale(x_test_ct_1)
y_test_ct_1 = scaler1.scale(y_test_ct_1)

x_train_ct_2 = scaler2.scale(x_train_ct_2)
y_train_ct_2 = scaler2.scale(y_train_ct_2)
x_valid_ct_2 = scaler2.scale(x_valid_ct_2)
y_valid_ct_2 = scaler2.scale(y_valid_ct_2)
x_test_ct_2 = scaler2.scale(x_test_ct_2)
y_test_ct_2 = scaler2.scale(y_test_ct_2)

x_train_ct_3 = scaler3.scale(x_train_ct_3)
y_train_ct_3 = scaler3.scale(y_train_ct_3)
x_valid_ct_3 = scaler3.scale(x_valid_ct_3)
y_valid_ct_3 = scaler3.scale(y_valid_ct_3)
x_test_ct_3 = scaler3.scale(x_test_ct_3)
y_test_ct_3 = scaler3.scale(y_test_ct_3)

# U-Net 입력을 위해 원본 패치(x, y)에 채널 차원 추가 (N, H, W) -> (N, H, W, 1)
x_train = x_train[..., np.newaxis]
y_train = y_train[..., np.newaxis]
x_valid = x_valid[..., np.newaxis]
y_valid = y_valid[..., np.newaxis]
x_test = x_test[..., np.newaxis]
y_test = y_test[..., np.newaxis]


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


learning_rate = 0.001
batch_size = 128
epochs = 1000

strategy = tf.distribute.MirroredStrategy()
with strategy.scope():

    model0 = build_unet((64, 256, 1))  
    model1 = build_unet((64, 256, 1))
    model2 = build_unet((32, 64, 16))
    model3 = build_unet((16, 128, 16))

    model0.compile(optimizer=Adam(learning_rate=learning_rate), loss='mean_squared_error', metrics=['mae'])
    model1.compile(optimizer=Adam(learning_rate=learning_rate), loss='mean_squared_error', metrics=['mae'])
    model2.compile(optimizer=Adam(learning_rate=learning_rate), loss='mean_squared_error', metrics=['mae'])
    model3.compile(optimizer=Adam(learning_rate=learning_rate), loss='mean_squared_error', metrics=['mae'])

checkpoint_cb0 = callbacks.ModelCheckpoint("/home/jiyun/workspace/curvelet_synthetic/ct_unet/irregular_model0_50.h5", save_best_only=True)
early_stopping_cb0 = callbacks.EarlyStopping(patience=10, restore_best_weights=True)
checkpoint_cb1 = callbacks.ModelCheckpoint("/home/jiyun/workspace/curvelet_synthetic/ct_unet/irregular_model1_50.h5", save_best_only=True)
early_stopping_cb1 = callbacks.EarlyStopping(patience=10, restore_best_weights=True)
checkpoint_cb2 = callbacks.ModelCheckpoint("/home/jiyun/workspace/curvelet_synthetic/ct_unet/irregular_model2_50.h5", save_best_only=True)
early_stopping_cb2 = callbacks.EarlyStopping(patience=10, restore_best_weights=True)
checkpoint_cb3 = callbacks.ModelCheckpoint("/home/jiyun/workspace/curvelet_synthetic/ct_unet/irregular_model3_50.h5", save_best_only=True)
early_stopping_cb3 = callbacks.EarlyStopping(patience=10, restore_best_weights=True)

train_steps = len(x_train)//batch_size
valid_steps = len(x_valid)//batch_size
if len(x_train) % batch_size != 0:
    train_steps += 1
if len(x_valid) % batch_size != 0:
    valid_steps += 1


history0 = model0.fit(
    x_train,
    y_train,
    validation_data=(
        x_valid,
        y_valid
    ),
    epochs=epochs,
    steps_per_epoch=train_steps,
    validation_steps=valid_steps,
    callbacks=[checkpoint_cb0, early_stopping_cb0],
    verbose=2
)

history1 = model1.fit(
    x_train_ct_1,
    y_train_ct_1,
    validation_data=(
        x_valid_ct_1,
        y_valid_ct_1
    ),
    epochs=epochs,
    steps_per_epoch=train_steps,
    validation_steps=valid_steps,
    callbacks=[checkpoint_cb1, early_stopping_cb1],
    verbose=2
)

history2 = model2.fit(
    x_train_ct_2,
    y_train_ct_2,
    validation_data=(
        x_valid_ct_2,
        y_valid_ct_2
    ),
    epochs=epochs,
    steps_per_epoch=train_steps,
    validation_steps=valid_steps,
    callbacks=[checkpoint_cb2, early_stopping_cb2],
    verbose=2
)

history3 = model3.fit(
    x_train_ct_3,
    y_train_ct_3,
    validation_data=(
        x_valid_ct_3,
        y_valid_ct_3
    ),
    epochs=epochs,
    steps_per_epoch=train_steps,
    validation_steps=valid_steps,
    callbacks=[checkpoint_cb3, early_stopping_cb3],
    verbose=2
)


