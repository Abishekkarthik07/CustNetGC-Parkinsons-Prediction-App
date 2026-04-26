"""
CustNetGC - Custom Network Architecture
=========================================
Implements the CustomNet CNN from Paper Section III-D, Algorithm 3.

Architecture based on Xception with depthwise separable convolutions:
- Entry Flow: Conv2D(32) -> BatchNorm -> ReLU -> Conv2D(64) -> BatchNorm -> ReLU
- Middle Flow: Repeated blocks of depthwise separable convolutions with residual connections
- Exit Flow: Conv2D -> MaxPooling -> GlobalAveragePooling2D -> Dense(softmax)

Key design decisions from the paper:
- Input size: 244x244x3 (resized spectral slope images)
- Depthwise separable convolutions reduce computational cost vs standard convolutions
- Residual connections in middle flow prevent vanishing gradients
- GlobalAveragePooling2D provides feature vectors for CatBoost ensemble
- Alpha channel removal: C_new = C + (255-C) * A/255 (Paper Eq. 24)
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.layers import (
    Conv2D, BatchNormalization, ReLU, SeparableConv2D,
    MaxPooling2D, GlobalAveragePooling2D, Dense,
    Add, Activation
)
from tensorflow.keras.optimizers import Adam
from PIL import Image


def depthwise_separable_conv(x, filters, kernel_size=3):
    """
    Depthwise separable convolution block (Paper Section III-D).

    Separable convolutions factorize a standard convolution into:
    1. Depthwise convolution: applies a single filter per input channel
    2. Pointwise convolution: 1x1 conv to combine depthwise outputs

    This reduces parameters from (K*K*C_in*C_out) to (K*K*C_in + C_in*C_out).

    Parameters
    ----------
    x : tf.Tensor
        Input tensor.
    filters : int
        Number of output filters.
    kernel_size : int
        Kernel size for depthwise convolution.

    Returns
    -------
    tf.Tensor
        Output tensor after SeparableConv2D -> BatchNorm -> ReLU.
    """
    x = SeparableConv2D(filters, kernel_size, padding='same')(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    return x


def build_custnet(input_shape=(244, 244, 3), num_classes=2, num_middle_blocks=3):
    """
    Build the complete CustomNet architecture (Paper Algorithm 3).

    Architecture:
        Input (244x244x3)
            |
        Entry Flow:
            Conv2D(32, 3x3, stride=2) -> BatchNorm -> ReLU
            Conv2D(64, 3x3) -> BatchNorm -> ReLU
            |
        Middle Flow (x num_middle_blocks):
            residual = x
            SeparableConv2D(128) -> BatchNorm -> ReLU
            SeparableConv2D(128) -> BatchNorm -> ReLU
            SeparableConv2D(128) -> BatchNorm -> ReLU
            x = Add([x, residual])
            |
        Exit Flow:
            residual = Conv2D(244, 1x1, stride=2) -> BatchNorm
            SeparableConv2D(244) -> BatchNorm -> ReLU
            SeparableConv2D(244) -> BatchNorm -> ReLU
            MaxPooling2D(3x3, stride=2)
            x = Add([x, residual])
            |
            residual2 = Conv2D(728, 1x1, stride=2) -> BatchNorm
            SeparableConv2D(728) -> BatchNorm -> ReLU
            SeparableConv2D(728) -> BatchNorm -> ReLU
            MaxPooling2D(3x3, stride=2)
            x = Add([x, residual2])
            |
        GlobalAveragePooling2D (name='gap')
        Dense(num_classes, softmax)

    Parameters
    ----------
    input_shape : tuple
        Input image shape (default: (244, 244, 3)).
    num_classes : int
        Number of output classes (default: 2 for HC/PD).
    num_middle_blocks : int
        Number of repeated middle flow blocks (default: 3).

    Returns
    -------
    model : tf.keras.Model
        Compiled CustomNet model.
    """
    inputs = Input(shape=input_shape)

    # ================================================================
    # Entry Flow
    # ================================================================
    x = Conv2D(32, 3, strides=2, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = Conv2D(64, 3, padding='same')(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)

    # ================================================================
    # Middle Flow: repeated blocks with residual connections
    # ================================================================
    for block in range(num_middle_blocks):
        residual = Conv2D(128, 1, padding='same')(x) if block == 0 else x
        if block == 0:
            residual = BatchNormalization()(residual)

        x = depthwise_separable_conv(x, 128)
        x = depthwise_separable_conv(x, 128)
        x = depthwise_separable_conv(x, 128)

        if x.shape[-1] != residual.shape[-1]:
            residual = Conv2D(128, 1, padding='same')(residual)
            residual = BatchNormalization()(residual)
        x = Add()([x, residual])

    # ================================================================
    # Exit Flow
    # ================================================================
    residual = Conv2D(244, 1, strides=2, padding='same')(x)
    residual = BatchNormalization()(residual)

    x = depthwise_separable_conv(x, 244)
    x = depthwise_separable_conv(x, 244)
    x = MaxPooling2D(3, strides=2, padding='same')(x)
    x = Add()([x, residual])

    residual2 = Conv2D(728, 1, strides=2, padding='same')(x)
    residual2 = BatchNormalization()(residual2)

    x = depthwise_separable_conv(x, 728)
    x = depthwise_separable_conv(x, 728)
    x = MaxPooling2D(3, strides=2, padding='same')(x)
    x = Add()([x, residual2])

    # ================================================================
    # Output: GAP -> Dense(softmax)
    # ================================================================
    x = GlobalAveragePooling2D(name='gap')(x)
    outputs = Dense(num_classes, activation='softmax', name='predictions')(x)

    model = Model(inputs, outputs, name='CustomNet')
    return model


def load_and_preprocess_image(img_path, target_size=(244, 244)):
    """
    Load image, convert RGBA to RGB, and resize to target_size.

    RGBA to RGB conversion uses Paper Eq. 24:
        C_new = C + (255 - C) * A / 255

    Where:
    - C is the existing channel value (R, G, or B)
    - A is the alpha value of the pixel
    - This effectively composites the image onto a white background

    Parameters
    ----------
    img_path : str
        Path to the spectral slope image.
    target_size : tuple
        Target dimensions (default: (244, 244)).

    Returns
    -------
    img_normalized : np.ndarray
        Preprocessed image as float32 array, shape (244, 244, 3), range [0, 1].
    """
    img = Image.open(img_path)

    # RGBA to RGB conversion (Paper Eq. 24)
    if img.mode == 'RGBA':
        rgba = np.array(img, dtype=np.float32)
        r, g, b, a = rgba[:, :, 0], rgba[:, :, 1], rgba[:, :, 2], rgba[:, :, 3]
        a_norm = a / 255.0
        # C_new = C + (255 - C) * (1 - A/255)
        r_new = r + (255 - r) * (1 - a_norm)
        g_new = g + (255 - g) * (1 - a_norm)
        b_new = b + (255 - b) * (1 - a_norm)
        rgb = np.stack([r_new, g_new, b_new], axis=-1).astype(np.uint8)
        img = Image.fromarray(rgb, 'RGB')
    elif img.mode != 'RGB':
        img = img.convert('RGB')

    # Resize to target dimensions
    img = img.resize(target_size, Image.LANCZOS)

    # Normalize to [0, 1] for model input
    return np.array(img, dtype=np.float32) / 255.0
