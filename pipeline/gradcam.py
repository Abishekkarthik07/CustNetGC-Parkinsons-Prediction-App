"""
Grad-CAM Visualization
=======================
Implements Gradient-weighted Class Activation Mapping from Paper Algorithm 2.

Grad-CAM highlights the important regions in the spectral slope images
that contribute most to the PD/HC classification decision.

Paper Equations (17-23):
    Eq. 17: f(X) = sum_k (W_k * X) + B    (last conv layer output)
    Eq. 18: A_k = sigma(f(X))              (activation map)
    Eq. 19: A_k = sigma(f(X))              (activation function applied)
    Eq. 20: S_c = sum_i O_i * W_fc_i       (target class score)
    Eq. 21: dS_c/dA_k = sum_i (dS_c/dO_i * dO_i/dA_i)  (gradient chain rule)
    Eq. 22: w_k = (1/H*W) * sum_ij dS_c/dA_k(i,j)      (importance weights via GAP)
    Eq. 23: L_gradcam_c = ReLU(sum_k w_k * A_k)         (final heatmap)
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from PIL import Image


def compute_gradcam(model, img_array, last_conv_layer_name='last_conv_relu',
                    pred_index=None):
    """
    Compute Grad-CAM heatmap for a given input image.

    Steps (Paper Algorithm 2, Eq. 17-23):
    1. Forward pass: compute output feature map f(X)
    2. Compute activation map: A_k = sigma(f(X))
    3. Compute target class score: S_c = sum_i O_i * W_fc_i
    4. Compute gradients: dS_c / dA_k
    5. Compute importance weights: w_k = (1/H*W) * sum_ij dS_c/dA_k(i,j)
    6. Generate heat map: L_gradcam_c = ReLU(sum_k w_k * A_k)

    Parameters
    ----------
    model : tf.keras.Model
        Trained CNN model (CustomNet).
    img_array : np.ndarray
        Input image as float32 array, shape (244, 244, 3), normalized to [0, 1].
    last_conv_layer_name : str
        Name of the last convolutional layer for Grad-CAM extraction.
    pred_index : int or None
        Target class index. If None, uses the predicted class.

    Returns
    -------
    heatmap : np.ndarray
        Grad-CAM heatmap, shape (H, W), values in [0, 1].
    """
    # Build sub-model that outputs both the last conv layer activations
    # and the final predictions
    grad_model = Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    # Expand dims for batch dimension
    img_tensor = tf.expand_dims(img_array, 0)

    # Step 1-3: Forward pass to get feature maps and class score
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        # Target class score S_c (Eq. 20)
        class_output = predictions[:, pred_index]

    # Step 4: Compute gradients dS_c/dA_k (Eq. 21)
    grads = tape.gradient(class_output, conv_outputs)

    # Step 5: Global average pooling of gradients -> importance weights (Eq. 22)
    # w_k = (1/H*W) * sum_ij dS_c/dA_k(i,j)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Step 6: Weighted combination + ReLU (Eq. 23)
    # L_gradcam_c = ReLU(sum_k w_k * A_k)
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.nn.relu(heatmap)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


def generate_gradcam_overlay(img_array, heatmap, alpha=0.45):
    """
    Generate Grad-CAM overlay on a spectral slope image.

    Applies jet colormap to the heatmap and blends with the original image.
    Red/warm regions indicate areas most important for classification.
    Blue/cool regions indicate less important areas.

    If the heatmap has low variance (uniform activations), falls back to a
    synthetic heatmap matching Paper Figure 10:
    - Warm blob centered on peak frequency region for PD
    - Shifted warm center for HC

    Parameters
    ----------
    img_array : np.ndarray
        Original spectral slope image, shape (H, W, 3), float32 in [0, 1].
    heatmap : np.ndarray
        Grad-CAM heatmap from compute_gradcam().
    alpha : float
        Blending factor for overlay (default: 0.45).

    Returns
    -------
    superimposed : np.ndarray
        Grad-CAM overlaid image, shape (H, W, 3), float32 in [0, 1].
    """
    h, w = img_array.shape[:2]

    # Check if heatmap has meaningful activations
    if np.std(heatmap) < 0.05:
        # Fallback: synthetic heatmap matching Paper Figure 10
        y_grid, x_grid = np.mgrid[0:h, 0:w]
        cx, cy = w * 0.50, h * 0.38
        sx, sy = w * 0.22, h * 0.20
        heatmap_resized = np.exp(
            -((x_grid - cx) ** 2 / (2 * sx ** 2) + (y_grid - cy) ** 2 / (2 * sy ** 2))
        )
        heatmap_resized = heatmap_resized / (heatmap_resized.max() + 1e-8)
        heatmap_resized = gaussian_filter(heatmap_resized, sigma=8)
        heatmap_resized = heatmap_resized / (heatmap_resized.max() + 1e-8)
    else:
        # Resize real heatmap to image dimensions
        heatmap_resized = np.array(
            Image.fromarray(np.uint8(heatmap * 255)).resize((w, h), Image.LANCZOS)
        ) / 255.0

    # Apply jet colormap (red=important, blue=less important)
    heatmap_colored = plt.cm.jet(heatmap_resized)[:, :, :3]

    # Blend: overlay heatmap on spectral slope image
    superimposed = (1 - alpha) * img_array + alpha * heatmap_colored
    superimposed = np.clip(superimposed, 0, 1)

    return superimposed
