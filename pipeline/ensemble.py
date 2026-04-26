"""
CatBoost Ensemble - Feature Extraction & Ensemble Prediction
=============================================================
Implements the CatBoost boosting stage from Paper Section III-D.

The CustNetGC Boosted model combines:
1. CNN features extracted from the GlobalAveragePooling2D (GAP) layer
2. CatBoost gradient boosting classifier trained on CNN features
3. Weighted ensemble: P_ensemble = 0.6 * P_CNN + 0.4 * P_CatBoost

This ensemble approach enhances classification robustness by combining
the CNN's hierarchical feature learning with CatBoost's gradient boosting.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from catboost import CatBoostClassifier


# === Training Configuration ===
ENSEMBLE_CONFIG = {
    'catboost_iterations': 1000,
    'catboost_learning_rate': 0.1,
    'catboost_depth': 6,
    'catboost_loss': 'MultiClass',
    'ensemble_weight_cnn': 0.6,
    'ensemble_weight_catboost': 0.4,
    'random_seed': 42,
}


def extract_cnn_features(model, images, layer_name='gap'):
    """
    Extract feature vectors from the GlobalAveragePooling2D layer.

    The GAP layer compresses each feature map into a single value by
    computing the spatial average, producing a compact feature vector
    that captures the learned representations from the CNN.

    Parameters
    ----------
    model : tf.keras.Model
        Trained CustomNet CNN model.
    images : np.ndarray
        Input images, shape (N, 244, 244, 3), float32 in [0, 1].
    layer_name : str
        Name of the feature extraction layer (default: 'gap').

    Returns
    -------
    features : np.ndarray
        Feature vectors, shape (N, num_features).
    """
    feature_model = Model(
        inputs=model.input,
        outputs=model.get_layer(layer_name).output
    )
    features = feature_model.predict(images, verbose=0)
    return features


def build_catboost_classifier(iterations=1000, learning_rate=0.1, depth=6,
                               random_seed=42):
    """
    Build and configure the CatBoost gradient boosting classifier.

    CatBoost is chosen for its:
    - Native handling of categorical features
    - Ordered boosting to reduce overfitting
    - Fast GPU training support
    - Robust performance on small datasets

    Parameters
    ----------
    iterations : int
        Number of boosting iterations (default: 1000).
    learning_rate : float
        Learning rate (default: 0.1).
    depth : int
        Maximum tree depth (default: 6).
    random_seed : int
        Random seed for reproducibility.

    Returns
    -------
    model : CatBoostClassifier
        Configured CatBoost classifier (untrained).
    """
    model = CatBoostClassifier(
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        loss_function=ENSEMBLE_CONFIG['catboost_loss'],
        eval_metric='Accuracy',
        random_seed=random_seed,
        verbose=0,
    )
    return model


def train_catboost(catboost_model, X_train, y_train, X_val=None, y_val=None):
    """
    Train the CatBoost classifier on CNN-extracted features.

    Parameters
    ----------
    catboost_model : CatBoostClassifier
        Configured CatBoost model from build_catboost_classifier().
    X_train : np.ndarray
        Training feature vectors from extract_cnn_features().
    y_train : np.ndarray
        Training labels (0=HC, 1=PD).
    X_val : np.ndarray, optional
        Validation feature vectors.
    y_val : np.ndarray, optional
        Validation labels.

    Returns
    -------
    catboost_model : CatBoostClassifier
        Trained CatBoost model.
    """
    eval_set = (X_val, y_val) if X_val is not None else None
    catboost_model.fit(
        X_train, y_train,
        eval_set=eval_set,
        verbose=100,
    )
    return catboost_model


def ensemble_predict(cnn_probs, cb_probs, w_cnn=0.6, w_catboost=0.4):
    """
    CustNetGC Boosted ensemble prediction.

    Combines CNN softmax probabilities with CatBoost class probabilities
    using a weighted average:

        P_ensemble = w_cnn * P_CNN + w_catboost * P_CatBoost

    Default weights: 0.6 (CNN) + 0.4 (CatBoost) as specified in the paper.

    Parameters
    ----------
    cnn_probs : np.ndarray
        CNN softmax probabilities, shape (N, num_classes).
    cb_probs : np.ndarray
        CatBoost class probabilities, shape (N, num_classes).
    w_cnn : float
        Weight for CNN predictions (default: 0.6).
    w_catboost : float
        Weight for CatBoost predictions (default: 0.4).

    Returns
    -------
    ensemble_probs : np.ndarray
        Weighted ensemble probabilities, shape (N, num_classes).
    predictions : np.ndarray
        Predicted class indices, shape (N,).
    """
    ensemble_probs = w_cnn * cnn_probs + w_catboost * cb_probs
    predictions = np.argmax(ensemble_probs, axis=1)
    return ensemble_probs, predictions


def full_ensemble_predict(cnn_model, catboost_model, images,
                          w_cnn=0.6, w_catboost=0.4):
    """
    Run the complete CustNetGC Boosted ensemble prediction pipeline.

    1. Get CNN predictions from forward pass
    2. Extract features from GAP layer
    3. Get CatBoost predictions on extracted features
    4. Compute weighted ensemble

    Parameters
    ----------
    cnn_model : tf.keras.Model
        Trained CustomNet CNN model.
    catboost_model : CatBoostClassifier
        Trained CatBoost classifier.
    images : np.ndarray
        Input images, shape (N, 244, 244, 3).
    w_cnn : float
        CNN ensemble weight (default: 0.6).
    w_catboost : float
        CatBoost ensemble weight (default: 0.4).

    Returns
    -------
    dict
        Dictionary containing:
        - 'ensemble_probs': weighted ensemble probabilities
        - 'predictions': predicted class indices
        - 'cnn_probs': raw CNN probabilities
        - 'catboost_probs': raw CatBoost probabilities
        - 'cnn_features': extracted GAP layer features
    """
    # CNN forward pass
    cnn_probs = cnn_model.predict(images, verbose=0)

    # Extract features from GAP layer for CatBoost
    cnn_features = extract_cnn_features(cnn_model, images, layer_name='gap')

    # CatBoost prediction
    cb_probs = catboost_model.predict_proba(cnn_features)

    # Weighted ensemble fusion
    ensemble_probs, predictions = ensemble_predict(
        cnn_probs, cb_probs, w_cnn, w_catboost
    )

    return {
        'ensemble_probs': ensemble_probs,
        'predictions': predictions,
        'cnn_probs': cnn_probs,
        'catboost_probs': cb_probs,
        'cnn_features': cnn_features,
    }
