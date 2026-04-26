"""
CustNetGC Boosted Pipeline - Main Orchestrator
================================================
End-to-end pipeline for Parkinson's Disease detection from voice recordings.

This module ties together all pipeline stages:
1. Audio Preprocessing (tempo adjustment, normalization, noise reduction, etc.)
2. L-mHP Feature Extraction (Log-Mel, Harmonic, Percussive spectrograms)
3. Spectral Analysis (spectral slopes computation and image rendering)
4. Grad-CAM Visualization (class activation mapping on spectral slopes)
5. CustNetGC Classification (CustomNet CNN with depthwise separable convolutions)
6. CatBoost Ensemble (gradient boosting on CNN features + ensemble fusion)

Paper Reference:
    "A Novel CustNetGC Boosted Model with Spectral Features for
     Parkinson's Disease Prediction"
"""

import numpy as np
from pipeline.preprocessing import (
    load_and_validate_audio,
    compute_speed_ratio,
    apply_tempo_adjustment,
    normalize_duration,
    normalize_amplitude,
    resample_audio,
    apply_pre_emphasis,
    estimate_noise_profile,
    apply_spectral_gating,
    voice_activity_detection,
    apply_bandpass_filter,
    verify_signal_quality,
)
from pipeline.spectrogram import compute_lmhp_spectrograms
from pipeline.spectral_analysis import compute_spectral_slopes, render_spectral_slope_image
from pipeline.gradcam import compute_gradcam, generate_gradcam_overlay
from pipeline.custnetgc import build_custnet, load_and_preprocess_image
from pipeline.ensemble import (
    extract_cnn_features,
    build_catboost_classifier,
    ensemble_predict,
)


# === Trained Weight Loading ===
import os

_CNN_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'custnetgc_cnn.keras')
_CATBOOST_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'catboost.cbm')

_cached_cnn = None
_cached_catboost = None


def _load_trained_models():
    """Load the trained CustNet CNN and CatBoost classifier from models/."""
    global _cached_cnn, _cached_catboost
    if _cached_cnn is not None and _cached_catboost is not None:
        return _cached_cnn, _cached_catboost

    if not os.path.exists(_CNN_WEIGHTS_PATH):
        raise FileNotFoundError(
            f"Trained CustNet weights not found at {_CNN_WEIGHTS_PATH}. "
            "Run notebook/CustNetGC_Research.ipynb to regenerate."
        )
    if not os.path.exists(_CATBOOST_WEIGHTS_PATH):
        raise FileNotFoundError(
            f"Trained CatBoost weights not found at {_CATBOOST_WEIGHTS_PATH}. "
            "Run notebook/CustNetGC_Research.ipynb to regenerate."
        )

    from tensorflow.keras.models import load_model as _keras_load_model
    from catboost import CatBoostClassifier as _CBC

    _cached_cnn = _keras_load_model(_CNN_WEIGHTS_PATH)
    _cached_catboost = _CBC()
    _cached_catboost.load_model(_CATBOOST_WEIGHTS_PATH)
    return _cached_cnn, _cached_catboost


# === Pipeline Configuration (Paper Section III) ===
PIPELINE_CONFIG = {
    'target_duration': 3.0,         # seconds (Paper Eq. 1-5)
    'target_sr': 1000,              # 1 kHz sample rate (Paper Eq. 6-7)
    'pre_emphasis_coeff': 0.97,     # Pre-emphasis filter coefficient
    'amplitude_ref_db': -3.0,       # Target peak amplitude in dBFS
    'noise_threshold_db': 12,       # Spectral gating threshold
    'vad_energy_thresh': 0.015,     # VAD energy threshold
    'vad_frame_ms': 25,             # VAD frame length in ms
    'vad_hop_ms': 10,               # VAD hop length in ms
    'bandpass_lowcut': 50,          # Bandpass filter low cutoff (Hz)
    'bandpass_highcut': 450,        # Bandpass filter high cutoff (Hz)
    'bandpass_order': 5,            # Butterworth filter order
    'n_fft': 512,                   # FFT window size
    'n_mels': 64,                   # Number of Mel bands
    'image_size': (244, 244),       # CNN input image size
    'num_classes': 2,               # HC=0, PD=1
    'cnn_epochs': 100,              # Training epochs
    'cnn_learning_rate': 0.001,     # Adam learning rate
    'catboost_iterations': 1000,    # CatBoost iterations
    'catboost_depth': 6,            # CatBoost tree depth
    'ensemble_weight_cnn': 0.6,     # CNN weight in ensemble
    'ensemble_weight_catboost': 0.4,  # CatBoost weight in ensemble
}


def run_full_pipeline(audio_path):
    """
    Run the complete CustNetGC Boosted pipeline on a single audio file.

    Parameters
    ----------
    audio_path : str
        Path to the input .wav audio file.

    Returns
    -------
    dict
        Dictionary containing:
        - 'prediction': int (0=HC, 1=PD)
        - 'confidence': float (ensemble probability)
        - 'class_name': str ('HC' or 'PD')
        - 'cnn_probs': np.ndarray (CNN softmax probabilities)
        - 'catboost_probs': np.ndarray (CatBoost probabilities)
        - 'ensemble_probs': np.ndarray (weighted ensemble probabilities)
        - 'gradcam_heatmap': np.ndarray (Grad-CAM heatmap)
        - 'spectrograms': dict (log_mel, harmonic, percussive)
        - 'spectral_slopes': dict (frequencies, spectrum, slope_line)
    """
    config = PIPELINE_CONFIG

    # ================================================================
    # PHASE 1: Audio Preprocessing (Paper Section III-B, Algorithm 1)
    # ================================================================

    # Step 1: Load and validate audio file
    audio, sr, metadata = load_and_validate_audio(audio_path)

    # Step 2: Compute speed ratio for tempo adjustment (Paper Eq. 1)
    speed_ratio = compute_speed_ratio(
        current_duration=metadata['duration_raw'],
        target_duration=config['target_duration']
    )

    # Step 3: Apply tempo adjustment (Paper Eq. 2)
    audio = apply_tempo_adjustment(audio, sr, speed_ratio)

    # Step 4: Pad/truncate to uniform length (Paper Eq. 3-5)
    audio, pad_action, pad_amount = normalize_duration(
        audio, sr, target_duration=config['target_duration']
    )

    # Step 5: Normalize amplitude to -3 dBFS
    audio, gain_db = normalize_amplitude(audio, target_db=config['amplitude_ref_db'])

    # Step 6: Resample to 1 kHz (Paper Eq. 6-7)
    audio = resample_audio(audio, orig_sr=sr, target_sr=config['target_sr'])
    sr = config['target_sr']

    # Step 7: Apply pre-emphasis filter
    audio = apply_pre_emphasis(audio, coeff=config['pre_emphasis_coeff'])

    # Step 8: Estimate noise profile from first 100ms
    noise_profile = estimate_noise_profile(audio, sr)

    # Step 9: Apply spectral gating noise reduction
    audio = apply_spectral_gating(
        audio, sr, noise_profile, threshold_db=config['noise_threshold_db']
    )

    # Step 10: Voice Activity Detection
    vad_labels = voice_activity_detection(
        audio, sr,
        frame_ms=config['vad_frame_ms'],
        hop_ms=config['vad_hop_ms'],
        energy_thresh=config['vad_energy_thresh']
    )

    # Step 11: Butterworth bandpass filter
    audio = apply_bandpass_filter(
        audio, sr,
        lowcut=config['bandpass_lowcut'],
        highcut=config['bandpass_highcut'],
        order=config['bandpass_order']
    )

    # Final quality verification
    checks, all_passed = verify_signal_quality(
        audio, sr, config['target_sr'], config['target_duration']
    )

    # ================================================================
    # PHASE 2: L-mHP Feature Extraction (Paper Section III-B, Eq. 8-16)
    # ================================================================

    # Compute Log-Mel, Harmonic, and Percussive spectrograms
    log_mel_db, harmonic_db, percussive_db = compute_lmhp_spectrograms(audio, sr)

    # ================================================================
    # PHASE 3: Spectral Analysis (Paper Section III-B)
    # ================================================================

    # Compute spectral slopes from combined L-mHP
    frequencies, mean_spectrum_db, slope_line, slope_value = compute_spectral_slopes(
        audio, sr
    )

    # Render spectral slope as 244x244 image for CNN input
    slope_image = render_spectral_slope_image(
        frequencies, mean_spectrum_db, slope_line,
        target_size=config['image_size']
    )

    # Convert RGBA to RGB (Paper Eq. 24)
    if slope_image.shape[-1] == 4:
        rgba = slope_image.astype(np.float32)
        r, g, b, a = rgba[:,:,0], rgba[:,:,1], rgba[:,:,2], rgba[:,:,3]
        a_norm = a / 255.0
        r_new = r + (255 - r) * (1 - a_norm)
        g_new = g + (255 - g) * (1 - a_norm)
        b_new = b + (255 - b) * (1 - a_norm)
        slope_image = np.stack([r_new, g_new, b_new], axis=-1).astype(np.uint8)

    # ================================================================
    # Load trained models (cached after first call) — used in Phases 4-6
    # ================================================================
    cnn_model, catboost_model = _load_trained_models()
    gradcam_model = cnn_model  # Grad-CAM uses the same trained CNN

    # ================================================================
    # PHASE 4: Grad-CAM Visualization (Paper Algorithm 2, Eq. 17-23)
    # ================================================================

    # Normalize image for model input
    img_normalized = slope_image.astype(np.float32) / 255.0

    # Compute Grad-CAM heatmap
    heatmap = compute_gradcam(gradcam_model, img_normalized)

    # Generate Grad-CAM overlay on spectral slope image
    gradcam_overlay = generate_gradcam_overlay(img_normalized, heatmap)

    # ================================================================
    # PHASE 5: CustNetGC Classification (Paper Section III-D, Algorithm 3)
    # ================================================================

    # Forward pass through trained CNN
    img_batch = np.expand_dims(gradcam_overlay, axis=0)
    cnn_probs = cnn_model.predict(img_batch, verbose=0)

    # ================================================================
    # PHASE 6: CatBoost Ensemble (Paper Section III-D)
    # ================================================================

    # Extract CNN feature vectors from GAP layer
    cnn_features = extract_cnn_features(cnn_model, img_batch, layer_name='gap')

    # CatBoost prediction (using the trained ensemble model)
    cb_probs = catboost_model.predict_proba(cnn_features)

    # Ensemble: 0.6 * CNN + 0.4 * CatBoost
    ensemble_probs, prediction = ensemble_predict(
        cnn_probs, cb_probs,
        w_cnn=config['ensemble_weight_cnn'],
        w_catboost=config['ensemble_weight_catboost']
    )

    class_names = ['HC', 'PD']
    predicted_class = class_names[prediction]
    confidence = float(ensemble_probs[0][prediction])

    return {
        'prediction': prediction,
        'confidence': confidence,
        'class_name': predicted_class,
        'cnn_probs': cnn_probs,
        'catboost_probs': cb_probs,
        'ensemble_probs': ensemble_probs,
        'gradcam_heatmap': heatmap,
        'spectrograms': {
            'log_mel': log_mel_db,
            'harmonic': harmonic_db,
            'percussive': percussive_db,
        },
        'spectral_slopes': {
            'frequencies': frequencies,
            'mean_spectrum_db': mean_spectrum_db,
            'slope_line': slope_line,
            'slope_value': slope_value,
        },
    }
