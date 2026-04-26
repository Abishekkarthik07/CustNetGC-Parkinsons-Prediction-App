"""
L-mHP Spectrogram Generation
==============================
Implements the L-mHP feature extraction from Paper Section III-B.

L-mHP combines three spectrogram representations:
- Log-Mel spectrogram (Paper Eq. 8-10)
- Harmonic spectrogram via HPSS (Paper Eq. 11-12)
- Percussive spectrogram via HPSS (Paper Eq. 13-16)

These spectrograms capture complementary acoustic information:
- Log-Mel: global acoustic properties and frequency distribution
- Harmonic: pitch-related features and vocal fold vibration patterns
- Percussive: transient features and rhythmic speech patterns
"""

import numpy as np
import librosa


def compute_lmhp_spectrograms(audio, sr):
    """
    Compute the L-mHP features from preprocessed audio.

    This function generates three spectrogram representations that together
    form the L-mHP feature used by the CustNetGC model.

    Log-Mel Spectrogram (Paper Eq. 8-10):
        1. Compute power spectrogram: S(t,f) = |STFT(x)|^2
        2. Apply Mel filterbank: M_n(t) = sum_f S(t,f) * H_n(f)
        3. Log transform: L_n(t) = log(M_n(t))

    Harmonic Spectrogram (Paper Eq. 11-12):
        1. HPSS separation: x = x_harmonic + x_percussive
        2. Compute Mel spectrogram of harmonic component
        3. H_mag(k,w) = magnitude of harmonic STFT
        4. H_log(k,w) = log(H_mag(k,w))

    Percussive Spectrogram (Paper Eq. 13-16):
        1. Use percussive component from HPSS
        2. Compute Mel spectrogram of percussive component
        3. Apply same log transform as harmonic

    Parameters
    ----------
    audio : np.ndarray
        Preprocessed audio signal (1D float array, 1 kHz, 3 seconds).
    sr : int
        Sample rate in Hz.

    Returns
    -------
    log_mel_db : np.ndarray
        Log-Mel spectrogram in dB, shape (n_mels, time_frames).
    harmonic_db : np.ndarray
        Harmonic spectrogram in dB, shape (n_mels, time_frames).
    percussive_db : np.ndarray
        Percussive spectrogram in dB, shape (n_mels, time_frames).
    """
    # FFT parameters
    n_fft = min(512, len(audio))
    hop_length = n_fft // 4
    n_mels = 64

    # ----------------------------------------------------------------
    # Log-Mel Spectrogram (Paper Eq. 8-10)
    # ----------------------------------------------------------------
    # Step 1: Power spectrogram S(t,f) = |STFT(x)|^2
    # Step 2: Mel filterbank M_n(t) = sum_f S(t,f) * H_n(f)
    S = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=n_fft,
        hop_length=hop_length, n_mels=n_mels,
        fmax=sr // 2
    )
    # Step 3: Log transform L_n(t) = log(M_n(t))
    log_mel_db = librosa.power_to_db(S, ref=np.max)

    # ----------------------------------------------------------------
    # Harmonic-Percussive Source Separation (HPSS)
    # ----------------------------------------------------------------
    # Separate audio into harmonic and percussive components
    # Harmonic: horizontally smooth in spectrogram (pitched sounds)
    # Percussive: vertically smooth in spectrogram (transient sounds)
    harmonic, percussive = librosa.effects.hpss(audio)

    # ----------------------------------------------------------------
    # Harmonic Spectrogram (Paper Eq. 11-12)
    # ----------------------------------------------------------------
    # H_mag(k,w) = |STFT(x_harmonic)|
    # H_log(k,w) = log(H_mag(k,w))
    S_harmonic = librosa.feature.melspectrogram(
        y=harmonic, sr=sr, n_fft=n_fft,
        hop_length=hop_length, n_mels=n_mels,
        fmax=sr // 2
    )
    harmonic_db = librosa.power_to_db(S_harmonic, ref=np.max)

    # ----------------------------------------------------------------
    # Percussive Spectrogram (Paper Eq. 13-16)
    # ----------------------------------------------------------------
    # Same process applied to percussive component
    S_percussive = librosa.feature.melspectrogram(
        y=percussive, sr=sr, n_fft=n_fft,
        hop_length=hop_length, n_mels=n_mels,
        fmax=sr // 2
    )
    percussive_db = librosa.power_to_db(S_percussive, ref=np.max)

    return log_mel_db, harmonic_db, percussive_db
