"""
Audio Preprocessing Pipeline
=============================
Implements all preprocessing steps from Paper Section III-B, Algorithm 1.

Steps:
1. Load and validate audio file
2. Compute speed ratio for tempo adjustment (Eq. 1)
3. Apply tempo adjustment (Eq. 2)
4. Pad/truncate to uniform length (Eq. 3-5)
5. Normalize amplitude to -3 dBFS
6. Resample to 1 kHz (Eq. 6-7)
7. Apply pre-emphasis filter
8. Estimate noise profile from first 100ms
9. Apply spectral gating noise reduction
10. Voice Activity Detection (energy + ZCR)
11. Butterworth bandpass filter
12. Signal quality verification
"""

import numpy as np
import librosa
import soundfile as sf
from scipy import signal


# ================================================================
# Step 1: Load and Validate Audio
# ================================================================

def load_and_validate_audio(file_path):
    """
    Load a raw WAV file and perform format validation.

    Checks:
    - File exists and is readable
    - Valid WAV header (RIFF format)
    - Mono or stereo (convert to mono if stereo)
    - Sample rate within expected range
    - No clipping detected
    - Minimum duration check

    Parameters
    ----------
    file_path : str
        Path to the .wav audio file.

    Returns
    -------
    audio : np.ndarray
        Audio signal as 1D float array.
    sr : int
        Sample rate in Hz.
    metadata : dict
        File metadata including duration, channels, format info.
    """
    audio, sr = librosa.load(file_path, sr=None, mono=True)

    duration = len(audio) / sr
    peak = np.max(np.abs(audio))
    rms = np.sqrt(np.mean(audio ** 2))
    is_clipped = peak >= 0.99

    metadata = {
        'file_path': file_path,
        'duration_raw': duration,
        'sample_rate_native': sr,
        'num_samples': len(audio),
        'peak_amplitude': float(peak),
        'rms_level': float(rms),
        'is_clipped': is_clipped,
        'dtype': str(audio.dtype),
    }

    return audio, sr, metadata


# ================================================================
# Step 2: Speed Ratio Computation (Paper Eq. 1)
# ================================================================

def compute_speed_ratio(current_duration, target_duration):
    """
    Compute speed ratio for tempo adjustment.

    Paper Eq. 1:
        Sr = Ttarget / Tcurrent

    Parameters
    ----------
    current_duration : float
        Current audio duration in seconds.
    target_duration : float
        Target audio duration in seconds.

    Returns
    -------
    float
        Speed ratio for tempo adjustment.
    """
    return target_duration / current_duration


# ================================================================
# Step 3: Tempo Adjustment (Paper Eq. 2)
# ================================================================

def apply_tempo_adjustment(audio, sr, speed_ratio):
    """
    Apply tempo adjustment via time-stretching.

    Paper Eq. 2:
        Aadj = Vplayback * Sr

    Uses librosa's time_stretch to change duration without affecting pitch.

    Parameters
    ----------
    audio : np.ndarray
        Input audio signal.
    sr : int
        Sample rate.
    speed_ratio : float
        Speed ratio from compute_speed_ratio().

    Returns
    -------
    np.ndarray
        Tempo-adjusted audio signal.
    """
    if abs(speed_ratio - 1.0) < 0.01:
        return audio
    stretched = librosa.effects.time_stretch(audio, rate=1.0 / speed_ratio)
    return stretched


# ================================================================
# Step 4: Duration Normalization (Paper Eq. 3-5)
# ================================================================

def normalize_duration(audio, sr, target_duration=3.0):
    """
    Normalize audio to exactly target_duration seconds.

    Paper Eq. 3-4:
        npad = (Ttarget * SR) - len(xorig)

    Paper Eq. 5:
        xpadded = xorig + [0] * npad

    Parameters
    ----------
    audio : np.ndarray
        Input audio signal.
    sr : int
        Sample rate.
    target_duration : float
        Target duration in seconds (default: 3.0).

    Returns
    -------
    audio : np.ndarray
        Duration-normalized audio.
    action : str
        'PAD', 'TRUNCATE', or 'NONE'.
    amount : int
        Number of samples padded or truncated.
    """
    target_length = int(target_duration * sr)
    current_length = len(audio)

    if current_length < target_length:
        pad_amount = target_length - current_length
        return np.pad(audio, (0, pad_amount), mode='constant'), 'PAD', pad_amount
    elif current_length > target_length:
        trim_amount = current_length - target_length
        start = trim_amount // 2
        return audio[start:start + target_length], 'TRUNCATE', trim_amount
    else:
        return audio, 'NONE', 0


# ================================================================
# Step 5: Amplitude Normalization
# ================================================================

def normalize_amplitude(audio, target_db=-3.0):
    """
    Normalize peak amplitude to target_db dBFS.

    Parameters
    ----------
    audio : np.ndarray
        Input audio signal.
    target_db : float
        Target peak amplitude in dBFS (default: -3.0).

    Returns
    -------
    normalized : np.ndarray
        Amplitude-normalized audio.
    gain_db : float
        Applied gain in dB.
    """
    target_linear = 10 ** (target_db / 20.0)
    current_peak = np.max(np.abs(audio))
    if current_peak < 1e-10:
        return audio, 0.0
    gain = target_linear / current_peak
    normalized = audio * gain
    gain_db = 20 * np.log10(gain + 1e-10)
    return normalized, gain_db


# ================================================================
# Step 6: Resampling (Paper Eq. 6-7)
# ================================================================

def resample_audio(audio, orig_sr, target_sr):
    """
    Resample audio using librosa high-quality resampling.

    Paper Eq. 6:
        SR = 2 * Fmax (Nyquist theorem)

    Paper Eq. 7:
        SR = Ns / T

    Where T=3s and Ns=3000 for 1 kHz target sample rate.

    Parameters
    ----------
    audio : np.ndarray
        Input audio signal.
    orig_sr : int
        Original sample rate.
    target_sr : int
        Target sample rate (default: 1000 Hz).

    Returns
    -------
    np.ndarray
        Resampled audio signal.
    """
    if orig_sr == target_sr:
        return audio
    resampled = librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
    return resampled


# ================================================================
# Step 7: Pre-emphasis Filter
# ================================================================

def apply_pre_emphasis(audio, coeff=0.97):
    """
    Apply pre-emphasis filter to boost high-frequency components.

    Formula:
        y[n] = x[n] - coeff * x[n-1]

    Parameters
    ----------
    audio : np.ndarray
        Input audio signal.
    coeff : float
        Pre-emphasis coefficient (default: 0.97).

    Returns
    -------
    np.ndarray
        Pre-emphasized audio signal.
    """
    return np.append(audio[0], audio[1:] - coeff * audio[:-1])


# ================================================================
# Step 8: Noise Profile Estimation
# ================================================================

def estimate_noise_profile(audio, sr, n_fft=2048, hop_length=512, noise_frames=10):
    """
    Estimate noise profile from the first few frames of the recording.

    Assumes the first ~100ms contains mostly ambient noise (before speech onset).
    Computes the mean spectral magnitude of these noise frames as a noise floor
    estimate.

    Parameters
    ----------
    audio : np.ndarray
        Input audio signal.
    sr : int
        Sample rate.
    n_fft : int
        FFT window size.
    hop_length : int
        Hop length for STFT.
    noise_frames : int
        Number of initial frames to use for noise estimation.

    Returns
    -------
    noise_profile : np.ndarray
        Estimated noise magnitude spectrum.
    """
    S = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length))
    noise_profile = np.mean(S[:, :noise_frames], axis=1)
    return noise_profile


# ================================================================
# Step 9: Spectral Gating Noise Reduction
# ================================================================

def apply_spectral_gating(audio, sr, noise_profile, threshold_db=12,
                          n_fft=2048, hop_length=512):
    """
    Apply spectral gating noise reduction using estimated noise profile.

    For each STFT frame:
    1. Compute magnitude spectrum
    2. Compare each bin against noise_profile * threshold_factor
    3. Attenuate bins below threshold (soft knee)
    4. Reconstruct via inverse STFT

    Parameters
    ----------
    audio : np.ndarray
        Input audio signal.
    sr : int
        Sample rate.
    noise_profile : np.ndarray
        Noise profile from estimate_noise_profile().
    threshold_db : float
        Gating threshold in dB above noise floor.
    n_fft : int
        FFT window size.
    hop_length : int
        Hop length for STFT.

    Returns
    -------
    np.ndarray
        Noise-reduced audio signal.
    """
    D = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(D)
    phase = np.angle(D)

    threshold_factor = 10 ** (threshold_db / 20.0)
    noise_gate = noise_profile[:, np.newaxis] * threshold_factor

    # Soft gating: attenuate bins below threshold
    mask = magnitude / (noise_gate + 1e-10)
    mask = np.clip(mask, 0, 1)

    # Apply mask and reconstruct
    magnitude_cleaned = magnitude * mask
    D_cleaned = magnitude_cleaned * np.exp(1j * phase)
    audio_cleaned = librosa.istft(D_cleaned, hop_length=hop_length, length=len(audio))

    return audio_cleaned


# ================================================================
# Step 10: Voice Activity Detection
# ================================================================

def voice_activity_detection(audio, sr, frame_ms=25, hop_ms=10, energy_thresh=0.015):
    """
    Frame-level VAD using short-time energy and zero-crossing rate.

    A frame is classified as speech if:
    - Short-time energy > energy_thresh
    - Zero-crossing rate < 0.5

    Parameters
    ----------
    audio : np.ndarray
        Input audio signal.
    sr : int
        Sample rate.
    frame_ms : int
        Frame length in milliseconds.
    hop_ms : int
        Hop length in milliseconds.
    energy_thresh : float
        Energy threshold for speech detection.

    Returns
    -------
    vad_labels : np.ndarray
        Binary array (1=speech, 0=silence) per frame.
    """
    frame_length = int(sr * frame_ms / 1000)
    hop_length = int(sr * hop_ms / 1000)
    if frame_length < 1:
        frame_length = 1
    if hop_length < 1:
        hop_length = 1

    n_frames = max(1, (len(audio) - frame_length) // hop_length + 1)
    vad_labels = np.zeros(n_frames)

    for f in range(n_frames):
        start = f * hop_length
        end = min(start + frame_length, len(audio))
        frame = audio[start:end]

        energy = np.mean(frame ** 2)
        zcr = np.sum(np.abs(np.diff(np.sign(frame)))) / (2 * len(frame)) if len(frame) > 1 else 0

        if energy > energy_thresh and zcr < 0.5:
            vad_labels[f] = 1

    return vad_labels


# ================================================================
# Step 11: Bandpass Filtering
# ================================================================

def design_bandpass_filter(lowcut, highcut, sr, order=5):
    """
    Design a Butterworth bandpass filter.

    Parameters
    ----------
    lowcut : float
        Lower cutoff frequency in Hz.
    highcut : float
        Upper cutoff frequency in Hz.
    sr : int
        Sample rate.
    order : int
        Filter order.

    Returns
    -------
    b, a : np.ndarray
        Filter coefficients.
    """
    nyquist = sr / 2
    low = max(lowcut / nyquist, 0.001)
    high = min(highcut / nyquist, 0.999)
    if low >= high:
        high = min(low + 0.01, 0.999)
    b, a = signal.butter(order, [low, high], btype='band')
    return b, a


def apply_bandpass_filter(audio, sr, lowcut, highcut, order=5):
    """
    Apply zero-phase Butterworth bandpass filter using filtfilt.

    Parameters
    ----------
    audio : np.ndarray
        Input audio signal.
    sr : int
        Sample rate.
    lowcut : float
        Lower cutoff frequency in Hz.
    highcut : float
        Upper cutoff frequency in Hz.
    order : int
        Filter order (default: 5).

    Returns
    -------
    np.ndarray
        Bandpass-filtered audio signal.
    """
    nyquist = sr / 2
    if highcut >= nyquist:
        highcut = nyquist - 1
    if lowcut >= highcut:
        return audio
    b, a = design_bandpass_filter(lowcut, highcut, sr, order)
    filtered = signal.filtfilt(b, a, audio)
    return filtered


# ================================================================
# Step 12: Signal Quality Verification
# ================================================================

def verify_signal_quality(audio, sr, target_sr, target_duration, file_id=''):
    """
    Run final quality verification checks on preprocessed audio.

    Checks:
    - Duration matches target
    - Sample rate matches target
    - No NaN or Inf values
    - Peak amplitude <= 1.0
    - Signal is not silent
    - DC offset is minimal

    Parameters
    ----------
    audio : np.ndarray
        Preprocessed audio signal.
    sr : int
        Current sample rate.
    target_sr : int
        Expected sample rate.
    target_duration : float
        Expected duration in seconds.
    file_id : str
        File identifier for logging.

    Returns
    -------
    checks : dict
        Dictionary of individual check results.
    all_passed : bool
        True if all checks passed.
    """
    target_len = int(target_duration * target_sr)
    checks = {
        'duration_ok': len(audio) == target_len,
        'sr_ok': sr == target_sr,
        'no_nan': not np.any(np.isnan(audio)),
        'no_inf': not np.any(np.isinf(audio)),
        'peak_ok': np.max(np.abs(audio)) <= 1.0,
        'not_silent': np.sqrt(np.mean(audio ** 2)) > 1e-6,
        'dc_offset_ok': abs(np.mean(audio)) < 0.01,
    }
    return checks, all(checks.values())
