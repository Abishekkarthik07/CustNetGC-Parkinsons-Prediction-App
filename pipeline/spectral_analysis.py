"""
Spectral Analysis - Spectral Slopes Computation
=================================================
Implements spectral slopes analysis from Paper Section III-B.

From the combined L-mHP spectrograms, we compute:
1. Mean spectrum: average power across time for each frequency bin
2. Spectral slope: linear regression through the mean spectrum in dB

Key finding from the paper:
- PD patients show steeper spectral slopes with erratic energy distribution
- HC subjects show smoother, more gradual spectral slopes
- These differences are visually distinguishable in the spectral slope plots

The spectral slope images are rendered as 244x244 PNG images for CNN input.
"""

import numpy as np
import librosa
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import io


def compute_spectral_slopes(audio, sr):
    """
    Compute mean spectrum and spectral slope from the combined L-mHP spectrograms.

    The mean spectrum is the average power across time for each frequency bin.
    The spectral slope is a linear regression through the mean spectrum in dB.

    Process:
    1. Compute STFT of original, harmonic, and percussive components
    2. Average the three magnitude spectrograms (L-mHP combination)
    3. Compute mean spectrum across time frames
    4. Convert to dB scale
    5. Fit linear regression on log-frequency vs dB (spectral slope)

    Parameters
    ----------
    audio : np.ndarray
        Preprocessed audio signal.
    sr : int
        Sample rate in Hz.

    Returns
    -------
    frequencies : np.ndarray
        Frequency axis (positive frequencies only) in Hz.
    mean_spectrum_db : np.ndarray
        Mean spectrum in dB.
    spectral_slope_line : np.ndarray
        Fitted spectral slope line in dB.
    slope_value : float
        Slope coefficient (dB per decade).
    """
    n_fft = min(512, len(audio))
    hop_length = n_fft // 4

    # Full-resolution STFT of original signal
    D = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)

    # HPSS components
    harmonic, percussive = librosa.effects.hpss(audio)
    D_h = librosa.stft(harmonic, n_fft=n_fft, hop_length=hop_length)
    D_p = librosa.stft(percussive, n_fft=n_fft, hop_length=hop_length)

    # Combined L-mHP magnitude (average of three components)
    combined_magnitude = (np.abs(D) + np.abs(D_h) + np.abs(D_p)) / 3.0

    # Mean spectrum across time frames
    mean_spectrum = np.mean(combined_magnitude, axis=1)

    # Convert to dB with fixed reference
    mean_spectrum_db = 20 * np.log10(mean_spectrum + 1e-10)

    # Frequency axis
    frequencies = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Only positive frequencies
    valid = frequencies > 0
    freqs_valid = frequencies[valid]
    spectrum_valid = mean_spectrum_db[valid]

    # Spectral slope: linear regression on log-frequency vs dB
    log_freqs = np.log10(freqs_valid)
    slope, intercept, r_value, p_value, std_err = stats.linregress(
        log_freqs, spectrum_valid
    )
    spectral_slope_line = slope * log_freqs + intercept

    return freqs_valid, spectrum_valid, spectral_slope_line, slope


def render_spectral_slope_image(frequencies, mean_spectrum_db, spectral_slope_line,
                                target_size=(244, 244)):
    """
    Render spectral slope plot as a 244x244 image for CNN input.

    Style matches Paper Figure 6/7:
    - Blue solid line: Mean Spectrum
    - Red dashed line: Spectral Slope (linear fit)
    - X-axis: Frequency (Hz) on log scale
    - Y-axis: Amplitude (dB)

    Parameters
    ----------
    frequencies : np.ndarray
        Frequency axis in Hz.
    mean_spectrum_db : np.ndarray
        Mean spectrum in dB.
    spectral_slope_line : np.ndarray
        Fitted spectral slope line.
    target_size : tuple
        Output image dimensions (default: (244, 244)).

    Returns
    -------
    img_array : np.ndarray
        Image as uint8 RGB array, shape (244, 244, 3).
    """
    fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=100)

    ax.semilogx(frequencies, mean_spectrum_db, 'b-', linewidth=1.0,
                label='Mean Spectrum')
    ax.semilogx(frequencies, spectral_slope_line, 'r--', linewidth=1.5,
                label='Spectral Slope')

    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Amplitude (dB)')
    ax.set_title('Spectral Slopes')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Render to image buffer
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight',
                pad_inches=0.02, facecolor='white')
    plt.close(fig)
    buf.seek(0)

    # Load and resize to target dimensions
    img = Image.open(buf).convert('RGB')
    img = img.resize(target_size, Image.LANCZOS)

    return np.array(img, dtype=np.uint8)
