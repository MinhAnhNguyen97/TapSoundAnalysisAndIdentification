import librosa
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from scipy.signal import find_peaks

# === Configuration ===
AUDIO_FILE = '3b2f6fb5-8e0e-fcbf-fb26-93dcf5a0736d copy.wav'
#AUDIO_FILE = 'VC_ch2_force.WAV'
#AUDIO_FILE = 'f70_ch1_mic.WAV'
#AUDIO_FILE = 'f70_ch2_force.WAV'
#AUDIO_FILE = 'unlabeled_black_knuckle_ch1_mic.WAV'
#AUDIO_FILE = 'unlabeled_black_knuckle_ch2_force.WAV'
OUTPUT_CSV = 'inbox_fft.csv'
CLUSTER_THRESHOLD = 0.3
WINDOW_SEC = 0.05  # 50ms FFT window around tap
TOP_N_FREQS = 5

# === Load audio ===
y, sr = librosa.load(AUDIO_FILE, sr=22050)

# === Onset detection ===
onset_env = librosa.onset.onset_strength(y=y, sr=sr)
onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr)
onset_times = librosa.frames_to_time(onset_frames, sr=sr)
num_taps = len(onset_times)

# === Interval and cluster flags ===
tap_intervals = np.diff(onset_times)
cluster_flags = [
    'Cluster' if interval <= CLUSTER_THRESHOLD else 'Normal'
    for interval in tap_intervals
] + ['N/A']

# === Feature extraction ===
amplitudes = []
centroids = []
fft_peaks = []
fft_peaks_with_mags = []

# === Feature extraction ===
fft_peaks_with_mags = []

for t in onset_times:
    center_idx = int(t * sr)
    half_win = int((WINDOW_SEC / 2) * sr)
    start = max(0, center_idx - half_win)
    end = min(len(y), center_idx + half_win)
    segment = y[start:end]

    # Amplitude
    amp = np.max(np.abs(segment))
    amplitudes.append(amp)

    # Spectral Centroid
    if len(segment) > 0:
        sc = librosa.feature.spectral_centroid(y=segment, sr=sr)
        centroids.append(np.mean(sc))
    else:
        centroids.append(np.nan)

    # FFT Analysis
    if len(segment) > 0:
        windowed = segment * np.hanning(len(segment))
        fft = np.fft.rfft(windowed)
        freqs = np.fft.rfftfreq(len(windowed), 1/sr)
        magnitude = np.abs(fft)

        # Limit to 20–8000 Hz range
        valid = (freqs >= 20) & (freqs <= 8000)
        freqs = freqs[valid]
        magnitude = magnitude[valid]

        # Find peaks
        peaks, _ = find_peaks(magnitude)
        peak_freqs = freqs[peaks]
        peak_mags = magnitude[peaks]

        if len(peak_freqs) > 0:
            top_indices = np.argsort(peak_mags)[-TOP_N_FREQS:]
            top_freqs = np.round(peak_freqs[top_indices], 1)
            top_mags = np.round(peak_mags[top_indices], 4)
            peak_pairs = list(zip(top_freqs.tolist(), top_mags.tolist()))
            fft_peaks_with_mags.append(peak_pairs)
        else:
            fft_peaks_with_mags.append([])
    else:
        fft_peaks_with_mags.append([])


# === Timestamped run info ===
timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

# === Compile DataFrame ===
df = pd.DataFrame({
    'Tap Number': range(1, num_taps + 1),
    'Onset Time (s)': onset_times,
    'Interval Since Last Tap (s)': [np.nan] + list(tap_intervals),
    'Cluster Status': cluster_flags,
    'Peak Amplitude': amplitudes,
    'Spectral Centroid (Hz)': centroids,
    'Top Frequencies and Magnitudes': [str(f) for f in fft_peaks_with_mags],
    'Analysis Timestamp': timestamp
})

# === Save to CSV ===
df.to_csv(OUTPUT_CSV, index=False)
print(f" FFT-based tap profile saved to: {OUTPUT_CSV}")


