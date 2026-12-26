
import numpy as np
import matplotlib.pyplot as plt
from scipy.io.wavfile import write, read
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, sosfiltfilt

# -------------------------------------------------
# STEP 1: Generate a synthetic speech-like signal
# -------------------------------------------------

fs = 16000
duration = 3

t = np.arange(int(fs * duration)) / fs

signal1 = 0.6 * np.sin(2 * np.pi * 300 * t)
signal2 = 0.3 * np.sin(2 * np.pi * 600 * t)
signal3 = 0.2 * np.sin(2 * np.pi * 900 * t)

clean_signal = signal1 + signal2 + signal3

# Add random noise
np.random.seed(42)
noise = 0.2 * np.random.randn(len(t))

noisy_signal = clean_signal + noise

# Normalize and save noisy audio
noisy_signal = noisy_signal / np.max(np.abs(noisy_signal))
noisy_int = np.int16(noisy_signal * 32767)

write("speech.wav", fs, noisy_int)

# -------------------------------------------------
# STEP 2: Read the noisy audio file
# -------------------------------------------------

fs, audio = read("speech.wav")

audio = audio.astype(float) / 32767
time = np.arange(len(audio)) / fs

# -------------------------------------------------
# STEP 3: Design Butterworth bandpass filter
# -------------------------------------------------

lowcut = 200
highcut = 3400

sos = butter(
    4,
    [lowcut, highcut],
    btype="bandpass",
    fs=fs,
    output="sos"
)

# Apply zero-phase filtering
filtered_signal = sosfiltfilt(sos, audio)

# -------------------------------------------------
# STEP 4: Plot time-domain comparison
# -------------------------------------------------

plt.figure(figsize=(12, 4))
# Display only the first 0.05 seconds
display_samples = int(0.05 * fs)

plt.plot(
    time[:display_samples],
    audio[:display_samples],
    alpha=0.5,
    label="Noisy Signal"
)

plt.plot(
    time[:display_samples],
    filtered_signal[:display_samples],
    label="Filtered Signal"
)

plt.plot(
    time[:display_samples],
    clean_signal[:display_samples],
    "--",
    label="Original Clean Signal"
)

plt.title("Audio Noise Reduction Using Butterworth Filter")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig(
    "audio_time_domain_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# -------------------------------------------------
# STEP 5: Calculate frequency spectra
# -------------------------------------------------

N = len(audio)

freq = rfftfreq(N, 1 / fs)

noisy_spectrum = np.abs(rfft(audio)) / N
filtered_spectrum = np.abs(rfft(filtered_signal)) / N

# -------------------------------------------------
# STEP 6: Plot frequency-domain comparison
# -------------------------------------------------

plt.figure(figsize=(12, 4))

plt.plot(freq, noisy_spectrum, label="Noisy Signal Spectrum")
plt.plot(freq, filtered_spectrum, label="Filtered Signal Spectrum")

plt.title("Frequency Spectrum Before and After Noise Reduction")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.xlim(0, 5000)
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig(
    "audio_frequency_spectrum_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# -------------------------------------------------
# STEP 7: Save the filtered audio
# -------------------------------------------------

filtered_signal = filtered_signal / np.max(np.abs(filtered_signal))

filtered_int = np.int16(filtered_signal * 32767)

write("cleaned.wav", fs, filtered_int)

print("Audio noise reduction completed successfully.")
print("Generated files:")
print("1. speech.wav")
print("2. cleaned.wav")
print("3. audio_time_domain_comparison.png")
print("4. audio_frequency_spectrum_comparison.png")
