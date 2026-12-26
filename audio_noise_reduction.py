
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

# Apply a Hann window to reduce spectral leakage
window = np.hanning(N)

# Calculate frequency spectra
noisy_spectrum = np.abs(rfft(audio * window))
filtered_spectrum = np.abs(rfft(filtered_signal * window))
clean_spectrum = np.abs(rfft(clean_signal * window))

# Use a common reference for fair comparison
reference = np.max(noisy_spectrum)

# Convert magnitude to decibels (dB)
noisy_db = 20 * np.log10(
    np.maximum(noisy_spectrum / reference, 1e-6)
)

filtered_db = 20 * np.log10(
    np.maximum(filtered_spectrum / reference, 1e-6)
)

clean_db = 20 * np.log10(
    np.maximum(clean_spectrum / reference, 1e-6)
)


# -------------------------------------------------
# STEP 6: Plot frequency-domain comparison
# -------------------------------------------------

fig, ax = plt.subplots(
    3, 1,
    figsize=(12, 9),
    sharex=True,
    sharey=True
)

# Plot 1: Noisy signal spectrum
ax[0].plot(freq, noisy_db, color="blue")

ax[0].set_title(
    "Frequency Spectrum of Noisy Signal"
)

ax[0].set_ylabel("Magnitude (dB)")
ax[0].grid(True)


# Plot 2: Filtered signal spectrum
ax[1].plot(freq, filtered_db, color="red")

ax[1].set_title(
    "Frequency Spectrum of Filtered Signal"
)

ax[1].set_ylabel("Magnitude (dB)")
ax[1].grid(True)


# Plot 3: Original clean signal spectrum
ax[2].plot(freq, clean_db, color="green")

ax[2].set_title(
    "Frequency Spectrum of Original Clean Signal"
)

ax[2].set_xlabel("Frequency (Hz)")
ax[2].set_ylabel("Magnitude (dB)")
ax[2].grid(True)


# Display full frequency range
ax[2].set_xlim(0, fs / 2)

# Use same magnitude scale for all plots
ax[2].set_ylim(-120, 5)

fig.suptitle(
    "Audio Noise Reduction - Frequency Domain Analysis",
    fontsize=14
)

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
