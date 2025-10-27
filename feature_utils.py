import numpy as np
from scipy.signal import welch

def iq_to_complex(iq_bytes):
    data = iq_bytes.astype(np.float32)
    I = data[0::2]
    Q = data[1::2]
    return I + 1j * Q

def extract_basic_psd_features(iq_complex, sample_rate):
    freqs, psd = welch(iq_complex, fs=sample_rate, nperseg=1024)
    psd_db = 10 * np.log10(psd + 1e-12)
    mean = float(np.mean(psd_db))
    std = float(np.std(psd_db))
    mx = float(np.max(psd_db))
    med = float(np.median(psd_db))
    bw_bins = np.sum(psd_db > (mean + std))
    bw_hz = float((freqs[1] - freqs[0]) * bw_bins)
    return [mean, std, mx, med, bw_hz]
