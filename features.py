"""Ses özellikleri.

1) log-mel spektrogram  -> CNN girişi
2) El yapımı FFT özellikleri -> klasik model (Araç Arıza Tespit'teki
   tarayıcı ses analizinin Python karşılığı: spektral merkez, düzlük,
   bant enerjileri, baskın frekans, tonalite, darbe yoğunluğu...)
"""
import numpy as np

N_FFT = 1024
HOP = 256
N_MELS = 64
FMIN, FMAX = 20.0, None  # FMAX: Nyquist


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1.0)


_fb_cache = {}


def mel_filterbank(sr, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX):
    key = (sr, n_fft, n_mels, fmin, fmax)
    if key in _fb_cache:
        return _fb_cache[key]
    fmax = fmax or sr / 2
    mels = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz = _mel_to_hz(mels)
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)), dtype=np.float32)
    for i in range(n_mels):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (bins - lo) / (c - lo)
        down = (hi - bins) / (hi - c)
        fb[i] = np.maximum(0, np.minimum(up, down))
    fb /= np.maximum(fb.sum(axis=1, keepdims=True), 1e-9)
    _fb_cache[key] = fb
    return fb


def stft_mag(x, n_fft=N_FFT, hop=HOP):
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    win = np.hanning(n_fft).astype(np.float32)
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx] * win
    return np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)  # (T, F)


def log_mel(x, sr):
    mag = stft_mag(x)
    mel = mag**2 @ mel_filterbank(sr).T  # (T, M)
    return np.log(mel + 1e-8).T.astype(np.float32)  # (M, T)


def handcrafted(x, sr):
    """Araç Arıza Tespit'teki audio-analyzer.js özelliklerinin karşılığı."""
    mag = stft_mag(x)
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / sr)
    energy = np.sqrt((mag**2).mean(axis=1)) + 1e-12
    p = mag + 1e-9
    centroid = (p * freqs).sum(1) / p.sum(1)
    flatness = np.exp(np.log(p).mean(1)) / p.mean(1)
    spec = mag.mean(0)
    peak = int(np.argmax(spec[2:])) + 2
    prominence = spec[peak] / (spec.mean() + 1e-9)
    pw = (mag**2).sum(0)
    tot = pw.sum() + 1e-12
    bands = [(0, 300), (300, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, sr / 2)]
    band_ratios = [pw[(freqs >= a) & (freqs < b)].sum() / tot for a, b in bands]
    # darbe yoğunluğu ve periyodiklik (enerji zarfı)
    e = energy
    onsets = np.sum(e[4:] > 1.8 * np.convolve(e, np.ones(4) / 4, 'valid')[:-1][: len(e) - 4])
    env = e - e.mean()
    ac = np.correlate(env, env, 'full')[len(env) - 1:]
    ac = ac / (ac[0] + 1e-12)
    periodicity = float(ac[2: min(80, len(ac))].max()) if len(ac) > 3 else 0.0
    rolloff_idx = np.searchsorted(np.cumsum(spec) / spec.sum(), 0.85)
    return np.array(
        [
            centroid.mean(), centroid.std(), flatness.mean(), flatness.std(),
            freqs[peak], prominence, freqs[min(rolloff_idx, len(freqs) - 1)],
            *band_ratios, onsets / (len(x) / sr), periodicity,
            e.std() / (e.mean() + 1e-12), np.log(e.mean()),
        ],
        dtype=np.float32,
    )


HANDCRAFTED_NAMES = [
    'merkez_ort', 'merkez_std', 'duzluk_ort', 'duzluk_std', 'baskin_frekans', 'tonalite', 'rolloff85',
    'bant_0_300', 'bant_300_1k', 'bant_1k_2k', 'bant_2k_4k', 'bant_4k_8k', 'bant_8k_ust',
    'darbe_sn', 'periyodiklik', 'enerji_cv', 'log_enerji',
]
