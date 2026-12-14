"""WAV read/write (16/24-bit PCM via stdlib) and objective analysis so Claude can sanity-check renders."""
from __future__ import annotations

import wave

import numpy as np


def write_wav(path: str, x: np.ndarray, sr: int, bits: int = 24) -> None:
    x = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)
    if x.ndim == 1:
        x = x[:, None]
    if bits == 16:
        data = (x * 32767).astype("<i2").tobytes()
    elif bits == 24:
        i = (x * 8388607).astype("<i4").reshape(-1)
        data = i.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    else:
        raise ValueError("bits must be 16 or 24")
    with wave.open(path, "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(bits // 8)
        w.setframerate(sr)
        w.writeframes(data)


def read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float64) / 32768
    elif sw == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        i = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        i = np.where(i & 0x800000, i - 0x1000000, i)
        x = i.astype(np.float64) / 8388608
    elif sw == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float64) / 2147483648
    else:
        raise ValueError(f"unsupported sample width {sw}")
    return x.reshape(-1, ch), sr


def analyze(x: np.ndarray, sr: int) -> dict:
    if x.ndim == 1:
        x = x[:, None]
    mono = x.mean(axis=1)
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(mono ** 2)))
    to_db = lambda v: 20 * np.log10(max(v, 1e-12))
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / sr)
    total = spec.sum() + 1e-20
    bands = {"sub <60": (0, 60), "bass 60-250": (60, 250), "lowmid 250-1k": (250, 1000),
             "mid 1k-4k": (1000, 4000), "high 4k-10k": (4000, 10000), "air >10k": (10000, sr)}
    band_pct = {k: round(100 * float(spec[(freqs >= a) & (freqs < b)].sum() / total), 1) for k, (a, b) in bands.items()}
    centroid = float((freqs * spec).sum() / total)
    corr = float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]) if x.shape[1] == 2 and np.std(x[:, 0]) > 0 and np.std(x[:, 1]) > 0 else 1.0
    # loudness over time (per 1/8 of file) to spot dropouts / imbalances
    segs = np.array_split(mono, 8)
    seg_db = [round(to_db(float(np.sqrt(np.mean(s ** 2)))), 1) for s in segs]
    # loop seam: jump between last and first sample relative to typical sample-to-sample change
    d = np.abs(np.diff(mono))
    seam = float(abs(mono[0] - mono[-1]) / (np.percentile(d, 99) + 1e-12))
    # dominant pitch classes (chroma) over 60Hz-2kHz
    chroma = np.zeros(12)
    m = (freqs > 60) & (freqs < 2000)
    pcs = (np.round(12 * np.log2(freqs[m] / 440.0)) + 9) % 12
    np.add.at(chroma, pcs.astype(int), spec[m])
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    top = [names[i] for i in np.argsort(chroma)[::-1][:5]]
    return {
        "duration_s": round(len(x) / sr, 3), "sample_rate": sr, "channels": x.shape[1],
        "peak_dbfs": round(to_db(peak), 2), "rms_dbfs": round(to_db(rms), 2),
        "crest_db": round(to_db(peak) - to_db(rms), 2), "clipped_samples": int(np.sum(np.abs(x) >= 0.9999)),
        "spectral_centroid_hz": round(centroid), "band_energy_pct": band_pct,
        "stereo_correlation": round(corr, 3), "rms_by_eighth_db": seg_db,
        "loop_seam_ratio": round(seam, 2), "dominant_pitch_classes": top,
    }
