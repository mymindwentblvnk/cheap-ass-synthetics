"""Low-level DSP helpers: filters, oscillators, envelopes."""
from __future__ import annotations

import numpy as np
from scipy import signal


def db(x: float) -> float:
    return 10.0 ** (x / 20.0)


def biquad(kind: str, f0: float, sr: int, q: float = 0.707, gain_db: float = 0.0):
    f0 = float(np.clip(f0, 10.0, sr * 0.49))
    w0 = 2 * np.pi * f0 / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2 * q)
    A = 10 ** (gain_db / 40)
    if kind == "lowpass":
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]; a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "highpass":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]; a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "bandpass":
        b = [alpha, 0, -alpha]; a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "peak":
        b = [1 + alpha * A, -2 * cw, 1 - alpha * A]; a = [1 + alpha / A, -2 * cw, 1 - alpha / A]
    elif kind == "lowshelf":
        s = 2 * np.sqrt(A) * alpha
        b = [A * ((A + 1) - (A - 1) * cw + s), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - s)]
        a = [(A + 1) + (A - 1) * cw + s, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - s]
    elif kind == "highshelf":
        s = 2 * np.sqrt(A) * alpha
        b = [A * ((A + 1) + (A - 1) * cw + s), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - s)]
        a = [(A + 1) - (A - 1) * cw + s, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - s]
    else:
        raise ValueError(f"unknown filter {kind}")
    b = np.array(b) / a[0]
    a = np.array(a) / a[0]
    return b, a


def filt(x: np.ndarray, kind: str, f0: float, sr: int, q: float = 0.707, gain_db: float = 0.0) -> np.ndarray:
    b, a = biquad(kind, f0, sr, q, gain_db)
    return signal.lfilter(b, a, x, axis=0)


def tv_lowpass(x: np.ndarray, cutoff: np.ndarray, sr: int, q: float = 0.707, block: int = 64) -> np.ndarray:
    """Time-varying lowpass (block-wise coefficient updates). x mono."""
    y = np.empty_like(x)
    zi = np.zeros(2)
    for s in range(0, len(x), block):
        e = min(s + block, len(x))
        b, a = biquad("lowpass", float(cutoff[s]), sr, q)
        y[s:e], zi = signal.lfilter(b, a, x[s:e], zi=zi)
    return y


def phase_acc(freq, n: int, sr: int, phase0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    f = np.broadcast_to(np.asarray(freq, dtype=float), (n,))
    dt = f / sr
    ph = (phase0 + np.cumsum(dt) - dt) % 1.0
    return ph, dt


def _polyblep(ph: np.ndarray, dt: np.ndarray) -> np.ndarray:
    out = np.zeros_like(ph)
    m = ph < dt
    t = ph[m] / dt[m]
    out[m] = t + t - t * t - 1
    m = ph > 1 - dt
    t = (ph[m] - 1) / dt[m]
    out[m] = t * t + t + t + 1
    return out


def saw(freq, n: int, sr: int, phase0: float = 0.0) -> np.ndarray:
    ph, dt = phase_acc(freq, n, sr, phase0)
    return 2 * ph - 1 - _polyblep(ph, dt)


def pulse(freq, n: int, sr: int, width: float = 0.5, phase0: float = 0.0) -> np.ndarray:
    ph, dt = phase_acc(freq, n, sr, phase0)
    ph2 = (ph + width) % 1.0
    a = 2 * ph - 1 - _polyblep(ph, dt)
    b = 2 * ph2 - 1 - _polyblep(ph2, dt)
    return (a - b) * 0.5


def sine(freq, n: int, sr: int, phase0: float = 0.0) -> np.ndarray:
    ph, _ = phase_acc(freq, n, sr, phase0)
    return np.sin(2 * np.pi * ph)


def adsr(n: int, sr: int, a: float, d: float, s: float, r: float, gate: float) -> np.ndarray:
    """Envelope with exponential decay/release; gate in seconds."""
    t = np.arange(n) / sr
    a = max(a, 0.001)
    env = np.where(t < a, t / a, s + (1 - s) * np.exp(-(t - a) * 5.0 / max(d, 1e-3)))
    g = int(gate * sr)
    if g < n:
        lvl = env[g - 1] if g > 0 else 0.0
        env[g:] = lvl * np.exp(-(t[g:] - t[g]) * 6.9 / max(r, 1e-3))
    return env


def gate_fade(y: np.ndarray, gate: float, release: float, sr: int) -> np.ndarray:
    g = int(gate * sr)
    if g < len(y):
        k = np.exp(-np.arange(len(y) - g) / sr * 6.9 / max(release, 1e-3))
        if y.ndim == 2:
            k = k[:, None]
        y = y.copy()
        y[g:] *= k
    return y


def fade_in(y: np.ndarray, sr: int, ms: float = 2.0) -> np.ndarray:
    k = min(len(y), max(1, int(sr * ms / 1000)))
    ramp = np.linspace(0, 1, k)
    if y.ndim == 2:
        ramp = ramp[:, None]
    y[:k] *= ramp
    return y


def to_stereo(x: np.ndarray) -> np.ndarray:
    return np.stack([x, x], axis=1) if x.ndim == 1 else x


def pan_gains(pan: float) -> tuple[float, float]:
    ang = (np.clip(pan, -1, 1) + 1) * np.pi / 4
    return np.cos(ang) * np.sqrt(2), np.sin(ang) * np.sqrt(2)
