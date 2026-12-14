"""Organic / analog imperfection: pitch drift, tape, tube saturation, noise floor, and `character` presets.

All modulation uses band-limited random noise that is *periodic over the loop length* (built in the
frequency domain), so drift never repeats audibly within a loop yet the loop point stays seamless.
"""
from __future__ import annotations

import numpy as np

from .dsp import db, filt
from .effects import FxCtx, effect


def periodic_noise(n: int, sr: int, ctx: FxCtx, lo: float, hi: float, period_n: int | None = None) -> np.ndarray:
    """Smooth random signal, energy in [lo, hi] Hz, peak-normalised to ±1, periodic in the loop length."""
    P = period_n or (int(round(ctx.loop_s * sr)) if ctx.loop_s else n)
    P = max(P, 16)
    spec = np.zeros(P // 2 + 1, dtype=complex)
    f = np.fft.rfftfreq(P, 1 / sr)
    band = (f >= lo) & (f <= hi)
    if not band.any():  # loop shorter than one cycle of lo: take the lowest non-DC bin
        band[1] = True
    k = int(band.sum())
    spec[band] = (ctx.rng.standard_normal(k) + 1j * ctx.rng.standard_normal(k)) / np.sqrt(np.maximum(f[band], 0.05))
    sig = np.fft.irfft(spec, P)
    sig /= np.max(np.abs(sig)) + 1e-12
    return np.resize(sig, n)  # np.resize tiles the period


def pitch_mod(x: np.ndarray, sr: int, mod_cents: np.ndarray) -> np.ndarray:
    """Vary playback speed by mod_cents(t) (per-sample array, shape (n,) or (n,2)) via a modulated delay."""
    n = len(x)
    if mod_cents.ndim == 1:
        mod_cents = mod_cents[:, None] * np.ones((1, x.shape[1]))
    speed_dev = mod_cents * np.log(2) / 1200  # fractional speed deviation
    integ = np.cumsum(speed_dev, axis=0) / sr  # seconds of drift
    integ -= integ.mean(axis=0, keepdims=True)  # cancel the tiny float drift so it stays loop-periodic
    d = (integ - integ.min(axis=0, keepdims=True) + 0.001) * sr
    idx = np.arange(n)
    return np.stack([np.interp(idx - d[:, c], idx, x[:, c], left=0.0) for c in range(x.shape[1])], axis=1)


@effect("wobble", "Subtle random pitch drift (analog/tape instability). Never periodic within the loop.",
        {"cents": "peak drift in cents (4); 2-5 subtle, 10+ seasick", "rate": "drift speed Hz (0.7)",
         "flutter": "fast flutter cents (0.8)", "stereo": "0-1 L/R independence (0.2)"})
def wobble(x, sr, ctx, cents=4.0, rate=0.7, flutter=0.8, stereo=0.2):
    n = len(x)
    common = cents * periodic_noise(n, sr, ctx, rate * 0.2, rate, None)
    common = common + flutter * periodic_noise(n, sr, ctx, 5.0, 11.0, None)
    sides = [stereo * cents * 0.5 * periodic_noise(n, sr, ctx, rate * 0.2, rate, None) for _ in range(2)]
    mod = np.stack([common + sides[0], common + sides[1]], axis=1)
    return pitch_mod(x, sr, mod)


@effect("tape", "Tape machine: wow & flutter, asymmetric saturation, head bump, soft top end, hiss, dropouts.",
        {"drive": "0-1 saturation (0.35)", "wow": "cents slow drift (3)", "flutter": "cents fast (0.8)",
         "hiss": "0-1 (0.1)", "dropouts": "0-1 random level dips (0)", "tone": "HF rolloff Hz (13000)",
         "bump": "dB low head bump @ 90 Hz (1.5)"})
def tape(x, sr, ctx, drive=0.35, wow=3.0, flutter=0.8, hiss=0.1, dropouts=0.0, tone=13000, bump=1.5):
    n = len(x)
    y = x
    if wow or flutter:
        mod = wow * periodic_noise(n, sr, ctx, 0.15, 1.2) + flutter * periodic_noise(n, sr, ctx, 5.0, 12.0)
        y = pitch_mod(y, sr, mod)
    if drive:
        k = 1 + drive * 5
        b = 0.12 * drive  # bias -> even harmonics
        y = (np.tanh(k * y + b) - np.tanh(b)) / np.tanh(k)
        y = filt(y, "highpass", 18, sr)
    if bump:
        y = filt(y, "peak", 90, sr, 0.9, bump)
    y = filt(y, "lowpass", tone, sr, 0.6)
    if dropouts:
        g = periodic_noise(n, sr, ctx, 0.3, 3.0)
        dip = np.clip((g - (0.85 - 0.45 * dropouts)) / 0.15, 0, 1) * (0.25 + 0.5 * dropouts)
        y = y * (1 - dip)[:, None]
        y = y * 0.85 + filt(y, "lowpass", 3000, sr) * 0.15 * dropouts
    if hiss:
        P = int(round(ctx.loop_s * sr)) if ctx.loop_s else n
        nz = np.resize(ctx.rng.standard_normal((P, 2)), (n, 2))
        y = y + filt(filt(nz, "highpass", 2000, sr), "lowpass", tone, sr) * 0.006 * hiss
    return y


@effect("saturate", "Tube-style saturation: warm even harmonics, softer than 'drive'.",
        {"amount": "0-1 (0.3)", "mix": "0-1 (1)", "warmth": "0-1 even-harmonic bias (0.5)"})
def saturate(x, sr, ctx, amount=0.3, mix=1.0, warmth=0.5):
    k = 1 + amount * 8
    b = 0.3 * warmth * amount
    y = (np.tanh(k * x + b) - np.tanh(b)) / np.tanh(k)
    y = filt(y, "highpass", 15, sr)
    y = filt(y, "lowpass", 14000 - 5000 * amount, sr, 0.6)
    return x * (1 - mix) + y * mix


@effect("noisefloor", "Background noise of old gear: hiss + mains hum (+ harmonics).",
        {"hiss": "0-1 (0.2)", "hum": "0-1 (0.1)", "mains": "Hz 50 or 60 (50)"})
def noisefloor(x, sr, ctx, hiss=0.2, hum=0.1, mains=50):
    n = len(x)
    t = np.arange(n) / sr
    P = int(round(ctx.loop_s * sr)) if ctx.loop_s else n
    out = x.copy()
    if hiss:
        out += filt(np.resize(ctx.rng.standard_normal((P, 2)), (n, 2)), "highpass", 1500, sr) * 0.004 * hiss
    if hum:
        f = ctx.hz(mains)  # snapped so the hum loops cleanly
        h = sum(a * np.sin(2 * np.pi * f * k * t) for k, a in ((1, 1.0), (2, 0.5), (3, 0.35), (5, 0.15)))
        out += (h * 0.004 * hum)[:, None]
    return out


# --------------------------------------------------------------------------- presets

CHARACTER = {
    "clean": {"pitch_cents": 0.0, "fx": []},
    "warm": {"pitch_cents": 2.5, "fx": [
        {"type": "wobble", "cents": 3, "rate": 0.6, "flutter": 0.6},
        {"type": "tape", "drive": 0.3, "wow": 0, "flutter": 0, "hiss": 0.08, "tone": 14000, "bump": 1.2},
    ]},
    "dirty": {"pitch_cents": 5.0, "fx": [
        {"type": "saturate", "amount": 0.45, "warmth": 0.7},
        {"type": "tape", "drive": 0.55, "wow": 6, "flutter": 1.5, "hiss": 0.25, "dropouts": 0.2, "tone": 10000, "bump": 2.0},
        {"type": "noisefloor", "hiss": 0.15, "hum": 0.15},
    ]},
    "broken": {"pitch_cents": 9.0, "fx": [
        {"type": "saturate", "amount": 0.7, "warmth": 0.9},
        {"type": "tape", "drive": 0.8, "wow": 18, "flutter": 4, "hiss": 0.5, "dropouts": 0.6, "tone": 6500, "bump": 3.0},
        {"type": "noisefloor", "hiss": 0.3, "hum": 0.3},
    ]},
}


def resolve_character(c) -> dict:
    """'warm' | {'preset': 'dirty', 'pitch_cents': 7, 'fx': [...]} | None -> {'pitch_cents', 'fx'}"""
    if c is None or c is False:
        return CHARACTER["clean"]
    if isinstance(c, str):
        if c not in CHARACTER:
            raise ValueError(f"Unknown character {c!r}; use {', '.join(CHARACTER)}")
        return CHARACTER[c]
    base = dict(CHARACTER[c.get("preset", "warm")])
    base.update({k: v for k, v in c.items() if k != "preset"})
    return base
