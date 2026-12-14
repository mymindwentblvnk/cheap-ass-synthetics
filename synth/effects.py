"""Effects. Every effect: fn(x_stereo, sr, ctx, **params) -> same-shape stereo array.

ctx carries tempo info (ctx.beat_s) so times can be tempo-synced ("1/8", "1/8d", "1/4t", "3/16")
or given in seconds (numbers).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import signal

from .dsp import db, filt, tv_lowpass


@dataclass
class FxCtx:
    beat_s: float
    rng: np.random.Generator
    loop_s: float | None = None  # set when rendering a seamless loop

    def hz(self, rate) -> float:
        """Rate in Hz (number) or note value ('1/8' = one cycle per 8th). Snapped so LFOs repeat exactly per loop."""
        hz = float(rate) if isinstance(rate, (int, float)) else 1.0 / to_seconds(rate, self)
        if self.loop_s:
            hz = max(1, round(hz * self.loop_s)) / self.loop_s
        return hz


@dataclass
class Effect:
    name: str
    fn: Callable
    description: str
    params: dict
    tail: Callable = lambda p, ctx: 0.05  # seconds of tail this effect adds


EFFECTS: dict[str, Effect] = {}


def effect(name, description, params, tail=None):
    def deco(fn):
        EFFECTS[name] = Effect(name, fn, description, params, tail or (lambda p, ctx: 0.05))
        return fn
    return deco


def to_seconds(v, ctx: FxCtx) -> float:
    """'1/8' -> eighth note, '1/8d' dotted, '1/8t' triplet, '3/16'; numbers are seconds."""
    if isinstance(v, (int, float)):
        return float(v)
    m = re.fullmatch(r"\s*(\d+)/(\d+)\s*([dt]?)\s*", str(v))
    if not m:
        raise ValueError(f"Bad time value {v!r}; use seconds or note values like '1/8', '1/8d', '1/4t'")
    beats = 4 * int(m.group(1)) / int(m.group(2))
    beats *= {"d": 1.5, "t": 2 / 3, "": 1}[m.group(3)]
    return beats * ctx.beat_s


# ------------------------------------------------------------------ space

def _reverb_ir(sr, decay, damping, width, rng):
    n = int(sr * (decay * 1.25 + 0.05))
    t = np.arange(n) / sr
    ir = np.zeros((n, 2))
    for ch in range(2):
        nz = rng.standard_normal(n)
        lo = filt(nz, "lowpass", 600, sr)
        hi = filt(nz, "highpass", 3500, sr)
        mid = nz - lo - hi
        e = lambda T: np.exp(-6.9 * t / max(T, 0.05))
        ir[:, ch] = lo * e(decay * 0.9) + mid * e(decay * (1 - 0.3 * damping)) + hi * e(decay * (1 - 0.75 * damping))
    ir *= (1 - np.exp(-t / 0.004))[:, None]
    m = ir.mean(axis=1, keepdims=True)
    ir = m + (ir - m) * width
    ir /= np.sqrt(np.sum(ir ** 2, axis=0, keepdims=True)) + 1e-12
    return ir


@effect("reverb", "Lush algorithmic-convolution reverb.",
        {"mix": "0-1 wet (0.25)", "decay": "RT60 s (2.2)", "predelay": "s or note value (0.02)",
         "damping": "0-1 high-freq damping (0.5)", "width": "0-1 (1)", "low_cut": "Hz on wet (200)"},
        tail=lambda p, ctx: p.get("decay", 2.2) * 1.25 + 0.3)
def reverb(x, sr, ctx, mix=0.25, decay=2.2, predelay=0.02, damping=0.5, width=1.0, low_cut=200):
    ir = _reverb_ir(sr, decay, damping, width, ctx.rng)
    pd = int(to_seconds(predelay, ctx) * sr)
    src = filt(x, "highpass", low_cut, sr) if low_cut else x
    wet = np.zeros_like(x)
    for ch in range(2):
        w = signal.oaconvolve(src[:, ch], ir[:, ch])[: len(x) - pd if pd else len(x)]
        wet[pd:pd + len(w), ch] = w
    return x * (1 - mix) + wet * mix * 1.4


@effect("delay", "Tempo-synced echo with filtered repeats; optional ping-pong.",
        {"time": "note value or s ('3/16')", "feedback": "0-0.95 (0.35)", "mix": "0-1 (0.25)",
         "tone": "lowpass Hz on repeats (3500)", "ping_pong": "bool (true)"},
        tail=lambda p, ctx: to_seconds(p.get("time", "3/16"), ctx) * min(30, np.log(0.001) / np.log(max(p.get("feedback", 0.35), 0.01))))
def delay(x, sr, ctx, time="3/16", feedback=0.35, mix=0.25, tone=3500, ping_pong=True):
    d = max(1, int(to_seconds(time, ctx) * sr))
    wet = np.zeros_like(x)
    tap = x.copy()
    k = 1
    gain = 1.0
    while gain > 0.001 and k * d < len(x) and k < 40:
        tap = filt(tap, "lowpass", tone, sr)
        seg = tap[: len(x) - k * d]
        if ping_pong:
            mono = seg.mean(axis=1)
            ch = (k - 1) % 2
            wet[k * d:, ch] += mono * gain * 1.4
        else:
            wet[k * d:] += seg * gain
        gain *= feedback
        k += 1
    return x + wet * mix


@effect("chorus", "Stereo chorus (modulated delay) for width and shimmer/jangle.",
        {"rate": "Hz (0.8)", "depth": "ms (3)", "mix": "0-1 (0.5)", "delay": "base ms (14)"})
def chorus(x, sr, ctx, rate=0.8, depth=3.0, mix=0.5, delay=14.0):
    n = len(x)
    idx = np.arange(n)
    t = idx / sr
    out = np.empty_like(x)
    for ch in range(2):
        d = (delay + depth * 0.5 * (1 + np.sin(2 * np.pi * ctx.hz(rate) * t + ch * np.pi / 2))) * sr / 1000
        out[:, ch] = np.interp(idx - d, idx, x[:, ch], left=0.0)
    return x * (1 - mix * 0.5) + out * mix * 0.7


@effect("tremolo", "Amplitude modulation; 'stereo' makes it an auto-pan.",
        {"rate": "Hz or note value ('1/8')", "depth": "0-1 (0.5)", "stereo": "bool (false)"})
def tremolo(x, sr, ctx, rate="1/8", depth=0.5, stereo=False):
    hz = ctx.hz(rate)
    t = np.arange(len(x)) / sr
    l = 1 - depth * 0.5 * (1 + np.sin(2 * np.pi * hz * t))
    r = 1 - depth * 0.5 * (1 + np.sin(2 * np.pi * hz * t + (np.pi if stereo else 0)))
    return x * np.stack([l, r], axis=1)


# ------------------------------------------------------------------ tone

@effect("eq", "Shelves + bells. bands: list of {type: lowshelf|highshelf|peak|lowpass|highpass, freq, gain, q}.",
        {"bands": "list of band dicts", "low": "dB low shelf @200Hz", "high": "dB high shelf @4kHz", "mid": "dB bell @1kHz"})
def eq(x, sr, ctx, bands=(), low=0.0, mid=0.0, high=0.0):
    y = x
    if low:
        y = filt(y, "lowshelf", 200, sr, 0.707, low)
    if mid:
        y = filt(y, "peak", 1000, sr, 0.8, mid)
    if high:
        y = filt(y, "highshelf", 4000, sr, 0.707, high)
    for b in bands:
        y = filt(y, b["type"], b["freq"], sr, b.get("q", 0.707), b.get("gain", 0.0))
    return y


@effect("lowpass", "Lowpass filter.", {"freq": "Hz (2000)", "q": "(0.707)"})
def lowpass(x, sr, ctx, freq=2000, q=0.707):
    return filt(x, "lowpass", freq, sr, q)


@effect("highpass", "Highpass filter.", {"freq": "Hz (100)", "q": "(0.707)"})
def highpass(x, sr, ctx, freq=100, q=0.707):
    return filt(x, "highpass", freq, sr, q)


@effect("autofilter", "LFO-swept lowpass (tempo-synced). Good for evolving pads/loops.",
        {"low": "Hz (400)", "high": "Hz (4000)", "rate": "note value or Hz ('1/1' = once per bar)", "q": "(1.0)"})
def autofilter(x, sr, ctx, low=400, high=4000, rate="1/1", q=1.0):
    hz = ctx.hz(rate)
    t = np.arange(len(x)) / sr
    lfo = 0.5 * (1 - np.cos(2 * np.pi * hz * t))
    cut = low * (high / low) ** lfo
    return np.stack([tv_lowpass(x[:, c], cut, sr, q) for c in range(2)], axis=1)


@effect("drive", "Soft-clip saturation.", {"amount": "0-1 (0.4)", "mix": "0-1 (1)", "tone": "post lowpass Hz (8000)"})
def drive(x, sr, ctx, amount=0.4, mix=1.0, tone=8000):
    k = 1 + amount * 12
    y = np.tanh(k * x) / np.tanh(k)
    y = filt(y, "lowpass", tone, sr)
    return x * (1 - mix) + y * mix


@effect("amp", "Guitar amp + cab sim (drive, mid push, speaker rolloff).",
        {"gain": "0-1 (0.4)", "tone": "0-1 brightness (0.5)", "level": "dB (0)"})
def amp(x, sr, ctx, gain=0.4, tone=0.5, level=0.0):
    y = filt(x, "highpass", 100, sr)
    k = 1 + gain * 25
    y = np.tanh(k * y * 2) / np.tanh(k)
    y = filt(y, "peak", 800 + tone * 1200, sr, 0.8, 3)
    y = filt(y, "lowpass", 3500 + tone * 3000, sr, 0.9)
    y = filt(y, "lowpass", 3500 + tone * 3000, sr, 0.6)
    return y * 0.6 * db(level)


@effect("lofi", "Cheap-tape vibe: wow/flutter, bit+rate crush, hiss, crackle, dull top end.",
        {"wow": "0-1 (0.3)", "bits": "bit depth (12)", "rate": "Hz resample (22050)", "hiss": "0-1 (0.15)",
         "crackle": "0-1 (0.2)", "tone": "lowpass Hz (5500)"})
def lofi(x, sr, ctx, wow=0.3, bits=12, rate=22050, hiss=0.15, crackle=0.2, tone=5500):
    n = len(x)
    idx = np.arange(n)
    t = idx / sr
    d = (8 + wow * 6 * (0.6 * np.sin(2 * np.pi * ctx.hz(0.5) * t) + 0.4 * np.sin(2 * np.pi * ctx.hz(6.3) * t + 1))) * sr / 1000
    y = np.stack([np.interp(idx - d, idx, x[:, c], left=0.0) for c in range(2)], axis=1)
    hold = max(1, int(sr / rate))
    if hold > 1:
        y = np.repeat(y[::hold], hold, axis=0)[:n]
    q = 2 ** (bits - 1)
    y = np.round(y * q) / q
    y = filt(y, "lowpass", tone, sr)
    y = filt(y, "highpass", 60, sr)
    rng = ctx.rng
    if hiss:
        y += filt(rng.standard_normal((n, 2)), "highpass", 3000, sr) * 0.004 * hiss
    if crackle:
        k = int(n / sr * 6 * crackle)
        pos = rng.integers(0, n, k)
        clicks = np.zeros((n, 2))
        clicks[pos, :] = rng.uniform(-1, 1, (k, 1)) * 0.06 * crackle
        y += filt(clicks, "bandpass", 2500, sr, 0.7)
    return y


@effect("ringmod", "Ring modulator: multiplies with a sine carrier -> clangorous, robotic, alien sidebands.",
        {"freq": "carrier Hz or note name ('E3') (300)", "mix": "0-1 (0.5)",
         "sweep": "0-1 carrier LFO depth in octaves (0)", "rate": "sweep rate, note value or Hz ('1/1')"})
def ringmod(x, sr, ctx, freq=300.0, mix=0.5, sweep=0.0, rate="1/1"):
    from .theory import midi_to_freq, note_to_midi
    f0 = midi_to_freq(note_to_midi(freq)) if isinstance(freq, str) else float(freq)
    t = np.arange(len(x)) / sr
    if sweep:
        f = f0 * 2 ** (sweep * np.sin(2 * np.pi * ctx.hz(rate) * t))
        car = np.sin(2 * np.pi * np.cumsum(f) / sr)
    else:
        car = np.sin(2 * np.pi * ctx.hz(f0) * t)
    return x * (1 - mix) + x * car[:, None] * mix * 1.4


# ------------------------------------------------------------------ dynamics

def _envelope(x, sr, attack, release, block=32):
    peak = np.abs(x).max(axis=1)
    nb = int(np.ceil(len(peak) / block))
    pb = np.pad(peak, (0, nb * block - len(peak))).reshape(nb, block).max(axis=1)
    ga = np.exp(-block / (sr * max(attack, 1e-4)))
    gr = np.exp(-block / (sr * max(release, 1e-4)))
    env = np.empty(nb)
    e = 0.0
    for i, p in enumerate(pb):
        e = ga * e + (1 - ga) * p if p > e else gr * e + (1 - gr) * p
        env[i] = e
    return np.repeat(env, block)[: len(x)]


@effect("compressor", "Glue compressor.", {"threshold": "dBFS (-18)", "ratio": "(3)", "attack": "s (0.01)",
                                            "release": "s (0.15)", "makeup": "dB (auto)"})
def compressor(x, sr, ctx, threshold=-18.0, ratio=3.0, attack=0.01, release=0.15, makeup=None):
    env = _envelope(x, sr, attack, release)
    lvl = 20 * np.log10(env + 1e-9)
    over = np.maximum(lvl - threshold, 0)
    gain_db = -over * (1 - 1 / ratio)
    gain = 10 ** (gain_db / 20)
    gain = signal.lfilter([0.01], [1, -0.99], gain) / 1.0
    mk = makeup if makeup is not None else -threshold * (1 - 1 / ratio) * 0.4
    return x * gain[:, None] * db(mk)


@effect("pump", "Tempo-synced sidechain-style ducking (no sidechain input needed).",
        {"rate": "note value ('1/4')", "depth": "0-1 (0.6)", "release": "fraction of period (0.6)"})
def pump(x, sr, ctx, rate="1/4", depth=0.6, release=0.6):
    period = 1.0 / ctx.hz(rate)
    t = np.arange(len(x)) / sr
    ph = (t % period) / period
    shape = np.clip(ph / max(release, 0.05), 0, 1)
    g = 1 - depth * (1 - shape * shape * (3 - 2 * shape))
    return x * g[:, None]


@effect("width", "Stereo width via mid/side (0 = mono, 1 = unchanged, 2 = extra wide).", {"amount": "(1.3)"})
def width(x, sr, ctx, amount=1.3):
    m = x.mean(axis=1, keepdims=True)
    return m + (x - m) * amount


@effect("gain", "Volume change.", {"db": "(0)"})
def gain(x, sr, ctx, db_=0.0, **kw):
    return x * db(kw.get("db", db_))


@effect("limiter", "Brickwall-ish peak limiter (use last on master). Raise 'input' to make it louder.",
        {"input": "dB gain into limiter (0); +4..+8 = loud", "ceiling": "dBFS (-1)", "release": "s (0.08)"})
def limiter(x, sr, ctx, input=0.0, ceiling=-1.0, release=0.08):
    x = x * db(input)
    c = db(ceiling)
    la = int(0.003 * sr)
    env = _envelope(np.roll(x, -la, axis=0), sr, 0.0005, release)
    g = np.minimum(1.0, c / (env + 1e-9))
    y = x * g[:, None]
    return np.tanh(y / c) * c


def apply_chain(x: np.ndarray, chain: list, sr: int, ctx: FxCtx) -> np.ndarray:
    for spec in chain or []:
        spec = dict(spec)
        name = spec.pop("type", None) or spec.pop("fx", None)
        if name not in EFFECTS:
            raise ValueError(f"Unknown effect {name!r}. Available: {', '.join(EFFECTS)}")
        if spec.pop("bypass", False):
            continue
        x = EFFECTS[name].fn(x, sr, ctx, **spec)
    return x


def chain_tail(chain: list, ctx: FxCtx) -> float:
    total = 0.0
    for spec in chain or []:
        spec = dict(spec)
        name = spec.pop("type", None) or spec.pop("fx", None)
        if name in EFFECTS:
            total += EFFECTS[name].tail(spec, ctx)
    return total
