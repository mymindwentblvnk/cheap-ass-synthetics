"""Instruments. Each renders one note: fn(freq, dur, vel, sr, rng, **params) -> mono or (n,2) array.

Drum kit voices: fn(voice, dur, vel, sr, rng, **params).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import signal

from .dsp import adsr, fade_in, filt, gate_fade, pulse, saw, sine, tv_lowpass


@dataclass
class Instrument:
    name: str
    fn: Callable
    description: str
    kind: str = "pitched"  # or "drums"
    octave: int = 4
    voicing: str = "close"
    params: dict = field(default_factory=dict)  # documented tweakables -> description


INSTRUMENTS: dict[str, Instrument] = {}


def instrument(name, description, kind="pitched", octave=4, voicing="close", params=None):
    def deco(fn):
        INSTRUMENTS[name] = Instrument(name, fn, description, kind, octave, voicing, params or {})
        return fn
    return deco


# ------------------------------------------------------------------ plucked strings (Karplus-Strong)

def _ks_core(x: np.ndarray, period: float, g: float, damping: float) -> np.ndarray:
    """Extended Karplus-Strong, vectorised in blocks of one period. Fractional tuning via linear interp."""
    N = int(np.floor(period - damping))
    N = max(N, 2)
    f = period - damping - N
    c = np.convolve([1 - damping, damping], [1 - f, f]) * g
    pad = N + 2
    y = np.zeros(len(x) + pad)
    y[pad:] = x
    total = len(y)
    for s in range(pad, total, N):
        e = min(s + N, total)
        y[s:e] += c[0] * y[s - N:e - N] + c[1] * y[s - N - 1:e - N - 1] + c[2] * y[s - N - 2:e - N - 2]
    return y[pad:]


def _excitation(period: float, sr: int, vel: float, brightness: float, pick_pos: float, rng) -> np.ndarray:
    L = max(int(period), 4)
    x = rng.uniform(-1, 1, L)
    b = float(np.clip(brightness * (0.55 + 0.45 * vel), 0.02, 1.0))
    x = filt(x, "lowpass", 400 + b * b * 15000, sr)
    k = int(pick_pos * L)
    if 0 < k < L:
        x[k:] -= x[:-k].copy()
    x -= x.mean()
    return x / (np.max(np.abs(x)) + 1e-9)


def _pluck(freq, dur, vel, sr, rng, t60, damping, brightness, pick_pos, release, ring):
    period = sr / freq
    g = 10 ** (-3.0 / (t60 * freq))
    length = t60 if ring else min(dur + release, t60)
    n = int(length * sr) + 1
    x = np.zeros(n)
    exc = _excitation(period, sr, vel, brightness, pick_pos, rng)[:n]
    x[: len(exc)] = exc
    y = _ks_core(x, period, g, damping)
    if not ring:
        y = gate_fade(y, dur, release, sr)
    return y


@instrument("guitar_clean", "Acoustic/clean guitar (Karplus-Strong + body resonance). Great for strums and fingerpicked arps.",
            octave=2, voicing="guitar",
            params={"brightness": "0-1 pick tone (0.6)", "decay": "ring time s (auto by pitch)",
                    "pick_pos": "0.05-0.5 pluck position (0.18)", "body": "0-2 body resonance (1)",
                    "release": "fret release s (0.08)"})
def guitar_clean(freq, dur, vel, sr, rng, brightness=0.6, decay=None, pick_pos=0.18, body=1.0,
                 release=0.08, damping=None, mute=False, palm=False, ring=False):
    t60 = decay or float(np.clip(5.5 * (110 / freq) ** 0.5, 0.8, 7.0))
    d = damping if damping is not None else float(np.clip(0.12 + 0.3 * (1 - brightness), 0.05, 0.5))
    if mute:  # fret-hand muted "chuck"
        t60, d, release, brightness = 0.06, 0.5, 0.02, 0.9
    elif palm:
        t60, d, release = 0.35, 0.45, 0.05
    y = _pluck(freq, dur, vel, sr, rng, t60, d, brightness, pick_pos, release, ring)
    if body:
        y = filt(y, "peak", 105, sr, 1.3, 5 * body)
        y = filt(y, "peak", 220, sr, 1.6, 3 * body)
        y = filt(y, "peak", 3200, sr, 0.8, 2 * body)
        y = filt(y, "highpass", 75, sr)
    return y * vel * 0.5


@instrument("guitar_electric", "Clean electric guitar, slightly driven pickup tone. Add fx 'amp' for crunch, 'chorus' for jangle.",
            octave=2, voicing="guitar",
            params={"brightness": "0-1 (0.7)", "decay": "ring time s", "drive": "0-1 pickup saturation (0.2)",
                    "pick_pos": "(0.12)"})
def guitar_electric(freq, dur, vel, sr, rng, brightness=0.7, decay=None, pick_pos=0.12, drive=0.2,
                    release=0.07, damping=None, mute=False, palm=False, ring=False):
    t60 = decay or float(np.clip(8.0 * (110 / freq) ** 0.4, 1.5, 9.0))
    d = damping if damping is not None else float(np.clip(0.08 + 0.3 * (1 - brightness), 0.04, 0.5))
    if mute:
        t60, d, release, brightness = 0.05, 0.5, 0.02, 0.9
    elif palm:
        t60, d, release = 0.3, 0.42, 0.05
    y = _pluck(freq, dur, vel, sr, rng, t60, d, brightness, pick_pos, release, ring)
    k = 1 + drive * 4
    y = np.tanh(k * y) / np.tanh(k)
    y = filt(y, "highpass", 90, sr)
    y = filt(y, "peak", 1500, sr, 0.9, 2.5)
    y = filt(y, "lowpass", 6500, sr)
    return y * vel * 0.45


@instrument("bass_finger", "Fingered electric bass (plucked string, round low end).", octave=1, voicing="root",
            params={"brightness": "0-1 (0.35)", "decay": "s (3)", "sub": "0-1 sine reinforcement (0.4)"})
def bass_finger(freq, dur, vel, sr, rng, brightness=0.35, decay=3.0, sub=0.4, release=0.06, ring=False, **_):
    y = _pluck(freq, dur, vel, sr, rng, decay, float(np.clip(0.5 - brightness * 0.4, 0.05, 0.5)),
               brightness, 0.22, release, ring)
    n = len(y)
    s = sine(freq, n, sr) * np.exp(-np.arange(n) / sr / (decay * 0.4))
    s = gate_fade(fade_in(s, sr, 4), dur, release, sr)
    y = y + sub * s * 0.6
    y = filt(y, "lowpass", 900 + 3500 * brightness, sr)
    return y * vel * 0.8


@instrument("bass_synth", "Analog-style saw/square bass with filter envelope.", octave=1, voicing="root",
            params={"cutoff": "Hz (700)", "env": "filter env amount Hz (1800)", "resonance": "Q (1.2)",
                    "wave": "saw|square (saw)", "decay": "filter decay s (0.25)"})
def bass_synth(freq, dur, vel, sr, rng, cutoff=700, env=1800, resonance=1.2, wave="saw", decay=0.25,
               release=0.08, glide=0, **_):
    n = int((dur + release + 0.02) * sr)
    osc = saw(freq, n, sr) if wave == "saw" else pulse(freq, n, sr, 0.5)
    osc = osc * 0.8 + 0.5 * pulse(freq / 2, n, sr, 0.5)
    t = np.arange(n) / sr
    cut = cutoff + env * vel * np.exp(-t / decay)
    y = tv_lowpass(osc, cut, sr, resonance)
    y *= adsr(n, sr, 0.004, 0.3, 0.8, release, dur)
    return np.tanh(1.3 * y) * vel * 0.7


@instrument("sub", "Pure sine sub bass / 808-style tone (no pitch drop).", octave=1, voicing="root",
            params={"drive": "0-1 saturation (0.2)", "release": "s (0.1)"})
def sub(freq, dur, vel, sr, rng, drive=0.2, release=0.1, attack=0.005, **_):
    n = int((dur + release) * sr)
    y = sine(freq, n, sr) * adsr(n, sr, attack, 1.0, 0.9, release, dur)
    k = 1 + 4 * drive
    return np.tanh(k * y) / np.tanh(k) * vel * 0.8


@instrument("piano", "Acoustic-ish piano (additive with inharmonicity and hammer).", octave=4, voicing="spread",
            params={"brightness": "0-1 (0.5)", "decay": "s (auto)", "release": "s (0.3)"})
def piano(freq, dur, vel, sr, rng, brightness=0.5, decay=None, release=0.3, **_):
    T = decay or float(np.clip(9 * (261.6 / freq) ** 0.6, 1.2, 14))
    n = int((min(dur, T) + release) * sr)
    t = np.arange(n) / sr
    B = 0.0002 * (freq / 261.6) ** 1.5
    y = np.zeros(n)
    tilt = 2.4 - 1.4 * np.clip(vel * (0.5 + brightness), 0, 1.2)
    for k in range(1, 30):
        fk = k * freq * np.sqrt(1 + B * k * k)
        if fk > sr * 0.45:
            break
        amp = k ** -tilt
        dk = T / (1 + 0.45 * (k - 1))
        env = 0.65 * np.exp(-t * 6.9 / dk) + 0.35 * np.exp(-t * 6.9 / (dk * 0.12))
        ph = rng.uniform(0, 2 * np.pi)
        y += amp * env * 0.5 * (np.sin(2 * np.pi * fk * t + ph) + np.sin(2 * np.pi * fk * 1.0008 * t + ph * 1.3))
    ham = rng.standard_normal(min(n, int(0.01 * sr)))
    ham = filt(ham, "lowpass", 1500 + 3000 * vel, sr) * np.exp(-np.arange(len(ham)) / sr / 0.002) * 0.25 * vel
    y[: len(ham)] += ham
    y = gate_fade(fade_in(y, sr, 1), dur, release, sr)
    return y * vel * 0.35


def _soundboard_ir(sr: int, seed: int, age: float) -> np.ndarray:
    """Short woody body response: decaying noise through a few broad wooden resonances."""
    r = np.random.default_rng(seed)
    n = int(0.09 * sr)
    t = np.arange(n) / sr
    x = r.standard_normal(n) * np.exp(-t / 0.018)
    body = np.zeros(n)
    for f, g, q in ((110, 1.0, 2.5), (230, 0.9, 3.0), (420, 0.7, 3.0), (780, 0.5, 2.5), (1500, 0.3, 2.0)):
        body += g * filt(x, "bandpass", f * (1 - 0.06 * age), sr, q)
    body = filt(body, "lowpass", 4500 - 2000 * age, sr)
    ir = np.zeros(n)
    ir[0] = 1.0  # direct string sound
    ir += 0.6 * body / (np.sqrt(np.sum(body ** 2)) + 1e-9)  # unit-energy body: colours, does not swamp
    return ir


@instrument("old_piano", "Heavy acoustic grand (3-string unisons, hammer felt, soundboard, dampers). "
            "'age' detunes unisons/keys and dulls the felt: 0 = concert grand, 0.5 = neglected, 1 = basement wreck.",
            octave=4, voicing="spread",
            params={"age": "0-1 neglect: unison/key detune, dull felt, damper noise (0.5)",
                    "brightness": "0-1 hammer hardness (0.5)", "decay": "s T60 at C4 (12)",
                    "release": "s damper time (0.35)", "body": "0-1 soundboard/wood (0.6)",
                    "mech": "0-1 key/hammer/damper noise (0.5)", "width": "0-1 stereo spread (0.5)"})
def old_piano(freq, dur, vel, sr, rng, age=0.5, brightness=0.5, decay=12.0, release=0.35, body=0.6,
              mech=0.5, width=0.5, **_):
    # per-KEY randomness (same key = same out-of-tune-ness every time), per-strike randomness from rng
    key = int(round(12 * np.log2(freq / 440.0))) + 69
    kr = np.random.default_rng(1000 + key)
    freq = freq * 2 ** (kr.normal(0, 6 * age) / 1200)            # the whole key has drifted
    T60 = float(np.clip(decay * (261.6 / freq) ** 0.75, 1.2, 28))  # bass rings for ages, treble short
    has_damper = key < 89
    sound_len = min(dur + release * (1 + 2.5 * (key < 48)), T60) if has_damper else T60
    n = int(sound_len * sr) + 1
    t = np.arange(n) / sr
    nyq = sr * 0.45

    n_str = 1 if key < 34 else (2 if key < 46 else 3)
    spread = 0.4 + 5.0 * age                                       # cents between unison strings
    offs = kr.normal(0, spread, n_str) if n_str > 1 else np.zeros(1)
    offs -= offs.mean()
    B = 0.00008 * (freq / 261.6) ** 1.1 + (0.0004 if key < 40 else 0.0)  # inharmonicity
    x0 = 1 / 7.6 + kr.uniform(-0.01, 0.01)                         # hammer strike point
    felt = (900 + 9000 * brightness * vel ** 1.3) * (1 - 0.25 * age)  # hammer spectral cutoff
    out = np.zeros((n, 2))
    asum = 0.0
    pans = np.linspace(-1, 1, n_str) * width if n_str > 1 else np.zeros(1)
    for s in range(n_str):
        f0 = freq * 2 ** (offs[s] / 1200)
        y = np.zeros(n)
        for k in range(1, 60):
            fk = k * f0 * np.sqrt(1 + B * k * k)
            if fk > nyq:
                break
            a = abs(np.sin(np.pi * k * x0)) / k ** 0.8 / (1 + (fk / felt) ** 1.5)
            if a < 1e-4:
                continue
            if s == 0:
                asum += a
            tau = T60 / 6.9 / (1 + (fk / 1800) ** 1.2)
            # two-stage decay: fast "prompt sound" then long "aftersound" (unison coupling)
            env = 0.6 * np.exp(-t / (tau * 0.22)) + 0.4 * np.exp(-t / tau)
            ph = rng.uniform(0, 2 * np.pi)
            y += a * env * np.sin(2 * np.pi * fk * t + ph)
        gl, gr = np.cos((pans[s] + 1) * np.pi / 4), np.sin((pans[s] + 1) * np.pi / 4)
        out[:, 0] += y * gl
        out[:, 1] += y * gr
    out /= np.sqrt(n_str) * max(asum, 1e-6) ** 0.7  # tame loudness of partial-rich bass notes

    # hammer knock + key bottoming: a short woody thump and felt noise at the onset
    m = min(n, int(0.06 * sr))
    tm = np.arange(m) / sr
    thump = np.sin(2 * np.pi * (95 + 40 * rng.uniform()) * tm) * np.exp(-tm / 0.012)
    noise = filt(rng.standard_normal(m), "bandpass", 900 + 1500 * vel, sr, 0.8) * np.exp(-tm / 0.006)
    knock = (0.5 * thump + 0.6 * noise) * (0.04 + 0.12 * mech) * vel
    out[:m] += knock[:, None]

    # soundboard / case body
    if body > 0:
        ir = _soundboard_ir(sr, 7, age)
        ir = (1 - body) * np.eye(1, len(ir), 0).ravel() + body * ir
        out = signal.fftconvolve(out, ir[:, None], axes=0)[:n]

    out = fade_in(out, sr, 1.0)
    if has_damper and dur < T60:
        g = int(dur * sr)
        if g < n:
            rel = release * (1 + 2.5 * (key < 48))
            out = gate_fade(out, dur, rel, sr)
            # old felt: damper lands with a soft thud and a little buzz
            d = min(n - g, int(0.05 * sr))
            if d > 0 and mech > 0:
                td = np.arange(d) / sr
                thud = filt(rng.standard_normal(d), "lowpass", 600, sr) * np.exp(-td / 0.01)
                out[g:g + d] += (thud * 0.03 * mech * (0.5 + age) * vel)[:, None]
    return out * vel * 0.28


@instrument("epiano","Electric piano (FM tine, Rhodes-ish). Lovely with 'tremolo' and 'chorus'.", octave=4, voicing="spread",
            params={"bell": "0-1 tine attack (0.4)", "decay": "s (auto)", "bark": "0-1 drive at high velocity (0.3)"})
def epiano(freq, dur, vel, sr, rng, bell=0.4, decay=None, release=0.25, bark=0.3, **_):
    T = decay or float(np.clip(4.5 * (261.6 / freq) ** 0.5, 1.0, 8))
    n = int((min(dur, T) + release) * sr)
    t = np.arange(n) / sr
    idx = (0.6 + 2.2 * vel) * np.exp(-t / 0.35) + 0.3
    y = np.sin(2 * np.pi * freq * t + idx * np.sin(2 * np.pi * freq * t)) * np.exp(-t * 6.9 / T)
    if freq * 7 < sr * 0.45:
        y += bell * vel * 0.35 * np.sin(2 * np.pi * freq * 7.0 * t) * np.exp(-t / 0.03)
    k = 1 + bark * 3 * vel
    y = np.tanh(k * y) / np.tanh(k)
    y = gate_fade(fade_in(y, sr, 1.5), dur, release, sr)
    return y * vel * 0.4


@instrument("pad", "Warm detuned-saw pad (stereo). Slow attack; use for beds and atmospheres.", octave=4, voicing="spread",
            params={"cutoff": "Hz (1600)", "detune": "cents spread (14)", "voices": "saws per note (6)",
                    "attack": "s (0.8)", "release": "s (1.5)"})
def pad(freq, dur, vel, sr, rng, cutoff=1600, detune=14, voices=6, attack=0.8, decay=1.5, sustain=0.85,
        release=1.5, vibrato=0.0, **_):
    n = int((dur + release) * sr)
    t = np.arange(n) / sr
    vib = 1 + vibrato * 0.01 * np.sin(2 * np.pi * 5.2 * t)
    out = np.zeros((n, 2))
    for i in range(voices):
        c = (i / max(voices - 1, 1) - 0.5) * 2 * detune
        f = freq * 2 ** (c / 1200) * vib
        v = saw(f, n, sr, rng.uniform())
        p = (i / max(voices - 1, 1)) if voices > 1 else 0.5
        out[:, 0] += v * np.cos(p * np.pi / 2)
        out[:, 1] += v * np.sin(p * np.pi / 2)
    out /= np.sqrt(voices)
    out = filt(out, "lowpass", cutoff, sr, 0.8)
    out = filt(out, "highpass", 80, sr)
    out *= adsr(n, sr, attack, decay, sustain, release, dur)[:, None]
    return out * vel * 0.35


@instrument("strings", "String-ensemble pad (detuned saws with vibrato, brighter than pad).", octave=4, voicing="spread",
            params={"cutoff": "Hz (3200)", "attack": "s (0.35)", "release": "s (0.8)"})
def strings(freq, dur, vel, sr, rng, cutoff=3200, attack=0.35, release=0.8, **kw):
    return pad(freq, dur, vel, sr, rng, cutoff=cutoff, detune=kw.get("detune", 9), voices=kw.get("voices", 5),
               attack=attack, decay=2.0, sustain=0.9, release=release, vibrato=kw.get("vibrato", 0.6))


@instrument("pluck", "Synth pluck (saw+square, snappy filter env). Arps, plucky leads.", octave=4, voicing="close",
            params={"cutoff": "Hz floor (400)", "env": "Hz (5000)", "decay": "s (0.25)", "resonance": "(1.0)"})
def pluck(freq, dur, vel, sr, rng, cutoff=400, env=5000, decay=0.25, resonance=1.0, release=0.15, **_):
    n = int((min(dur, 2.0) + release + 0.3) * sr)
    t = np.arange(n) / sr
    osc = saw(freq, n, sr) * 0.7 + pulse(freq * 1.003, n, sr, 0.3) * 0.4
    y = tv_lowpass(osc, cutoff + env * vel * np.exp(-t / decay), sr, resonance)
    y *= adsr(n, sr, 0.002, decay * 2.5, 0.0, release, dur)
    return y * vel * 0.5


@instrument("lead", "Mono synth lead (detuned saws, delayed vibrato).", octave=5, voicing="root",
            params={"cutoff": "Hz (3500)", "vibrato": "semitones (0.15)", "attack": "s (0.01)"})
def lead(freq, dur, vel, sr, rng, cutoff=3500, vibrato=0.15, attack=0.01, release=0.15, **_):
    n = int((dur + release) * sr)
    t = np.arange(n) / sr
    vib = 2 ** (vibrato / 12 * np.sin(2 * np.pi * 5.5 * t) * np.clip((t - 0.25) / 0.3, 0, 1))
    y = saw(freq * vib, n, sr) + saw(freq * vib * 1.006, n, sr) * 0.7
    y = filt(y, "lowpass", cutoff, sr, 1.1)
    y *= adsr(n, sr, attack, 0.3, 0.75, release, dur)
    return y * vel * 0.3


@instrument("sine", "Soft sine/triangle-ish tone. Flute-y leads, test tones.", octave=5, voicing="root",
            params={"attack": "s (0.02)", "release": "s (0.2)"})
def sine_inst(freq, dur, vel, sr, rng, attack=0.02, release=0.2, **_):
    n = int((dur + release) * sr)
    y = sine(freq, n, sr) + 0.15 * sine(freq * 2, n, sr) + 0.05 * sine(freq * 3, n, sr)
    return y * adsr(n, sr, attack, 0.5, 0.85, release, dur) * vel * 0.5


@instrument("bell", "Glockenspiel/bell (inharmonic additive). Sparkly toppers.", octave=5, voicing="root",
            params={"decay": "s (2.5)"})
def bell(freq, dur, vel, sr, rng, decay=2.5, **_):
    n = int(decay * 1.2 * sr)
    t = np.arange(n) / sr
    y = np.zeros(n)
    for ratio, amp, dk in ((1, 1, 1), (2.756, 0.5, 0.5), (5.404, 0.25, 0.25), (8.933, 0.12, 0.12)):
        if freq * ratio < sr * 0.45:
            y += amp * np.sin(2 * np.pi * freq * ratio * t) * np.exp(-t * 6.9 / (decay * dk))
    return fade_in(y, sr, 0.5) * vel * 0.3


@instrument("organ", "Drawbar organ (additive). Use with 'chorus' or 'tremolo' for a rotary-ish feel.", octave=4,
            voicing="close", params={"drawbars": "list of 5 levels for 16',8',4',2 2/3',2' (default [0.6,1,0.5,0.3,0.2])"})
def organ(freq, dur, vel, sr, rng, drawbars=(0.6, 1.0, 0.5, 0.3, 0.2), release=0.05, **_):
    n = int((dur + release) * sr)
    y = np.zeros(n)
    for ratio, amp in zip((0.5, 1, 2, 3, 4), drawbars):
        if freq * ratio < sr * 0.45:
            y += amp * sine(freq * ratio, n, sr, rng.uniform())
    y *= adsr(n, sr, 0.005, 0.1, 1.0, release, dur)
    return y * vel * 0.2


@instrument("fm", "2-operator FM synth with pitch swoop + vibrato. Inharmonic ratios (1.41, 3.5, 7.13) = metallic/alien; "
            "integer ratios = bells/e-pianos/basses; index 0 = pure sine (theremin with vibrato).", octave=4, voicing="close",
            params={"ratio": "modulator:carrier ratio (1.41)", "index": "mod depth (3)", "index_decay": "s, index env (0.3); 0 = static",
                    "attack": "s (0.005)", "decay": "s (0.4)", "sustain": "0-1 (0.6)", "release": "s (0.2)",
                    "bend": "semitones the note STARTS away from its pitch, gliding in (0)", "bend_time": "s (0.15)",
                    "vibrato": "semitones (0)", "vib_rate": "Hz (6)", "feedback": "0-1 modulator self-FM grit (0)"})
def fm(freq, dur, vel, sr, rng, ratio=1.41, index=3.0, index_decay=0.3, attack=0.005, decay=0.4, sustain=0.6,
       release=0.2, bend=0.0, bend_time=0.15, vibrato=0.0, vib_rate=6.0, feedback=0.0, **_):
    n = int((dur + release) * sr) + 1
    t = np.arange(n) / sr
    semis = bend * np.exp(-t / max(bend_time / 3, 1e-3)) if bend else 0.0
    if vibrato:
        semis = semis + vibrato * np.sin(2 * np.pi * vib_rate * t) * np.clip(t / 0.15, 0, 1)
    f = freq * 2.0 ** (np.asarray(semis) / 12) * np.ones(n)
    idx = index * (0.4 + 0.6 * vel) * (np.exp(-t / index_decay) if index_decay else 1.0)
    mph = 2 * np.pi * np.cumsum(f * ratio) / sr
    mod = np.sin(mph)
    if feedback:
        mod = np.sin(mph + feedback * 1.5 * mod)
    y = np.sin(2 * np.pi * np.cumsum(f) / sr + idx * mod)
    y *= adsr(n, sr, attack, decay, sustain, release, dur)
    return y * vel * 0.4


# ------------------------------------------------------------------ drums

GM_DRUMS = {"kick": 36, "kick808": 36, "snare": 38, "clap": 39, "rim": 37, "hat": 42, "ohat": 46, "shaker": 70,
            "tom_lo": 45, "tom_mid": 47, "tom_hi": 50, "crash": 49, "ride": 51, "cowbell": 56}
_808_METAL = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)


def _metal(n, sr, rng, scale=1.0):
    t = np.arange(n) / sr
    y = sum(np.sign(np.sin(2 * np.pi * f * scale * t + rng.uniform(0, 6.28))) for f in _808_METAL)
    return y / 6


def _sweep_tone(n, sr, f_end, f_add, tau):
    t = np.arange(n) / sr
    f = f_end + f_add * np.exp(-t / tau)
    return np.sin(2 * np.pi * np.cumsum(f) / sr)


@instrument("drums", "Synth drum kit. Voices: " + ", ".join(GM_DRUMS) + ".", kind="drums",
            params={"kit": "'synth' (default, 808-ish metallic hats) or '909' (punchy house kick, noisy hats, big clap)",
            "voices": "per-voice params, e.g. {'kick': {'tune': -2, 'decay': 1.2}, 'snare': {'tone': 0.3}}",
                    "tune": "semitones, all voices", "decay": "multiplier, all voices"})
def drums(voice, dur, vel, sr, rng, tune=0.0, decay=1.0, tone=0.5, kit="synth", **_):
    tf = 2 ** (tune / 12)
    rnd = rng.standard_normal
    if kit == "909" and voice in ("kick", "snare", "clap", "hat", "ohat"):
        return fade_in(_drum909(voice, dur, sr, rng, tf, decay, tone), sr, 0.3) * vel * 0.8
    if voice == "kick":
        n = int(0.6 * decay * sr)
        t = np.arange(n) / sr
        body = _sweep_tone(n, sr, 50 * tf, 120 * tf, 0.035) * np.exp(-t / (0.22 * decay))
        click = filt(rnd(n), "highpass", 2500, sr) * np.exp(-t / 0.003) * 0.35
        y = np.tanh(1.6 * (body + click))
    elif voice == "kick808":
        n = int(1.4 * decay * sr)
        t = np.arange(n) / sr
        y = _sweep_tone(n, sr, 44 * tf, 70 * tf, 0.05) * np.exp(-t / (0.55 * decay))
        y = np.tanh(2.2 * y) * 0.9
    elif voice == "snare":
        n = int(0.45 * decay * sr)
        t = np.arange(n) / sr
        body = (np.sin(2 * np.pi * 185 * tf * t) + 0.6 * np.sin(2 * np.pi * 330 * tf * t)) * np.exp(-t / 0.05)
        nz = filt(filt(rnd(n), "highpass", 1200, sr), "lowpass", 9000, sr) * np.exp(-t / (0.15 * decay))
        y = (0.9 - tone * 0.5) * body * 0.6 + (0.5 + tone * 0.5) * nz
    elif voice == "clap":
        n = int(0.4 * decay * sr)
        t = np.arange(n) / sr
        env = sum(np.exp(-(t - o) / 0.005) * (t >= o) for o in (0, 0.011, 0.022))
        env = env + 0.8 * np.exp(-(t - 0.03) / (0.11 * decay)) * (t >= 0.03)
        y = filt(rnd(n), "bandpass", 1200 * tf, sr, 0.9) * env * 1.6
    elif voice == "rim":
        n = int(0.08 * sr)
        t = np.arange(n) / sr
        y = np.sin(2 * np.pi * 1700 * tf * t) * np.exp(-t / 0.008) + filt(rnd(n), "bandpass", 3000, sr, 2) * np.exp(-t / 0.004)
    elif voice in ("hat", "ohat"):
        dk = (0.04 if voice == "hat" else 0.32) * decay
        n = int(min(dk * 7, max(dur, 0.02) + 0.03 if voice == "ohat" else dk * 7) * sr) + 1
        t = np.arange(n) / sr
        y = 0.6 * _metal(n, sr, rng, tf) + 0.4 * rnd(n)
        y = filt(filt(y, "highpass", 7000, sr), "peak", 10000, sr, 1, 3) * np.exp(-t / dk)
        if voice == "ohat":
            y = gate_fade(y, dur, 0.03, sr)
        y *= 0.7
    elif voice == "shaker":
        n = int(0.15 * decay * sr)
        t = np.arange(n) / sr
        a = 0.012
        y = filt(rnd(n), "bandpass", 7500, sr, 1.2) * (t / a) * np.exp(1 - t / a) * 0.8
    elif voice.startswith("tom"):
        f = {"tom_lo": 85, "tom_mid": 120, "tom_hi": 165}[voice] * tf
        n = int(0.6 * decay * sr)
        t = np.arange(n) / sr
        y = _sweep_tone(n, sr, f, f * 0.6, 0.06) * np.exp(-t / (0.22 * decay))
        y += filt(rnd(n), "lowpass", 3000, sr) * np.exp(-t / 0.01) * 0.2
    elif voice in ("crash", "ride"):
        dk = (1.6 if voice == "crash" else 1.0) * decay
        n = int(dk * 3 * sr)
        t = np.arange(n) / sr
        y = _metal(n, sr, rng, tf * (1.0 if voice == "crash" else 1.9)) * 0.5 + rnd(n) * (0.6 if voice == "crash" else 0.25)
        y = filt(y, "highpass", 4000 if voice == "crash" else 5000, sr) * np.exp(-t / (dk / 2))
        if voice == "ride":
            y += 0.15 * np.sin(2 * np.pi * 2350 * tf * t) * np.exp(-t / 0.4)
        y *= 0.45
    elif voice == "cowbell":
        n = int(0.4 * decay * sr)
        t = np.arange(n) / sr
        y = filt(pulse(540 * tf, n, sr) + pulse(800 * tf, n, sr), "bandpass", 2600, sr, 1.0) * np.exp(-t / 0.09)
    else:
        raise ValueError(f"Unknown drum voice {voice!r}. Voices: {', '.join(GM_DRUMS)}")
    return fade_in(y, sr, 0.3) * vel * 0.8


def _drum909(voice, dur, sr, rng, tf, decay, tone):
    rnd = rng.standard_normal
    if voice == "kick":
        n = int(0.7 * decay * sr)
        t = np.arange(n) / sr
        body = _sweep_tone(n, sr, 52 * tf, 190 * tf, 0.018) * np.exp(-t / (0.3 * decay))
        click = filt(rnd(n), "bandpass", 3500, sr, 0.7) * np.exp(-t / 0.002) * 0.6
        return np.tanh(2.4 * (body + click)) * 0.95
    if voice == "snare":
        n = int(0.4 * decay * sr)
        t = np.arange(n) / sr
        body = (np.sin(2 * np.pi * 200 * tf * t) + 0.5 * np.sin(2 * np.pi * 360 * tf * t)) * np.exp(-t / 0.04)
        nz = filt(rnd(n), "highpass", 2000, sr) * np.exp(-t / (0.16 * decay))
        return (1 - tone * 0.5) * body * 0.5 + (0.6 + tone * 0.4) * nz
    if voice == "clap":
        n = int(0.5 * decay * sr)
        t = np.arange(n) / sr
        env = sum(np.exp(-(t - o) / 0.006) * (t >= o) for o in (0, 0.009, 0.019, 0.028))
        env = env + np.exp(-(t - 0.035) / (0.16 * decay)) * (t >= 0.035)
        return filt(filt(rnd(n), "bandpass", 1100 * tf, sr, 0.7), "peak", 2500, sr, 1, 4) * env * 1.4
    # hats: mostly noise, bright, short choke for closed
    dk = (0.05 if voice == "hat" else 0.45) * decay
    n = int((dk * 6 if voice == "hat" else max(dur, 0.02) + 0.05) * sr) + 1
    t = np.arange(n) / sr
    y = 0.8 * rnd(n) + 0.3 * _metal(n, sr, rng, tf * 1.3)
    y = filt(filt(y, "highpass", 8000, sr), "peak", 11000, sr, 1, 4) * np.exp(-t / dk)
    if voice == "ohat":
        y = gate_fade(y, dur, 0.03, sr)
    return y * 0.65


def get_instrument(name: str) -> Instrument:
    if name not in INSTRUMENTS:
        raise ValueError(f"Unknown instrument {name!r}. Available: {', '.join(INSTRUMENTS)}")
    return INSTRUMENTS[name]


from . import character, m1  # noqa: E402,F401  (registers m1_* instruments + character fx)


def _register_voice():
    from .voice import PHONEMES, VOICE_TYPES, sing
    INSTRUMENTS["voice"] = Instrument(
        "voice", sing,
        "From-scratch formant singing synth (vintage computer-singer timbre). Use part 'notes' with per-note "
        "'lyric' (dictionary words) or 'ph' phonemes. Renders the whole line continuously (glides, coarticulation).",
        kind="voice", octave=4, voicing="root",
        params={"voice": f"{'|'.join(VOICE_TYPES)} (female)", "vibrato": "semitones (0.35)", "vib_rate": "Hz (5.4)",
                "breath": "0-0.3 breathiness (by voice)", "brightness": "0-1 (0.5)", "portamento": "s glide (0.07)",
                "drift_cents": "slow pitch wander (6)", "phonemes": " ".join(sorted(PHONEMES))})


_register_voice()
