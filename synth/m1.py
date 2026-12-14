"""Korg M1-flavoured voices for 90s house. Modelled on the character of the ROM sounds, not their samples.

- m1_organ : the percussive "bass organ" (hollow drawbar tone + barky 2nd/3rd harmonic percussion + key click)
- m1_piano : bright, thin, chorused house piano (stabs and 7th/9th chords)
- m1_pad   : airy "Universe"-style pad (bright saw ensemble + breathy vowel layer)
"""
from __future__ import annotations

import numpy as np

from .dsp import adsr, fade_in, filt, gate_fade, saw, sine
from .instruments import instrument, pad

# (harmonic ratio, level): 16' 8' 5 1/3' 4' 2 2/3' 2' 1 3/5' 1 1/3' 1' -> relative to the played pitch
_ORGAN_HARMONICS = ((1, 1.0), (2, 0.85), (3, 0.55), (4, 0.45), (5, 0.12), (6, 0.3), (8, 0.22), (10, 0.06), (12, 0.08))


@instrument("m1_organ", "M1-style house bass organ: hollow, percussive 'bark' attack, key click. Play as bass "
            "(part 'bass', octave 2) for the classic 90s house organ bassline, or as chords/stabs.",
            octave=2, voicing="root",
            params={"decay": "s to reach sustain (0.3)", "sustain": "0-1 level after bark (0.5)",
                    "perc": "0-1 bark strength (0.7)", "click": "0-1 key click (0.5)",
                    "brightness": "0-1 upper drawbars (0.6)", "release": "s (0.05)"})
def m1_organ(freq, dur, vel, sr, rng, decay=0.3, sustain=0.5, perc=0.7, click=0.5, brightness=0.6,
             release=0.05, **_):
    n = int((dur + release) * sr) + 1
    t = np.arange(n) / sr
    bright = brightness * (0.7 + 0.3 * vel)
    y = np.zeros(n)
    for r, a in _ORGAN_HARMONICS:
        if freq * r > sr * 0.45:
            break
        lvl = a * (bright / 0.6) ** (np.log2(r) * 0.8) if r > 2 else a
        y += lvl * np.sin(2 * np.pi * freq * r * t + rng.uniform(0, 0.3))
    # percussion: decaying 2nd + 3rd harmonic gives the plucky bass-organ bark
    pe = np.exp(-t / 0.09) * perc * (0.6 + 0.4 * vel)
    y += pe * (0.9 * np.sin(2 * np.pi * freq * 2 * t) + 0.7 * np.sin(2 * np.pi * freq * 3 * t))
    env = sustain + (1 - sustain) * np.exp(-t / max(decay, 0.01))
    y *= env
    if click:
        k = min(n, int(0.012 * sr))
        c = filt(rng.standard_normal(k), "bandpass", 2600, sr, 0.8) * np.exp(-np.arange(k) / sr / 0.003)
        y[:k] += c * click * 0.8
    y = np.tanh(1.4 * y / 2.5) * 2.5 / 1.4  # gentle ROM/output-stage saturation
    y = filt(y, "lowpass", 6500, sr)
    y = filt(y, "highpass", 35, sr)
    y = gate_fade(fade_in(y, sr, 1.0), dur, release, sr)
    return y * vel * 0.28


@instrument("m1_piano", "M1-style house piano: bright, thin, chorused, punchy attack. Offbeat stabs and 7th/9th chords.",
            octave=4, voicing="spread",
            params={"brightness": "0-1 (0.8)", "decay": "s (auto, shorter than acoustic)", "detune": "cents L/R (7)",
                    "release": "s (0.2)"})
def m1_piano(freq, dur, vel, sr, rng, brightness=0.8, decay=None, detune=7.0, release=0.2, **_):
    T = decay or float(np.clip(3.5 * (261.6 / freq) ** 0.5, 0.6, 6.0))
    n = int((min(dur, T) + release) * sr)
    t = np.arange(n) / sr
    tilt = 1.5 - 0.6 * brightness * (0.5 + 0.5 * vel)
    out = np.zeros((n, 2))
    for ch, cents in enumerate((-detune / 2, detune / 2)):
        f0 = freq * 2 ** (cents / 1200)
        for k in range(1, 24):
            fk = k * f0 * np.sqrt(1 + 0.0003 * k * k)
            if fk > sr * 0.45:
                break
            amp = k ** -tilt * (1.5 if 2 <= k <= 5 else 1.0)
            dk = T / (1 + 0.6 * (k - 1))
            env = 0.55 * np.exp(-t * 6.9 / dk) + 0.45 * np.exp(-t / (0.08 + 0.02 / k))
            out[:, ch] += amp * env * np.sin(2 * np.pi * fk * t + rng.uniform(0, 6.28))
    k = min(n, int(0.01 * sr))
    hit = filt(rng.standard_normal(k), "highpass", 2000, sr) * np.exp(-np.arange(k) / sr / 0.002) * 0.4 * vel
    out[:k] += hit[:, None]
    out = filt(out, "peak", 300, sr, 0.9, -4)
    out = filt(out, "peak", 3000, sr, 0.9, 4 * brightness)
    out = filt(out, "highpass", 90, sr)
    out = gate_fade(fade_in(out, sr, 0.5), dur, release, sr)
    return out * vel * 0.3


@instrument("m1_pad", "M1 'Universe'-style airy pad: bright saw ensemble + breathy 'ah' vowel layer, slow swell.",
            octave=4, voicing="spread",
            params={"air": "0-1 breathy vowel layer (0.5)", "cutoff": "Hz (4000)", "attack": "s (0.6)",
                    "release": "s (1.8)"})
def m1_pad(freq, dur, vel, sr, rng, air=0.5, cutoff=4000, attack=0.6, release=1.8, **_):
    base = pad(freq, dur, vel, sr, rng, cutoff=cutoff, detune=10, voices=5, attack=attack, decay=2.0,
               sustain=0.9, release=release, vibrato=0.25)
    n = len(base)
    t = np.arange(n) / sr
    src = saw(freq * (1 + 0.002 * np.sin(2 * np.pi * 4.8 * t)), n, sr) + 0.3 * rng.standard_normal(n)
    vox = filt(src, "bandpass", 750, sr, 4) + 0.6 * filt(src, "bandpass", 1150, sr, 5) + 0.25 * filt(src, "bandpass", 2600, sr, 6)
    vox *= adsr(n, sr, attack * 1.3, 2.0, 0.85, release, dur) * vel * 0.5 * air
    return base + np.stack([vox * 0.9, vox * 1.1], axis=1)
