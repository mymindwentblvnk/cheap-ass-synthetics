"""From-scratch singing synthesizer (source-filter / formant synthesis, Klatt-style).

Glottal source (band-limited saw at f0 + vibrato + breath) -> cascade of 5 time-varying formant
resonators (the vocal tract) + parallel band-passed noise for fricatives and plosive bursts.
Lyrics are phonemes (ARPAbet-like) per note; a small dictionary covers common words.

The whole vocal line is rendered as ONE continuous signal so notes glide and phonemes coarticulate.
"""
from __future__ import annotations

import re

import numpy as np
from scipy import signal

from .dsp import biquad, filt, saw

# ------------------------------------------------------------------ phoneme inventory

VOWELS = {  # F1, F2, F3 (adult male averages; scaled for other voice types)
    "AA": (730, 1090, 2440), "AE": (660, 1720, 2410), "AH": (640, 1190, 2390), "AO": (570, 840, 2410),
    "EH": (530, 1840, 2480), "ER": (490, 1350, 1690), "IH": (390, 1990, 2550), "IY": (270, 2290, 3010),
    "UH": (440, 1020, 2240), "UW": (300, 870, 2240), "AX": (500, 1500, 2500),
}
DIPHTHONGS = {"AY": ("AA", "IY"), "EY": ("EH", "IY"), "OW": ("AO", "UW"), "AW": ("AA", "UW"), "OY": ("AO", "IY")}

# kind, duration s, formants (None = take from neighbouring vowel), voicing amp, frication amp,
# frication centre Hz, frication bandwidth Hz
CONS = {
    "M": ("nasal", 0.08, (250, 1000, 2200), 0.45, 0, 0, 0),
    "N": ("nasal", 0.07, (250, 1450, 2400), 0.45, 0, 0, 0),
    "NG": ("nasal", 0.08, (250, 2000, 2600), 0.45, 0, 0, 0),
    "L": ("liquid", 0.07, (380, 1000, 2800), 0.65, 0, 0, 0),
    "R": ("liquid", 0.08, (330, 1100, 1500), 0.65, 0, 0, 0),
    "W": ("glide", 0.07, (290, 610, 2150), 0.6, 0, 0, 0),
    "Y": ("glide", 0.06, (260, 2070, 3020), 0.6, 0, 0, 0),
    "S": ("fric", 0.12, None, 0.0, 0.55, 6200, 2500),
    "Z": ("fric", 0.10, None, 0.3, 0.35, 6200, 2500),
    "SH": ("fric", 0.12, None, 0.0, 0.55, 3000, 1800),
    "ZH": ("fric", 0.10, None, 0.3, 0.35, 3000, 1800),
    "F": ("fric", 0.10, None, 0.0, 0.22, 5000, 6000),
    "V": ("fric", 0.08, None, 0.4, 0.15, 4500, 5000),
    "TH": ("fric", 0.10, None, 0.0, 0.18, 5500, 5000),
    "DH": ("fric", 0.06, None, 0.4, 0.10, 5000, 5000),
    "HH": ("aspirate", 0.08, None, 0.0, 0, 0, 0),
    "P": ("stop", 0.0, None, 0.0, 0.5, 1200, 2000),
    "B": ("stop", 0.0, None, 0.2, 0.35, 1200, 2000),
    "T": ("stop", 0.0, None, 0.0, 0.6, 4500, 3000),
    "D": ("stop", 0.0, None, 0.2, 0.4, 4000, 3000),
    "K": ("stop", 0.0, None, 0.0, 0.55, 2200, 1500),
    "G": ("stop", 0.0, None, 0.2, 0.4, 2200, 1500),
    "CH": ("affric", 0.0, None, 0.0, 0.55, 3000, 1800),
    "JH": ("affric", 0.0, None, 0.25, 0.4, 3000, 1800),
}

# small pronunciation dictionary (lowercase words -> phonemes); extend freely
WORDS = {
    "a": "AH", "all": "AO L", "and": "AE N D", "are": "AA R", "back": "B AE K", "be": "B IY", "been": "B IH N",
    "but": "B AH T", "call": "K AO L", "can": "K AE N", "city": "S IH T IY", "come": "K AH M", "day": "D EY",
    "did": "D IH D", "do": "D UW", "down": "D AW N", "friend": "F R EH N D", "game": "G EY M", "glow": "G L OW",
    "go": "G OW", "gone": "G AO N", "home": "HH OW M", "i": "AY", "in": "IH N", "is": "IH Z", "it": "IH T",
    "long": "L AO NG", "lost": "L AO S T", "love": "L AH V", "me": "M IY", "my": "M AY", "night": "N AY T",
    "no": "N OW", "now": "N AW", "oh": "OW", "on": "AA N", "one": "W AH N", "play": "P L EY", "playing": "P L EY IH NG",
    "say": "S EY", "six": "S IH K S", "so": "S OW", "stay": "S T EY", "the": "DH AH", "time": "T AY M",
    "to": "T UW", "too": "T UW", "vice": "V AY S", "where": "W EH R", "why": "W AY", "you": "Y UW",
    "you've": "Y UW V", "your": "Y AO R", "much": "M AH CH",
}

PHONEMES = set(VOWELS) | set(DIPHTHONGS) | set(CONS)

VOICE_TYPES = {  # formant scale, F4, F5, breathiness
    "male": (1.0, 3300, 4200, 0.04),
    "female": (1.16, 4000, 4800, 0.07),
    "child": (1.3, 4300, 5200, 0.06),
    "robot": (1.05, 3500, 4500, 0.0),
}
BANDWIDTHS = (80, 100, 140, 220, 280)


def to_phonemes(lyric: str | None, ph: str | None) -> list[str]:
    if ph:
        toks = ph.upper().split()
    elif lyric:
        toks = []
        for w in re.findall(r"[a-zA-Z']+", lyric.lower()):
            if w not in WORDS:
                raise ValueError(f"no pronunciation for {w!r}; give phonemes with 'ph' (e.g. 'HH EH N'). "
                                 f"Phonemes: {' '.join(sorted(PHONEMES))}")
            toks += WORDS[w].split()
    else:
        toks = ["AA"]  # vocalise
    bad = [t for t in toks if t not in PHONEMES]
    if bad:
        raise ValueError(f"unknown phonemes {bad}; use: {' '.join(sorted(PHONEMES))}")
    return toks


# ------------------------------------------------------------------ control tracks

class Tracks:
    """Parameter tracks at a 1 kHz control rate."""
    RATE = 1000

    def __init__(self, n_frames: int):
        z = lambda v=0.0: np.full(n_frames, v)
        self.F = np.tile(np.array(VOWELS["AX"], float), (n_frames, 1))
        self.AV, self.AF, self.AH = z(), z(), z()
        self.FC, self.FBW = z(4000), z(3000)
        self.f0 = z(np.nan)
        self.vib = z()  # vibrato amount 0..1

    def seg(self, t0, t1, **kv):
        a, b = int(max(t0, 0) * self.RATE), int(max(t1, 0) * self.RATE)
        b = min(b, len(self.AV))
        if b <= a:
            return
        for k, v in kv.items():
            arr = getattr(self, k)
            if k == "F":
                if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], tuple):  # glide from->to
                    w = np.linspace(0, 1, b - a)[:, None]
                    arr[a:b] = np.array(v[0]) * (1 - w) + np.array(v[1]) * w
                else:
                    arr[a:b] = v
            else:
                arr[a:b] = v


def _syllable_parts(ph: list[str]):
    vi = next((i for i, p in enumerate(ph) if p in VOWELS or p in DIPHTHONGS), None)
    if vi is None:
        return ph, None, []
    return ph[:vi], ph[vi], ph[vi + 1:]


def _vowel_formants(v):
    return VOWELS[DIPHTHONGS[v][0]] if v in DIPHTHONGS else VOWELS[v]


def _cons_dur(p):
    kind, dur = CONS[p][0], CONS[p][1]
    if kind == "stop":
        return 0.05 + 0.015 + (0.035 if CONS[p][3] == 0 else 0.0)
    if kind == "affric":
        return 0.04 + 0.09
    return dur


def _put_cons(tr: Tracks, p: str, t: float, vowel_F, voiced_next: bool) -> float:
    """Write consonant p starting at t; returns end time."""
    kind, dur, form, av, af, fc, fbw = CONS[p]
    if kind in ("nasal", "liquid", "glide"):
        tr.seg(t, t + dur, F=form, AV=av, AF=0, AH=0)
        return t + dur
    if kind == "fric":
        tr.seg(t, t + dur, F=vowel_F, AV=av, AF=af, FC=fc, FBW=fbw, AH=0)
        return t + dur
    if kind == "aspirate":
        tr.seg(t, t + dur, F=vowel_F, AV=0, AF=0, AH=0.45)
        return t + dur
    if kind == "stop":
        clos, burst = 0.05, 0.015
        tr.seg(t, t + clos, F=vowel_F, AV=av * 0.5, AF=0, AH=0)
        tr.seg(t + clos, t + clos + burst, F=vowel_F, AV=av, AF=af, FC=fc, FBW=fbw, AH=0)
        end = t + clos + burst
        if av == 0:  # voiceless stops are aspirated
            tr.seg(end, end + 0.035, F=vowel_F, AV=0, AF=0, AH=0.35)
            end += 0.035
        return end
    if kind == "affric":
        tr.seg(t, t + 0.04, F=vowel_F, AV=av * 0.4, AF=0, AH=0)
        tr.seg(t + 0.04, t + 0.13, F=vowel_F, AV=av, AF=af, FC=fc, FBW=fbw, AH=0)
        return t + 0.13
    raise ValueError(p)


def build_tracks(notes: list[dict], n_frames: int, scale: float, legato: float = 0.06) -> Tracks:
    """notes: [{t, dur, midi, vel, ph:[...]}] sorted by t. Times in seconds."""
    tr = Tracks(n_frames)
    prev_end = 0.0
    for i, nt in enumerate(notes):
        onset, vowel, coda = _syllable_parts(nt["ph"])
        vF = tuple(f * scale for f in _vowel_formants(vowel or "AX"))
        on_d = sum(_cons_dur(p) for p in onset)
        co_d = sum(_cons_dur(p) for p in coda)
        start = max(nt["t"] - on_d * 0.6, prev_end)  # sing consonants slightly ahead of the beat
        end = nt["t"] + nt["dur"]
        nxt = notes[i + 1]["t"] if i + 1 < len(notes) else None
        if nxt is not None and end > nxt - 0.01:
            end = nxt - 0.01
        t = start
        for p in onset:
            t = _put_cons(tr, p, t, vF, True)
        v_start = t
        v_end = max(end - co_d, v_start + 0.06)
        amp = 0.55 + 0.45 * nt["vel"]
        if vowel in DIPHTHONGS:
            a, b = DIPHTHONGS[vowel]
            Fa = tuple(f * scale for f in VOWELS[a])
            Fb = tuple(f * scale for f in VOWELS[b])
            mid = v_start + (v_end - v_start) * 0.72
            tr.seg(v_start, mid, F=Fa, AV=amp, AF=0, AH=0)
            tr.seg(mid, v_end, F=(Fa, Fb), AV=amp, AF=0, AH=0)
        elif vowel:
            tr.seg(v_start, v_end, F=vF, AV=amp, AF=0, AH=0)
        t = v_end
        lastF = tuple(f * scale for f in VOWELS[DIPHTHONGS[vowel][1]]) if vowel in DIPHTHONGS else vF
        for p in coda:
            t = _put_cons(tr, p, t, lastF, False)
        # pitch + vibrato (vibrato blooms on held vowels)
        tr.seg(start, t + legato, f0=nt["midi"])
        a0, a1 = int(v_start * Tracks.RATE), int(v_end * Tracks.RATE)
        if a1 > a0:
            age = np.arange(a1 - a0) / Tracks.RATE
            tr.vib[a0:min(a1, n_frames)] = np.clip((age - 0.25) / 0.5, 0, 1)[: max(0, min(a1, n_frames) - a0)]
        prev_end = t
    return tr


# ------------------------------------------------------------------ synthesis

def _smooth(x, ms, rate=Tracks.RATE):
    k = max(1, int(ms * rate / 1000))
    if k == 1:
        return x
    w = np.hanning(k + 2)[1:-1]
    w /= w.sum()
    if x.ndim == 1:
        return np.convolve(np.pad(x, (k, k), mode="edge"), w, "same")[k:-k]
    return np.stack([_smooth(x[:, i], ms, rate) for i in range(x.shape[1])], axis=1)


def synthesize(tr: Tracks, n: int, sr: int, rng, voice="female", vibrato=0.35, vib_rate=5.4,
               breath=None, brightness=0.5, portamento=0.07, drift_cents=6.0) -> np.ndarray:
    scale, F4, F5, br = VOICE_TYPES[voice]
    breath = br if breath is None else breath
    R = Tracks.RATE
    frames = len(tr.AV)
    tt = np.arange(n) / sr
    up = lambda x: np.interp(tt, np.arange(frames) / R, x)

    # pitch: fill unvoiced gaps by holding, glide (portamento), vibrato, slow drift
    f0 = tr.f0.copy()
    idx = np.where(~np.isnan(f0))[0]
    if len(idx) == 0:
        return np.zeros(n)
    f0 = np.interp(np.arange(frames), idx, f0[idx])
    f0 = _smooth(f0, portamento * 1000)
    vib = _smooth(tr.vib, 80)
    t_fr = np.arange(frames) / R
    drift = np.cumsum(rng.standard_normal(frames))
    drift = _smooth(drift - np.linspace(drift[0], drift[-1], frames), 400)
    drift = drift / (np.abs(drift).max() + 1e-9) * drift_cents / 100
    rate_wobble = vib_rate * (1 + 0.04 * np.sin(2 * np.pi * 0.37 * t_fr))
    vib_phase = 2 * np.pi * np.cumsum(rate_wobble) / R
    midi = f0 + vibrato * vib * np.sin(vib_phase) + drift
    freq = up(440.0 * 2 ** ((midi - 69) / 12))

    AV = up(_smooth(tr.AV, 12))
    AF = up(_smooth(tr.AF, 6))
    AH = up(_smooth(tr.AH, 10))
    FC = up(_smooth(tr.FC, 10))
    FBW = up(_smooth(tr.FBW, 10))
    F = _smooth(tr.F, 25)

    # glottal source: saw (~ -6 dB/oct incl. lip radiation) with soft tilt + shimmer
    shimmer = 1 + 0.03 * up(_smooth(rng.standard_normal(frames), 15))
    glot = saw(freq, n, sr) * shimmer
    glot = filt(glot, "lowpass", 6000 + 4000 * brightness, sr, 0.6)
    noise = rng.standard_normal(n)
    asp = filt(noise, "highpass", 500, sr)
    src = glot * AV + asp * (AH * 0.5 + breath * AV)

    # vocal tract: cascade of time-varying resonators (block-wise coefficient updates)
    y = src
    block = 32
    Fs = [up(F[:, 0]), up(F[:, 1]), up(F[:, 2]), np.full(n, F4), np.full(n, F5)]
    for k in range(5):
        bw = BANDWIDTHS[k]
        out = np.empty(n)
        zi = np.zeros(2)
        C = -np.exp(-2 * np.pi * bw / sr)
        for s in range(0, n, block):
            e = min(s + block, n)
            fk = min(Fs[k][s], sr * 0.45)
            Bc = 2 * np.exp(-np.pi * bw / sr) * np.cos(2 * np.pi * fk / sr)
            A = 1 - Bc - C
            out[s:e], zi = signal.lfilter([A], [1, -Bc, -C], y[s:e], zi=zi)
        y = out

    # frication: band-passed noise, time-varying centre
    fr = np.empty(n)
    zi = np.zeros(2)
    for s in range(0, n, block):
        e = min(s + block, n)
        b, a = biquad("bandpass", FC[s], sr, max(FC[s] / max(FBW[s], 1), 0.3))
        fr[s:e], zi = signal.lfilter(b, a, noise[s:e], zi=zi)
    fr *= AF

    out = y + fr * 0.6
    # presence / pre-emphasis: the cascade model rolls off too fast above F2 for intelligibility
    out = filt(out, "highshelf", 1400, sr, 0.7, 6 + 8 * brightness)
    out = filt(out, "peak", 3000, sr, 1.2, 3 * brightness)  # a touch of "singer's formant"
    out = filt(out, "highpass", 90, sr)
    return out


def sing(events, n: int, sr: int, rng, voice="female", **params) -> np.ndarray:
    """Engine entry point: events have .t .dur .note(midi) .vel .params{lyric, ph}."""
    scale = VOICE_TYPES[voice][0]
    notes = []
    for e in sorted(events, key=lambda e: e.t):
        notes.append({"t": e.t, "dur": e.dur, "midi": e.note + e.cents / 100, "vel": min(e.vel, 1.0),
                      "ph": to_phonemes(e.params.get("lyric"), e.params.get("ph"))})
    frames = int(n / sr * Tracks.RATE) + 1
    tr = build_tracks(notes, frames, scale)
    y = synthesize(tr, n, sr, rng, voice=voice, **params)
    pk = np.max(np.abs(y)) + 1e-9
    return y / pk * 0.7
