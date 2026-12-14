"""Spec -> note events -> audio."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from . import patterns as P
from .dsp import db, pan_gains, to_stereo
from .character import resolve_character
from .effects import FxCtx, apply_chain, chain_tail
from .instruments import GM_DRUMS, get_instrument
from .theory import (Key, chord_at, midi_to_freq, midi_to_name, note_to_midi, parse_key,
                     parse_progression, voice_chord)

DEFAULT_CHARACTER = "warm"
PART_TYPES = ("strum", "arpeggio", "chords", "bass", "notes", "drums")


@dataclass
class Event:
    t: float          # seconds
    dur: float        # gate seconds
    note: int | str   # midi number, or drum voice name
    vel: float
    params: dict = field(default_factory=dict)
    cents: float = 0.0  # per-note detune (humanize / character)


@dataclass
class Timing:
    bpm: float
    num: int
    den: int
    bars: float
    swing: float = 0.0

    @property
    def beat_s(self) -> float:
        return 60.0 / self.bpm

    @property
    def bar_beats(self) -> float:
        return self.num * 4 / self.den

    @property
    def bar_s(self) -> float:
        return self.bar_beats * self.beat_s

    @property
    def steps_per_bar(self) -> int:
        return int(round(self.num * 16 / self.den))

    @property
    def loop_s(self) -> float:
        return self.bars * self.bar_s


@dataclass
class Hit:
    t: float       # seconds (swing applied)
    dur: float     # pattern length incl. '-' holds
    legato: float  # time until next hit (or loop end)
    tok: object    # str char or tuple of chars
    bar: int


def tokenize(p: str) -> list:
    p = re.sub(r"[\s|]", "", p)
    toks, i = [], 0
    while i < len(p):
        if p[i] in "([":
            j = p.index(")" if p[i] == "(" else "]", i)
            toks.append(tuple(p[i + 1:j]))
            i = j + 1
        else:
            toks.append(p[i])
            i += 1
    return toks


def expand(pattern: str, tm: Timing) -> list[Hit]:
    toks = tokenize(pattern)
    if not toks:
        return []
    spb = tm.steps_per_bar
    L = len(toks)
    total_bars = int(math.ceil(tm.bars))
    if L % spb == 0:
        step = tm.bar_s / spb
        seq = [toks[i % L] for i in range(total_bars * spb)]
    else:
        step = tm.bar_s / L
        seq = toks * total_bars
    grid16 = tm.bar_s / spb
    swingable = abs(step - grid16) < 1e-9 or abs(step - 2 * grid16) < 1e-9
    end_s = tm.loop_s
    idx = [i for i, t in enumerate(seq) if t not in (".", "-") and i * step < end_s - 1e-9]
    hits = []
    for k, i in enumerate(idx):
        n = 1
        while i + n < len(seq) and seq[i + n] == "-":
            n += 1
        t = i * step
        if swingable and i % 2 == 1:
            t += tm.swing * step / 3
        nxt = idx[k + 1] * step if k + 1 < len(idx) else end_s
        hits.append(Hit(t, n * step, max(nxt - t, step), seq[i], int(i * step / tm.bar_s + 1e-9)))
    return hits


def parse_bars(spec, total_bars: int) -> set[int] | None:
    """play_bars: [1,2,5] or '5-8' or ['1-4', 7] (1-based) -> 0-based set."""
    if spec is None:
        return None
    items = spec if isinstance(spec, list) else [spec]
    out = set()
    for it in items:
        s = str(it)
        if "-" in s:
            a, b = s.split("-")
            out.update(range(int(a) - 1, int(b)))
        else:
            out.add(int(s) - 1)
    return out


def _resolve_pattern(kind: str, pat):
    if pat is None:
        return None
    if isinstance(pat, str) and pat in P.PRESETS.get(kind, {}):
        return P.PRESETS[kind][pat]
    return pat


class SpecError(ValueError):
    pass


def build_events(spec: dict, track: dict, tm: Timing, key: Key | None, slots, rng) -> tuple[list[Event], dict]:
    inst = get_instrument(track["instrument"])
    part = track.get("part") or ("drums" if inst.kind == "drums" else "chords")
    if part not in PART_TYPES:
        raise SpecError(f"track {track.get('name')}: unknown part {part!r}; use one of {PART_TYPES}")
    vel_scale = float(track.get("velocity", 1.0))
    octave = int(track.get("octave", inst.octave))
    events: list[Event] = []
    info: dict = {"part": part}
    bs = tm.beat_s

    def slot_for(t):
        return chord_at(slots, t / bs) if slots else None

    # ---- voicings per chord slot (voice-led sequentially)
    voicings: dict[int, list[int]] = {}
    if part in ("strum", "arpeggio", "chords") or (part == "bass" and slots):
        if not slots:
            raise SpecError(f"track {track.get('name')}: part {part!r} needs a 'progression'")
        style = track.get("voicing", inst.voicing if part != "bass" else "root")
        drone = [note_to_midi(d) for d in track.get("drone", [])]
        prev = None
        for s in slots:
            v = voice_chord(s.chord, style, octave, prev, drone, track.get("max_voices"),
                            note_to_midi(track["top"]) if "top" in track else None)
            voicings[id(s)] = v
            prev = v or prev
        info["voicings"] = [(s.start, s.chord, voicings[id(s)]) for s in slots]

    if part == "strum":
        pat = _resolve_pattern("strum", track.get("pattern", "pop"))
        strum_s = track.get("strum_ms", 14) / 1000
        up_n = track.get("up_strings", 4)
        sustain = track.get("sustain", "legato")
        base = {"D": 0.95, "d": 0.6, "U": 0.75, "u": 0.5, "x": 0.55, "m": 0.8}
        for h in expand(pat, tm):
            s = slot_for(h.t)
            notes = voicings.get(id(s), []) if s else []
            if not notes:
                continue
            if h.tok not in base:
                raise SpecError(f"strum pattern char {h.tok!r} unknown (use D d U u x m . -)")
            end = h.t + (h.legato if sustain == "legato" else h.dur)
            params = {}
            if h.tok in "Uu":
                order = sorted(notes)[-up_n:][::-1]
            elif h.tok == "m":
                order = sorted(notes)[:3]
                params = {"palm": True}
            else:
                order = sorted(notes)
                if h.tok == "x":
                    params = {"mute": True}
            sp = strum_s * (0.7 if h.tok in "Uu" else 1.0) * (0.5 if h.tok == "x" else 1.0)
            for k, n in enumerate(order):
                t = h.t + k * sp
                v = base[h.tok] * (1 - 0.03 * k) * vel_scale
                events.append(Event(t, max(end - t, 0.02), n, v, dict(params)))

    elif part == "arpeggio":
        pat = _resolve_pattern("arpeggio", track.get("pattern", "indie"))
        sustain = track.get("sustain", "ring")
        for h in expand(pat, tm):
            s = slot_for(h.t)
            notes = voicings.get(id(s), []) if s else []
            if not notes:
                continue
            chars = h.tok if isinstance(h.tok, tuple) else (h.tok,)
            for c in chars:
                if c == "x":
                    idxs = range(len(notes))
                elif c.isdigit():
                    idxs = [int(c)]
                else:
                    raise SpecError(f"arpeggio pattern char {c!r} unknown (digits 0-9, (..) groups, . -)")
                for i in idxs:
                    n = notes[i % len(notes)] + 12 * (i // len(notes))
                    if sustain == "ring":
                        dur = max(s.end * bs - h.t + 0.03, h.dur)
                    elif sustain == "legato":
                        dur = h.legato
                    else:
                        dur = h.dur
                    events.append(Event(h.t, dur, n, 0.8 * vel_scale))

    elif part == "chords":
        pat = _resolve_pattern("chords", track.get("pattern"))
        roll = track.get("roll_ms", 0) / 1000
        hits = expand(pat, tm) if pat else [Hit(s.start * bs, (s.end - s.start) * bs, 0, "X", 0) for s in slots]
        for h in hits:
            s = slot_for(h.t)
            notes = voicings.get(id(s), []) if s else []
            v = {"X": 0.95, "x": 0.8, "o": 0.5}.get(h.tok if isinstance(h.tok, str) else "x")
            if v is None:
                raise SpecError(f"chords pattern char {h.tok!r} unknown (x X o . -)")
            dur = h.legato if track.get("sustain") == "legato" else h.dur
            for k, n in enumerate(notes):
                events.append(Event(h.t + k * roll, dur, n, v * vel_scale))

    elif part == "bass":
        pat = _resolve_pattern("bass", track.get("pattern"))
        hits = expand(pat, tm) if pat else [Hit(s.start * bs, (s.end - s.start) * bs, 0, "R", 0) for s in slots]
        for h in hits:
            s = slot_for(h.t)
            if not s or s.chord.rest:
                continue
            c = s.chord
            low_e = (octave + 1) * 12 + 4
            root = low_e + ((c.root - 4) % 12)
            tok = h.tok if isinstance(h.tok, str) else h.tok[0]
            if tok not in "Rr1358 79":
                raise SpecError(f"bass pattern char {tok!r} unknown (R r 1 3 5 7 8 9 . -)")
            if tok in "Rr1" and c.bass is not None:
                n = low_e + ((c.bass - 4) % 12)
            else:
                n = root + c.tone("R" if tok in "Rr1" else tok)
            dur = h.legato if track.get("sustain") == "legato" else h.dur
            events.append(Event(h.t, dur * 0.95, n, (0.55 if tok == "r" else 0.9) * vel_scale))

    elif part == "notes":
        notes = track.get("notes", [])
        rep = track.get("repeat_beats")
        span = rep if rep else tm.bars * tm.bar_beats
        reps = int(math.ceil(tm.bars * tm.bar_beats / span)) if rep else 1
        for r in range(reps):
            for ent in notes:
                np_ = {}
                if isinstance(ent, dict):
                    n, st, du, v = ent.get("n"), ent.get("t", 0), ent.get("d", 1), ent.get("v", 0.8)
                    np_ = dict(ent.get("p", {}))
                    for k in ("lyric", "ph"):
                        if k in ent:
                            np_[k] = ent[k]
                else:
                    n, st, du, *rest = ent
                    v = rest[0] if rest else 0.8
                    np_ = rest[1] if len(rest) > 1 else {}
                if n in (None, "rest", "."):
                    continue
                st = st + r * span
                if st >= tm.bars * tm.bar_beats:
                    continue
                for nn in (n if isinstance(n, list) else str(n).split("+") if isinstance(n, str) else [n]):
                    events.append(Event(st * bs, du * bs, note_to_midi(nn), float(v) * vel_scale, dict(np_)))

    elif part == "drums":
        pats = dict(P.DRUMS.get(track.get("preset", "none"), {})) if isinstance(track.get("preset", "none"), str) else {}
        if track.get("preset") and track["preset"] not in P.DRUMS:
            raise SpecError(f"unknown drum preset {track['preset']!r}; available: {', '.join(P.DRUMS)}")
        pats.update(track.get("patterns", {}))
        voices = track.get("voices", {})
        hat_times = []
        for voice, pat in pats.items():
            if voice not in GM_DRUMS:
                raise SpecError(f"unknown drum voice {voice!r}; available: {', '.join(GM_DRUMS)}")
            for h in expand(pat, tm):
                v = {"X": 1.0, "x": 0.8, "o": 0.4}.get(h.tok)
                if v is None:
                    raise SpecError(f"drum pattern char {h.tok!r} unknown (X x o . -)")
                events.append(Event(h.t, h.dur, voice, v * vel_scale, dict(voices.get(voice, {}))))
                if voice in ("hat", "ohat"):
                    hat_times.append(h.t)
        hat_times.sort()
        for e in events:
            if e.note == "ohat":
                later = [t for t in hat_times if t > e.t + 1e-6]
                e.dur = (later[0] - e.t) if later else 1.0

    # ---- arrangement filter
    allowed = parse_bars(track.get("play_bars"), int(math.ceil(tm.bars)))
    if allowed is not None:
        events = [e for e in events if int(e.t / tm.bar_s + 1e-9) in allowed]

    # ---- humanize
    as_dict = lambda h: h if isinstance(h, dict) else ({} if h is None or h is True else {"timing_ms": 0, "velocity": 0})
    hz = {**as_dict(spec.get("humanize")), **as_dict(track.get("humanize"))}
    tj = hz.get("timing_ms", 5 if part != "drums" else 3) / 1000
    vj = hz.get("velocity", 0.07)
    char = resolve_character(track.get("character", spec.get("character", DEFAULT_CHARACTER)))
    pc = 0.0 if part == "drums" else hz.get("pitch_cents", char["pitch_cents"])
    for e in events:
        if pc:
            e.cents = float(rng.normal(0, pc))
        if tj:
            e.t = max(0.0, e.t + rng.normal(0, tj)) if e.t > 0 else e.t + abs(rng.normal(0, tj))
        if vj:
            e.vel = float(np.clip(e.vel * (1 + rng.normal(0, vj)), 0.05, 1.2))
    return events, info


def _place(buf: np.ndarray, y: np.ndarray, start: int, wrap: bool) -> None:
    y = to_stereo(y)
    L = len(buf)
    if not wrap:
        buf[start:start + len(y)] += y[: max(0, L - start)]
        return
    pos, i = start % L, 0
    while i < len(y):
        k = min(L - pos, len(y) - i)
        buf[pos:pos + k] += y[i:i + k]
        i += k
        pos = 0


def _process(x: np.ndarray, chain: list, sr: int, ctx: FxCtx, loop: bool) -> np.ndarray:
    if not chain:
        return x
    if not loop:
        return apply_chain(x, chain, sr, ctx)
    L = len(x)
    reps = 1 + int(math.ceil(chain_tail(chain, ctx) * sr / L))
    y = apply_chain(np.tile(x, (reps, 1)), chain, sr, ctx)
    return y[-L:]


@dataclass
class RenderResult:
    audio: np.ndarray
    sr: int
    stems: dict
    events: dict
    infos: dict
    timing: Timing
    key: Key | None
    slots: list


def prepare(spec: dict):
    bpm = float(spec.get("bpm", 100))
    ts = str(spec.get("time_signature", "4/4"))
    num, den = (int(x) for x in ts.split("/")) if "/" in ts else (int(ts), 4)
    key = parse_key(spec["key"]) if spec.get("key") else None
    bar_beats = num * 4 / den
    prog = spec.get("progression")
    slots = parse_progression(prog, key, bar_beats, float(spec.get("chord_bars", 1)), spec.get("bars")) if prog else []
    bars = spec.get("bars") or (slots[-1].end / bar_beats if slots else 4)
    tm = Timing(bpm, num, den, float(bars), float(spec.get("swing", 0.0)))
    return tm, key, slots


def render(spec: dict, sr: int | None = None, seed: int | None = None) -> RenderResult:
    sr = int(sr or spec.get("sample_rate", 44100))
    seed = int(seed if seed is not None else spec.get("seed", 1))
    tm, key, slots = prepare(spec)
    loop = bool(spec.get("loop", True))
    a4 = float(spec.get("tuning", 440.0))
    L = int(round(tm.loop_s * sr))
    tracks = spec.get("tracks", [])
    if not tracks:
        raise SpecError("spec has no tracks")
    solo = any(t.get("solo") for t in tracks)
    stems, all_events, infos = {}, {}, {}
    for ti, tr in enumerate(tracks):
        name = tr.get("name") or f"{tr['instrument']}_{ti}"
        if tr.get("mute") or (solo and not tr.get("solo")):
            continue
        rng = np.random.default_rng([seed, ti])
        inst = get_instrument(tr["instrument"])
        events, info = build_events(spec, tr, tm, key, slots, rng)
        all_events[name] = events
        infos[name] = info
        params = dict(tr.get("params", {}))
        notes_rendered = []
        if inst.kind == "voice":
            span = max([e.t + e.dur for e in events] + [tm.loop_s]) + 1.0
            events_v = list(events)
            events = []  # rendered as one continuous line below
            notes_rendered.append((0, inst.fn(events_v, int(span * sr), sr, rng, **params)))
            all_events[name] = events_v
        for e in events:
            p = {**params, **e.params}
            if inst.kind == "drums":
                vp = p.pop("voices", {}).get(e.note, {}) if "voices" in p else {}
                y = inst.fn(e.note, e.dur, e.vel, sr, rng, **{**p, **vp})
            else:
                y = inst.fn(midi_to_freq(e.note + e.cents / 100, a4), e.dur, e.vel, sr, rng, **p)
            notes_rendered.append((int(round(e.t * sr)), y))
        ctx = FxCtx(tm.beat_s, np.random.default_rng([seed, ti, 99]), tm.loop_s if loop else None)
        if loop:
            buf = np.zeros((L, 2))
        else:
            end = max([s + len(y) for s, y in notes_rendered] + [L])
            buf = np.zeros((end + int(chain_tail(tr.get("fx", []), ctx) * sr) + sr // 10, 2))
        for s, y in notes_rendered:
            _place(buf, y, s, loop)
        tchain = (resolve_character(tr["character"])["fx"] if "character" in tr else []) + list(tr.get("fx", []))
        buf = _process(buf, tchain, sr, ctx, loop)
        gl, gr = pan_gains(float(tr.get("pan", 0.0)))
        buf = buf * np.array([gl, gr]) * db(float(tr.get("volume", 0.0)))
        stems[name] = buf

    n = max(len(b) for b in stems.values())
    mix = np.zeros((n, 2))
    for b in stems.values():
        mix[: len(b)] += b
    master = spec.get("master", {})
    mctx = FxCtx(tm.beat_s, np.random.default_rng([seed, 1000]), tm.loop_s if loop else None)
    mchain = resolve_character(spec.get("character", DEFAULT_CHARACTER))["fx"] + list(master.get("fx", []))
    if not loop:
        mix = np.vstack([mix, np.zeros((int(chain_tail(mchain, mctx) * sr), 2))])
    mix = _process(mix, mchain, sr, mctx, loop)
    mix *= db(float(master.get("gain", 0.0)))
    if not loop:
        mix = _trim_tail(mix)
    norm = master.get("normalize", -1.0)
    if norm is not None:
        pk = np.max(np.abs(mix)) + 1e-12
        g = db(norm) / pk
        mix *= g
        stems = {k: v * g for k, v in stems.items()}
    return RenderResult(mix, sr, stems, all_events, infos, tm, key, slots)


def _trim_tail(x: np.ndarray, thresh_db: float = -70) -> np.ndarray:
    a = np.abs(x).max(axis=1)
    above = np.nonzero(a > db(thresh_db) * a.max())[0]
    end = above[-1] + 1 if len(above) else len(x)
    end = min(len(x), end + 2000)
    y = x[:end].copy()
    fade = min(2000, end)
    y[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return y


def describe(spec: dict) -> str:
    """Human-readable summary of what a spec resolves to (chords, voicings, events)."""
    tm, key, slots = prepare(spec)
    lines = [f"{spec.get('name', 'untitled')}: {tm.bpm:g} bpm, {tm.num}/{tm.den}, {tm.bars:g} bars "
             f"= {tm.loop_s:.2f}s" + (f", key {key.describe()}" if key else "")]
    if key:
        lines.append("  scale: " + " ".join(midi_to_name(60 + key.tonic + i, key.flats)[:-1] for i in key.scale))
    flats = key.flats if key else False
    if slots:
        lines.append("  progression:")
        for s in slots:
            bar = s.start / tm.bar_beats + 1
            lines.append(f"    bar {bar:>4g}  {s.chord.symbol:<8} -> {s.chord.name(flats):<8} "
                         f"({' '.join(midi_to_name(60 + p, flats)[:-1] for p in s.chord.pcs)})")
    rng = np.random.default_rng(0)
    for ti, tr in enumerate(spec.get("tracks", [])):
        name = tr.get("name") or f"{tr['instrument']}_{ti}"
        events, info = build_events(spec, tr, tm, key, slots, rng)
        rng_notes = [e.note for e in events if isinstance(e.note, int)]
        span = f"{midi_to_name(min(rng_notes), flats)}..{midi_to_name(max(rng_notes), flats)}" if rng_notes else ""
        lines.append(f"  track {name!r}: {tr['instrument']} / {info['part']}, {len(events)} events {span}")
        lyr = [(e.t, e.params.get("lyric") or e.params.get("ph")) for e in events if e.params.get("lyric") or e.params.get("ph")]
        if lyr:
            bar_s = tm.bar_s
            lines.append("      lyrics: " + " ".join(f"[bar {int(t / bar_s) + 1}] {l}" if i == 0 or int(t / bar_s) != int(lyr[i - 1][0] / bar_s) else l
                                             for i, (t, l) in enumerate(lyr)))
        for start, chord, v in info.get("voicings", [])[:8]:
            lines.append(f"      {chord.name(flats):<8} voiced {' '.join(midi_to_name(n, flats) for n in v)}")
    return "\n".join(lines)
