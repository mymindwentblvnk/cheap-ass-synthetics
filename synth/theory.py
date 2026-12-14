"""Music theory: notes, keys, scales, chord parsing (symbols + roman numerals), voicings."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

NOTE_OFFSETS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

SCALES: dict[str, list[int]] = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
    "melodic_minor": [0, 2, 3, 5, 7, 9, 11],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "lydian": [0, 2, 4, 6, 7, 9, 11],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "locrian": [0, 1, 3, 5, 6, 8, 10],
    "major_pentatonic": [0, 2, 4, 7, 9],
    "minor_pentatonic": [0, 3, 5, 7, 10],
    "blues": [0, 3, 5, 6, 7, 10],
}
SCALE_ALIASES = {
    "": "major", "maj": "major", "ionian": "major",
    "m": "minor", "min": "minor", "aeolian": "minor", "natural_minor": "minor",
    "pentatonic": "major_pentatonic", "minor_pent": "minor_pentatonic", "major_pent": "major_pentatonic",
}
# Parent 7-note scale used for roman numerals when the key scale isn't heptatonic.
PARENT_SCALE = {"major_pentatonic": "major", "minor_pentatonic": "minor", "blues": "minor"}

CHORD_QUALITIES: dict[str, list[int]] = {
    "": [0, 4, 7], "maj": [0, 4, 7], "M": [0, 4, 7],
    "m": [0, 3, 7], "min": [0, 3, 7], "-": [0, 3, 7],
    "dim": [0, 3, 6], "°": [0, 3, 6], "aug": [0, 4, 8], "+": [0, 4, 8],
    "5": [0, 7], "sus2": [0, 2, 7], "sus4": [0, 5, 7], "sus": [0, 5, 7],
    "6": [0, 4, 7, 9], "m6": [0, 3, 7, 9], "69": [0, 4, 7, 9, 14], "m69": [0, 3, 7, 9, 14],
    "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11], "M7": [0, 4, 7, 11],
    "m7": [0, 3, 7, 10], "min7": [0, 3, 7, 10], "-7": [0, 3, 7, 10],
    "mmaj7": [0, 3, 7, 11], "m7b5": [0, 3, 6, 10], "ø": [0, 3, 6, 10], "ø7": [0, 3, 6, 10],
    "dim7": [0, 3, 6, 9], "°7": [0, 3, 6, 9], "7sus4": [0, 5, 7, 10], "7sus2": [0, 2, 7, 10],
    "add9": [0, 4, 7, 14], "madd9": [0, 3, 7, 14], "add11": [0, 4, 7, 17], "madd11": [0, 3, 7, 17],
    "9": [0, 4, 7, 10, 14], "maj9": [0, 4, 7, 11, 14], "m9": [0, 3, 7, 10, 14],
    "11": [0, 4, 7, 10, 14, 17], "m11": [0, 3, 7, 10, 14, 17], "maj11": [0, 4, 7, 11, 14, 17],
    "13": [0, 4, 7, 10, 14, 21], "maj13": [0, 4, 7, 11, 14, 21], "m13": [0, 3, 7, 10, 14, 21],
    "maj7#11": [0, 4, 7, 11, 18], "7b9": [0, 4, 7, 10, 13], "7#9": [0, 4, 7, 10, 15],
}


def pc_of(name: str) -> int:
    """Pitch class (0-11) of a note name without octave, e.g. 'F#' -> 6."""
    m = re.fullmatch(r"([A-Ga-g])([#b♯♭]*)", name.strip())
    if not m:
        raise ValueError(f"Bad note name: {name!r}")
    acc = m.group(2)
    return (NOTE_OFFSETS[m.group(1).upper()] + acc.count("#") + acc.count("♯")
            - acc.count("b") - acc.count("♭")) % 12


def note_to_midi(note: str | int | float) -> int:
    """'E2' -> 40, 'C#4' -> 61, 'Bb3' -> 58. Ints pass through."""
    if isinstance(note, (int, float)):
        return int(note)
    m = re.fullmatch(r"([A-Ga-g])([#b♯♭]*)(-?\d+)", note.strip())
    if not m:
        raise ValueError(f"Bad note {note!r}; expected something like 'E4', 'F#2', 'Bb3' or a MIDI number")
    acc = m.group(2)
    pc = NOTE_OFFSETS[m.group(1).upper()] + acc.count("#") + acc.count("♯") - acc.count("b") - acc.count("♭")
    return (int(m.group(3)) + 1) * 12 + pc


def midi_to_freq(m: float, a4: float = 440.0) -> float:
    return a4 * 2.0 ** ((m - 69) / 12.0)


def midi_to_name(m: int, flats: bool = False) -> str:
    names = FLAT_NAMES if flats else SHARP_NAMES
    return f"{names[m % 12]}{m // 12 - 1}"


@dataclass
class Key:
    tonic: int  # pitch class
    mode: str

    @property
    def scale(self) -> list[int]:
        return SCALES[self.mode]

    @property
    def heptatonic(self) -> list[int]:
        s = SCALES[self.mode]
        return s if len(s) == 7 else SCALES[PARENT_SCALE.get(self.mode, "major")]

    @property
    def flats(self) -> bool:
        pcs = {(self.tonic + i) % 12 for i in self.heptatonic}
        rel = next((m for m in range(12) if {(m + i) % 12 for i in SCALES["major"]} == pcs), None)
        if rel is None:  # non-diatonic (harmonic/melodic minor): use parallel minor/major
            rel = (self.tonic + 3) % 12 if 3 in self.heptatonic else self.tonic
        return rel in (5, 10, 3, 8, 1, 6)

    def pcs(self) -> set[int]:
        return {(self.tonic + i) % 12 for i in self.scale}

    def degree_pc(self, degree: int, accidental: int = 0) -> int:
        sc = self.heptatonic
        return (self.tonic + sc[(degree - 1) % 7] + accidental) % 12

    def describe(self) -> str:
        names = FLAT_NAMES if self.flats else SHARP_NAMES
        return f"{names[self.tonic]} {self.mode}"


def parse_key(s: str) -> Key:
    m = re.fullmatch(r"\s*([A-Ga-g])([#b♯♭]?)\s*(.*?)\s*", s)
    if not m:
        raise ValueError(f"Bad key {s!r}; try 'E minor', 'C major', 'F# dorian', 'Bbm'")
    tonic = pc_of(m.group(1) + m.group(2))
    rest = m.group(3).lower().replace(" ", "_").replace("-", "_")
    mode = SCALE_ALIASES.get(rest, rest)
    if mode not in SCALES:
        raise ValueError(f"Unknown scale/mode {m.group(3)!r}. Known: {', '.join(SCALES)}")
    return Key(tonic, mode)


@dataclass
class Chord:
    root: int  # pitch class
    intervals: list[int]
    bass: int | None = None  # pitch class of slash bass
    symbol: str = ""
    rest: bool = False

    @property
    def pcs(self) -> list[int]:
        return [(self.root + i) % 12 for i in self.intervals]

    def name(self, flats: bool = False) -> str:
        if self.rest:
            return "N.C."
        names = FLAT_NAMES if flats else SHARP_NAMES
        q = next((k for k, v in CHORD_QUALITIES.items() if v == self.intervals and k not in ("maj", "M", "min", "-", "°", "sus", "M7", "min7", "-7", "ø", "ø7", "°7")), "?")
        s = names[self.root] + q
        if self.bass is not None and self.bass != self.root:
            s += "/" + names[self.bass]
        return s

    def tone(self, which: str) -> int:
        """Semitone offset above root for a chord-relative degree: '1','3','5','7','8'."""
        iv = set(i % 12 for i in self.intervals)
        if which in ("1", "R", "r"):
            return 0
        if which == "8":
            return 12
        if which == "3":
            for c in (4, 3, 5, 2):
                if c in iv:
                    return c
            return 4
        if which == "5":
            for c in (7, 6, 8):
                if c in iv:
                    return c
            return 7
        if which == "7":
            for c in (10, 11, 9):
                if c in iv:
                    return c
            return 10
        if which == "9":
            return 14
        raise ValueError(f"Unknown chord degree {which!r}")


_ROMAN = r"(VII|VI|V|IV|III|II|I|vii|vi|v|iv|iii|ii|i)"
_ROMAN_VAL = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7}


def parse_chord(sym: str, key: Key | None = None) -> Chord:
    s = sym.strip()
    if s.lower() in ("n.c.", "nc", "rest", "x", "%"):
        return Chord(0, [], symbol=s, rest=True)
    # roman numeral
    m = re.fullmatch(r"([b#♭♯]?)" + _ROMAN + r"(.*?)(?:/(.+))?", s)
    if m and key is not None:
        acc = {"b": -1, "♭": -1, "#": 1, "♯": 1}.get(m.group(1), 0)
        numeral = m.group(2)
        suffix = m.group(3)
        deg = _ROMAN_VAL[numeral.lower()]
        # plain numerals follow the key's scale; b/# numerals are relative to the tonic's MAJOR scale (bVI, bVII, bIII)
        root = key.degree_pc(deg) if acc == 0 else (key.tonic + SCALES["major"][deg - 1] + acc) % 12
        lower = numeral.islower()
        if suffix.startswith(("°", "dim", "o")) and not suffix.startswith("omit"):
            q = "dim7" if suffix.rstrip().endswith("7") else "dim"
        elif suffix.startswith(("ø",)) or suffix == "m7b5":
            q = "m7b5"
        elif suffix.startswith(("+", "aug")):
            q = "aug"
        elif suffix in ("5",) or suffix.startswith("sus"):
            q = suffix
        elif lower:
            q = suffix if (suffix.startswith("m") and not suffix.startswith("maj")) else "m" + suffix
        else:
            q = suffix
        if q not in CHORD_QUALITIES:
            raise ValueError(f"Unknown chord quality in {sym!r} (resolved to {q!r})")
        bass = None
        if m.group(4):
            b = m.group(4)
            mb = re.fullmatch(r"([b#]?)" + _ROMAN, b)
            if mb:
                bass = key.degree_pc(_ROMAN_VAL[mb.group(2).lower()], {"b": -1, "#": 1}.get(mb.group(1), 0))
            elif re.fullmatch(r"[1-7]", b):
                bass = key.degree_pc(int(b))
            else:
                bass = pc_of(b)
        return Chord(root, list(CHORD_QUALITIES[q]), bass, symbol=s)
    m = re.fullmatch(r"([A-G][#b♯♭]?)(.*?)(?:/([A-G][#b♯♭]?))?", s)
    if not m:
        raise ValueError(f"Can't parse chord {sym!r}. Use symbols (Em7, Cmaj7, G/B, Dsus4) or roman numerals (i, VI, bVII, iv7)")
    q = m.group(2)
    if q not in CHORD_QUALITIES:
        raise ValueError(f"Unknown chord quality {q!r} in {sym!r}. Known: {', '.join(k for k in CHORD_QUALITIES if k)}")
    bass = pc_of(m.group(3)) if m.group(3) else None
    return Chord(pc_of(m.group(1)), list(CHORD_QUALITIES[q]), bass, symbol=s)


# ---------------------------------------------------------------- voicings

def _close_candidates(chord: Chord, center: int, rootless: bool = False) -> list[list[int]]:
    pcs = sorted(set(i % 12 for i in chord.intervals), key=lambda i: i)
    if rootless and len(pcs) >= 4:
        pcs = [i for i in pcs if i != 0]  # bass has the root
        if len(pcs) > 4 and 7 in pcs:
            pcs.remove(7)  # drop the 5th from big chords
    tones = [(chord.root + i) % 12 for i in pcs]
    cands = []
    for rot in range(len(tones)):
        order = tones[rot:] + tones[:rot]
        for base_oct in range(center // 12 - 2, center // 12 + 2):
            notes = []
            cur = base_oct * 12 + order[0]
            notes.append(cur)
            for pc in order[1:]:
                nxt = cur + ((pc - cur) % 12 or 12)
                notes.append(nxt)
                cur = nxt
            if abs(sum(notes) / len(notes) - center) <= 9:
                cands.append(notes)
    return cands


def _vl_cost(a: list[int], b: list[int]) -> float:
    if len(a) == len(b):
        return sum(abs(x - y) for x, y in zip(sorted(a), sorted(b)))
    return abs(sum(a) / len(a) - sum(b) / len(b)) * 2


def voice_chord(chord: Chord, style: str, octave: int, prev: list[int] | None = None,
                drone: list[int] | None = None, max_voices: int | None = None,
                top: int | None = None) -> list[int]:
    """Return sorted MIDI notes for a chord.

    styles:
      guitar  - open-position-ish 6-string strum voicing, bass note on low strings
      close   - tight voicing around the octave, voice-led from previous chord
      spread  - bass root + voice-led close voicing an octave+ above (piano/pad)
      shell   - root, 3rd, 7th (jazzy, sparse)
      power   - root, 5th, octave
      root    - single root note
    """
    if chord.rest:
        return []
    base_pc = chord.bass if chord.bass is not None else chord.root
    pcs = set(chord.pcs)
    low_e = (octave + 1) * 12 + 4  # E of the given octave
    bass = low_e + ((base_pc - 4) % 12)
    if style == "root":
        notes = [bass]
    elif style == "power":
        r = low_e + ((chord.root - 4) % 12)
        notes = [r, r + 7, r + 12]
    elif style == "guitar":
        top = top or low_e + 36
        notes = [bass]
        cand = bass + 1
        while len(notes) < (max_voices or 6) and cand <= top:
            gap = cand - notes[-1]
            need = 5 if len(notes) < 3 else 3
            if cand % 12 in pcs and gap >= need:
                notes.append(cand)
            cand += 1
        missing = [pc for pc in pcs if pc not in {n % 12 for n in notes}]
        # swap duplicated tones (from the top) for missing chord tones (3rd/7th/ext matter most)
        for pc in missing:
            counts = {}
            for n in notes:
                counts[n % 12] = counts.get(n % 12, 0) + 1
            for i in range(len(notes) - 1, 0, -1):
                if counts[notes[i] % 12] > 1:
                    lo = notes[i - 1] + 1
                    hi = notes[i + 1] - 1 if i + 1 < len(notes) else notes[i] + 6
                    opts = [c for c in range(lo, hi + 1) if c % 12 == pc]
                    if opts:
                        counts[notes[i] % 12] -= 1
                        notes[i] = opts[0]
                        break
    elif style == "shell":
        r = low_e + ((chord.root - 4) % 12)
        notes = [r, r + 12 + chord.tone("3"), r + 12 + chord.tone("7")]
        if chord.bass is not None:
            notes[0] = bass
    elif style in ("close", "spread"):
        center = (octave + 1) * 12 + 5
        cands = _close_candidates(chord, center, rootless=(style == "spread"))
        if prev:
            upper_prev = prev[1:] if style == "spread" and len(prev) > 1 else prev
            best = min(cands, key=lambda c: (_vl_cost(c, upper_prev) + 0.3 * abs(sum(c) / len(c) - center)))
        else:
            best = min(cands, key=lambda c: abs(sum(c) / len(c) - center))
        notes = list(best)
        if style == "spread":
            b = bass - 12
            while b > min(notes) - 3:
                b -= 12
            notes = [b] + notes
    else:
        raise ValueError(f"Unknown voicing {style!r}; use guitar, close, spread, shell, power, root")
    if drone:
        notes = notes + [d for d in drone if d not in notes]
    notes = sorted(set(notes))
    if max_voices and style != "guitar":
        notes = notes[:max_voices]
    return notes


# ---------------------------------------------------------------- progressions

@dataclass
class ChordSlot:
    start: float  # in quarter-note beats
    end: float
    chord: Chord


def parse_progression(prog, key: Key, bar_beats: float, chord_bars: float, total_bars: float | None) -> list[ChordSlot]:
    if isinstance(prog, str):
        prog = [p for p in re.split(r"[\s|,]+", prog) if p]
    items: list[tuple[Chord, float]] = []
    for it in prog:
        if isinstance(it, dict):
            c = parse_chord(it["chord"], key)
            bars = it.get("bars", it.get("beats", chord_bars * bar_beats) / bar_beats if "beats" in it else chord_bars)
        else:
            sym, _, length = str(it).partition(":")
            c = parse_chord(sym, key)
            bars = float(length) if length else chord_bars
        items.append((c, float(bars)))
    if not items:
        return []
    slots = []
    t = 0.0
    end = total_bars * bar_beats if total_bars else sum(b for _, b in items) * bar_beats
    i = 0
    while t < end - 1e-9:
        c, bars = items[i % len(items)]
        dur = min(bars * bar_beats, end - t)
        slots.append(ChordSlot(t, t + dur, c))
        t += dur
        i += 1
    return slots


def chord_at(slots: list[ChordSlot], beat: float) -> ChordSlot | None:
    for s in slots:
        if s.start - 1e-6 <= beat < s.end - 1e-6:
            return s
    return slots[-1] if slots else None
