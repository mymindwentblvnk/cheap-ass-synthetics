# Spec reference

A spec is one JSON file describing a loop (or one-shot). `uv run synth render specs/x.json` renders it.

## Top level

| key | default | meaning |
|---|---|---|
| `name` | file name | output name → `out/<name>.wav` |
| `bpm` | 100 | quarter-note tempo |
| `key` | – | `"E minor"`, `"F# dorian"`, `"Bb major"`, `"Am"`. Needed for roman numerals. Scales: major, minor, harmonic_minor, melodic_minor, dorian, phrygian, lydian, mixolydian, locrian, major_pentatonic, minor_pentatonic, blues |
| `time_signature` | `"4/4"` | also `"3/4"`, `"6/8"`, `"12/8"`, `"5/4"`… |
| `bars` | length of progression | loop length; the progression cycles to fill it |
| `progression` | – | list or string: `["Em7","Cmaj7","G6","D/F#"]` or `"i VI III VII"`. `"chord:2"` = 2 bars, `"chord:0.5"` = half a bar. `"N.C."` = rest |
| `chord_bars` | 1 | default bars per chord |
| `swing` | 0 | 0 = straight, 1 = full triplet shuffle (applies to off 16ths/8ths) |
| `seed` | 1 | randomness (pluck noise, humanize). Change for a different "take" |
| `loop` | true | true = seamless loop (tails wrap to start, exact length). false = one-shot with natural tail |
| `character` | `"warm"` | analog imperfection preset applied to the whole mix (before `master.fx`): `clean` (none), `warm` (±3 cent drift, light tape), `dirty` (±5 c, saturation, hiss, hum, dropouts), `broken` (±16 c warped cassette, heavy grit). Or a dict: `{"preset":"dirty","pitch_cents":3,"fx":[...]}`. A track can also set `character` to add it to that track only |
| `humanize` | `{"timing_ms":5,"velocity":0.07}` | global; override per track. `pitch_cents` = random per-note detune (std, cents; default from `character`). `0` = robotic |
| `tuning` | 440 | A4 Hz |
| `sample_rate` | 44100 | |
| `tracks` | – | list of tracks (below) |
| `master` | – | `{"fx":[...], "gain":0, "normalize":-1.0}` (normalize = peak dBFS, `null` to skip) |

## Chords

- Symbols: root `C D# Eb…` + quality + optional `/bass`. Qualities: `"" m dim aug 5 sus2 sus4 6 m6 69 7 maj7 m7 mmaj7 m7b5 dim7 7sus4 add9 madd9 add11 9 maj9 m9 11 m11 13 maj13 m13 maj7#11 7b9 7#9`.
- Roman numerals (need `key`): case sets quality (`i` minor, `I` major) + suffix (`iv7`→m7, `V7`→dominant, `IVmaj7`, `ii°`, `viiø`, `Isus4`, `vi9`). Plain numerals follow the key's scale (in E minor: `VI`=C, `VII`=D). `b`/`#` numerals are relative to the tonic's **major** scale (`bVII`, `bVI`, `bIII`, `bII`). Slash bass: `i/v`, `I/3`, `IV/A`.
- Run `uv run synth check spec.json` to see every chord resolved to notes and voicings.

## Tracks

```json
{"name": "gtr", "instrument": "guitar_clean", "part": "arpeggio", "pattern": "indie",
 "octave": 2, "voicing": "guitar", "params": {"brightness": 0.5},
 "volume": -3, "pan": -0.3, "fx": [{"type": "reverb", "mix": 0.3}],
 "play_bars": "1-8", "velocity": 1.0, "humanize": {"timing_ms": 8}, "mute": false, "solo": false}
```

| key | meaning |
|---|---|
| `instrument` | see `uv run synth info instruments` |
| `part` | `strum`, `arpeggio`, `chords`, `bass`, `notes`, `drums` |
| `pattern` | preset name or pattern string (grammar below) |
| `octave` | register; defaults per instrument (guitar 2 → low E string, bass 1, keys 4) |
| `voicing` | `guitar` (6-string open shapes), `close` (voice-led), `spread` (bass + voice-led upper), `shell` (1-3-7), `power` (1-5-8), `root` |
| `drone` | extra notes added to every voicing, e.g. `["B3","E4"]` (open-string indie shimmer) |
| `max_voices`, `top` | limit voicing size / highest note (`"E5"`) |
| `sustain` | `ring` (until chord change), `legato` (until next hit), `pattern` (honor `-` holds) |
| `strum_ms`, `up_strings` | strum speed per string (14), strings hit on upstrokes (4) |
| `roll_ms` | chords part: arpeggiate the block chord by N ms per note |
| `params` | instrument parameters (see `synth info instruments`) |
| `volume` / `pan` | dB / -1..1 |
| `fx` | effect chain, applied in order |
| `play_bars` | arrangement: `"5-8"`, `[1,2,7]`, `["1-4", 8]` (1-based) |
| `velocity` | multiplier for all hits |

### Pattern grammar

Patterns are strings on a step grid. Spaces and `|` are ignored. A pattern whose length is a multiple of the bar's 16th-steps (16 in 4/4, 12 in 3/4 or 6/8) spans that many bars (so 32 chars = 2-bar pattern). Any other length divides ONE bar evenly (`"x.x."` = quarter notes; 12 chars in 4/4 = 8th-note triplets; 6 chars in 4/4 = quarter triplets).

`.` rest · `-` hold previous hit one more step

| part | hit characters |
|---|---|
| strum | `D` down, `U` up, `d`/`u` soft, `x` muted chuck, `m` palm-muted down |
| arpeggio | digits `0-9` = voicing note index from lowest (wraps up an octave past the top), `(04)` = several at once, `x` = all |
| chords | `X` accent, `x` normal, `o` soft. Omit `pattern` → each chord held for its full length |
| bass | `R`/`1` root (uses slash bass), `r` soft root, `3 5 7 9` chord tones, `8` octave. Omit → whole notes |
| drums | `X` accent, `x`, `o` ghost |

### notes part (melodies, riffs, one-shots)

```json
{"instrument": "bell", "part": "notes", "repeat_beats": 8,
 "notes": [["E5", 0, 1], ["G5", 1, 0.5, 0.6], ["B5+E6", 2, 2], {"n": "D5", "t": 4, "d": 4, "v": 0.7}]}
```
`[note, start_beat, dur_beats, velocity?, params?]` or dict with `"p": {...}` for per-note instrument params (e.g. `{"bend": 12, "vibrato": 0.5}` on `fm`); beats are quarter notes from loop start. `"A4+C5"` = dyad. `repeat_beats` repeats the phrase through the loop.

### vocals (`voice` instrument)

From-scratch formant singer. Use a `notes` part; each note carries `"lyric"` (looked up in the built-in
dictionary, `synth/voice.py: WORDS`) and/or `"ph"` phonemes (ARPAbet-like, one syllable per note):
vowels `AA AE AH AO EH ER IH IY UH UW AX`, diphthongs `AY EY OW AW OY`, consonants `M N NG L R W Y S Z SH ZH F V TH DH HH P B T D K G CH JH`.

```json
{"instrument": "voice", "part": "notes", "params": {"voice": "female", "vibrato": 0.4, "brightness": 0.8},
 "notes": [{"n": "B4", "t": 0, "d": 2, "lyric": "Hen", "ph": "HH EH N"}, {"n": "G4", "t": 2, "d": 3, "lyric": "go"}]}
```
Voice types: `female`, `male`, `child`, `robot`. The line renders continuously (glides, vibrato on held vowels, consonants sung slightly ahead of the beat). Long notes (≥1.5 beats) sound best; keep it syllabic.

### drums part

```json
{"instrument": "drums", "part": "drums", "preset": "indie",
 "patterns": {"ohat": "......x.......x.", "kick": "x.........x....."},
 "voices": {"kick": {"tune": -2, "decay": 1.3}, "snare": {"tone": 0.7}}}
```
`patterns` override/extend the preset. Voices: kick, kick808, snare, clap, rim, hat, ohat, shaker, tom_lo, tom_mid, tom_hi, crash, ride, cowbell. Per-voice params: `tune` (semitones), `decay` (multiplier), `tone` (snare: 0 body … 1 noise). Kit: `"params": {"kit": "909"}` swaps kick/snare/clap/hats for punchy 909-style house versions (default `"synth"`).

## Effects

`{"type": "<name>", ...params}`. Time params accept seconds or note values `"1/8"`, `"1/8d"` (dotted), `"1/4t"` (triplet), `"3/16"`.

Organic/dirt: `wobble` (random pitch drift, cents), `tape` (wow/flutter, asymmetric saturation, head bump, hiss, dropouts), `saturate` (tube warmth), `noisefloor` (hiss + mains hum), `lofi` (bit/rate crush + crackle). All modulation is random but repeats exactly per loop, so loops stay seamless.

reverb, delay, chorus, tremolo, eq, lowpass, highpass, autofilter, drive, amp, lofi, compressor, pump, width, gain, limiter — see `uv run synth info fx` for params.

## CLI

```
uv run synth check  specs/x.json                 # resolve chords/voicings/events, no audio
uv run synth render specs/x.json [--midi] [--stems] [--repeat 2] [--play] [--seed N] [-o path] [--bits 16]
uv run synth analyze out/x.wav                    # levels, spectrum balance, pitch classes, loop seam
uv run synth play out/x.wav
uv run synth info [instruments|fx|patterns|theory]
```
