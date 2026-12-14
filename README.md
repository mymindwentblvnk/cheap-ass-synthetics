# cheap-ass-synthetics

Ask Claude for a sample, get a WAV (and MIDI). No DAW, no sample packs, no plugins — everything is synthesized
from scratch with numpy/scipy: plucked-string guitars and bass, piano, e-piano, pads, strings, synths, a drum kit,
and an effects rack (reverb, delay, chorus, tremolo, amp, lofi tape, compressor, limiter…).

```
> give me an indie guitar loop in the key of E minor with melancholic chords and a slow rhythm
```

Claude turns that into a spec like [`specs/indie_em_melancholy.json`](specs/indie_em_melancholy.json) and renders it:

```sh
uv run synth check  specs/indie_em_melancholy.json   # see resolved chords & voicings
uv run synth render specs/indie_em_melancholy.json --midi --stems --play
```

Output lands in `out/`: a seamless 24-bit loop, a MIDI file you can drag into a DAW, and optional per-track stems.

See [`docs/SPEC.md`](docs/SPEC.md) for the spec format and `uv run synth info` for instruments, effects and presets.
