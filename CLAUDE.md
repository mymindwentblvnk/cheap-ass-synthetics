# cheap-ass-synthetics

Procedural sample/loop generator that Claude drives. The user asks for a sound in plain language
("indie guitar loop in E minor, melancholic, slow"); Claude writes a JSON spec in `specs/`, renders it
to `out/` (WAV + optional MIDI/stems) and verifies it with the analyzer.

- **For any sample request, follow `.claude/skills/make-sample/SKILL.md`** (workflow + description→music translation guide).
- Spec format: `docs/SPEC.md`. Examples: `specs/*.json`.
- Run everything via `uv run synth ...` (Python 3.12+, numpy, scipy; no other audio deps).
- `generated/` holds promoted keeper loops (`generated/<name>/{<name>.wav,<name>.mid,spec.json}`), committed. Only promote via `uv run synth promote <name>` after the user says yes — always ask after delivering a loop.
- `out/` is gitignored; specs are the source of truth — keep one spec per variation so results are reproducible.

## Code map (`synth/`)
- `theory.py` — keys/scales, chord symbols + roman numerals, voicings (guitar/close/spread/shell/power/root).
- `instruments.py` — note renderers registered with `@instrument` (Karplus-Strong guitars/bass, additive piano, FM epiano, saw pads, plucks, drums).
- `effects.py` — fx registered with `@effect`; every fx returns the same shape it receives. Tempo-synced times via `to_seconds`, LFO rates via `ctx.hz` (snapped to the loop length so loops stay seamless).
- `character.py` — organic imperfection: `wobble`, `tape`, `saturate`, `noisefloor` fx + `character` presets (clean/warm/dirty/broken; default warm). Random modulation is built periodic over the loop length.
- `m1.py` — Korg M1-flavoured voices (`m1_organ`, `m1_piano`, `m1_pad`).
- `patterns.py` — named rhythm presets.
- `engine.py` — spec → events (`build_events`) → per-track buffers → fx → mix. Loop mode renders cyclically (tails wrap, fx processed on tiled copies).
- `audio_io.py` — WAV IO + `analyze()` (levels, spectral balance, pitch classes, loop seam).
- `cli.py` — `render | check | analyze | play | info`.

Adding an instrument or effect = one decorated function; it then shows up in `synth info` automatically.
