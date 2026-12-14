---
name: make-sample
description: Generate a music sample/loop (WAV + MIDI) from a plain-language request like "an indie guitar loop in E minor, melancholic, slow". Use whenever the user asks for a sample, loop, beat, riff, chord progression, pad, one-shot or sound in this repo.
---

# Making a sample

You can't hear the output, so you work like a producer reading meters: design deliberately with theory, then verify with `check` and `analyze`.

## Workflow

1. **Interpret the request** into concrete musical decisions (write them down briefly for the user):
   key/mode, tempo, time signature, length in bars, progression, instrumentation, rhythm feel, space/texture.
   Fill unspecified details with genre-appropriate choices (table below) — don't ask unless the request is truly ambiguous.
   **Scope rule: render only what was asked for.** "An indie guitar loop" = guitar track(s) only; "a 90s house organ" = the organ only.
   No drums unless the user asks for drums/beat/groove/rhythm section; no bass, pads or other supporting layers unless asked.
   "Slow rhythm" describes how the requested part is played, not a request for drums. Effects on the requested part
   (reverb, chorus, amp…) are fine. The genre recipes below list what a *full* arrangement could use — offer extra
   layers as a follow-up variation instead of adding them.
2. **Write the spec** to `specs/<snake_case_name>.json`. Reference: `docs/SPEC.md`. Use `specs/indie_em_melancholy.json` as a template. Run `uv run synth info` if you need instrument params / presets.
3. **Check theory**: `uv run synth check specs/<name>.json` — confirm every chord resolved to the intended notes, voicings are in sensible registers (guitar E2..E5, bass E1..G2, pads C3..C6) and event counts make sense.
4. **Render**: `uv run synth render specs/<name>.json --midi` (add `--stems` if the user wants separate tracks).
5. **Verify** with the printed analysis and fix problems before presenting:
   - `peak_dbfs` ≈ -1, `clipped_samples` 0. `rms_dbfs` around -16..-11 for loops (-20 fine for ambient). Too quiet → raise limiter `input`.
   - `band_energy_pct`: bass 60-250 heavy (>40%) = muddy → lower bass volume / highpass others; `high 4k-10k` < 1% = dull → raise brightness / shelf; sub >25% = boomy.
   - `dominant_pitch_classes` should be mostly chord/scale tones of the key.
   - `rms_by_eighth_db` should be steady for a loop (unless arrangement via `play_bars` intends otherwise); a hole means a track is muted/misconfigured.
   - `loop_seam_ratio` < ~2 means the loop point is click-free.
   - `stereo_correlation` 0.3-0.9 is healthy; ~1.0 = mono (pan things / add chorus or reverb); < 0.2 = phasey.
6. **Report**: file paths (`out/<name>.wav`, `.mid`), the musical choices (key, bpm, progression with chord names, what each track does), and offer 2-3 concrete variations ("brighter", "add drums from bar 5", "double-time"). Offer `uv run synth play out/<name>.wav` or play it with `--play` if asked.

7. **Ask whether to promote.** After delivering a loop, always ask the user if they want to promote it to `generated/`
   (the curated keeper folder, committed to git; `out/` is scratch and ignored). On yes:
   `uv run synth promote <name>` — finished loop only (wav + mid + spec), **no stems** (they're reproducible from the spec);
   don't ask about stems. Then offer to commit it. Never promote without asking.

Iterate on feedback by editing the spec (keep a new file per variation: `<name>_v2.json`) so earlier versions stay reproducible. Changing `seed` gives a different "performance" of the same part.

## Translating descriptions

**Mood → harmony**
- Melancholic / sad: natural minor; i–VI–III–VII, i–iv–VI–V, Imaj7–iii7 in major; add 7ths/9ths (Em7, Cmaj7, G6, Am7); end phrases on a suspended or V chord (Bsus4→B7) for longing.
- Bittersweet / nostalgic: major with borrowed iv or bVI (I–V–vi–IV, I–iv, IV–iv–I), maj7 chords.
- Dreamy / floaty: lydian or major with maj7/add9/sus2; slow pads, long reverb (decay 4-6), chorus, drones.
- Dark / tense: phrygian (bII), harmonic minor (V7 in minor), dim chords, low register, sparse.
- Hopeful / uplifting: major, I–V–vi–IV, IV–I–V, rising top line, brighter tone.
- Bluesy / soulful: dominant 7ths, minor pentatonic/blues melodies, shuffle swing 0.5-0.7.
- Jazzy / lofi: ii7–V7–Imaj7, m9/maj9/13 chords, `shell`/`spread` voicings, epiano, swing 0.3-0.5, `lofi` master.

**Tempo words**: slow 60-80, laid-back 80-95, mid 95-115, driving 115-135, fast 140+. Half-time feel = normal tempo with `half_time` drums.

**Genre recipes** (sound-design starting points; only use the layers the user asked for)
- Indie / jangle guitar: `guitar_clean` arpeggio (`indie`, `melancholy`, `travis`, custom) with `sustain: ring` + `guitar_electric` strum with chorus/delay/reverb; `drone: ["B3","E4"]` in E keys for open-string shimmer; drums `indie`/`motorik` or none; bass_finger.
- Lofi hip hop: epiano or piano `chords` with 7ths/9ths, `boom_bap`/`lofi` drums, swing 0.4, bass_finger or sub, master `lofi` (wow 0.4, crackle 0.3, tone 5000), 70-90 bpm.
- Synthwave: pad + bass_synth `root8`, pluck arps, `four_floor`/`rock`, chorus + big reverb, 85-110 bpm, minor keys.
- Ambient: pad/strings sustained (no pattern), bell `notes` sparse, reverb decay 5-8 mix 0.5, `autofilter`, no drums, 60-80 bpm, 8-16 bars.
- Trap / modern: `trap` drums, sub or kick808 bass following roots, pluck/bell melody, 130-150 bpm (half-time feel).
- House: `four_floor`, `pump` on pads/chords (rate 1/4), stabs pattern, 120-126 bpm.
- 90s house / Korg M1 sounds ("that 90s organ", "M1 piano", "Universe pad"): 118-126 bpm, minor vamps (i7–iv9, i7–bVII, i–VI–VII).
  - Bass organ: `m1_organ`, part `bass`, octave 2, syncopated pattern (`house`, `house_organ`, or custom like `R..R..8.R..R.r8.`); tweak `perc` (bark), `sustain`, `click`. Give it a light compressor; keep it loud: it IS the bassline.
  - House piano: `m1_piano`, part `chords`, `spread` voicing, `piano_house` (3-3-2) or `house_stab`, 7th/9th chords, chorus + short reverb.
  - Pad: `m1_pad` sustained (no pattern) quiet under everything, `pump` 1/4, wide.
  - Drums: preset `house`/`deep_house`/`garage` with `"params": {"kit": "909"}`. The 909 kick is heavy: start the drum track around -9 dB and check `sub <60` stays under ~35%.
- Alien / sci-fi: `fm` with inharmonic `ratio` (1.41, 3.5, 7.13) and per-note `bend` swoops / `vibrato` (theremin = `index: 0` + vibrato) via `notes` part `"p"` params; `ringmod` (clangy sidebands, `sweep` for movement); `wobble` 10-20 cents on pads; long reverb + dotted delays. Ringmod adds out-of-key partials on purpose.
- Jungle / DnB (160-175 bpm): leave space for breaks and sub — master `highpass` ~100 Hz on melodic layers; syncopated 2-bar arps (32-step patterns); phrases in 4/8-bar spans; dotted-8th/3-16 delays.
- Vocals / singing: `voice` instrument (own formant synth, vintage computer-singer timbre — say so). Write lyrics one syllable per note with `ph` phonemes for anything not in the dictionary; melody on chord tones, long held vowels, phrase per 4 bars with breath gaps. Keep `brightness` ~0.8 and check `mid 1k-4k` ≥ 15% (intelligibility). If the user names a loop to sing over, match its key/bpm/bars/progression and offer a preview mix with it.
- Acoustic / classical / old piano: use `old_piano` (not `piano`): `age` 0 concert grand … 0.75 neglected basement … 1 wreck; hold notes like a sustain pedal; give it a room (`reverb` decay 0.8-1.5, damping 0.8) and light `tape` (drive ≤0.1). Don't bitcrush or heavily saturate it, or it stops sounding like a piano. 90s hip hop "grimey" piano = minor/phrygian octaves with b2/tritone clashes + low left-hand octave.
- Folk / acoustic: `guitar_clean` strum `pop`/`ballad`, maybe `waltz` in 3/4, light reverb.
- Rock: `guitar_electric` + `amp` fx (gain 0.5-0.8), `power` voicing, strum `driving`/`eighths` or `palm8`, `rock` drums.

**Rhythm words** (apply to the requested part itself): "slow rhythm" → few hits per bar (whole/half strums, sparse arps like `melancholy`/`sparse`). "driving" → 8ths/16ths. "syncopated" → hits on off-16ths. "shuffle/swing" → `swing` 0.4-0.7.

**Organic / dirt** (user preference: sounds should not be sterile). Every render gets `character: "warm"` by default
(barely audible ±3 cent drift, per-note detune, light tape). Raise it when the request hints at grit:
"dusty, tape, vintage, worn, analog, gritty" → `dirty`; "warped, cassette, VHS, broken, degraded" → `broken`;
"clean, pristine, digital, precise" → `clean`. Fine-tune with a dict (`{"preset":"dirty","pitch_cents":3}`) or add
`wobble` / `tape` / `saturate` / `noisefloor` to a single track's `fx`. Verify: `high 4k-10k` will drop with tape — re-brighten if it gets dull.

**Texture words**: warm → lower `brightness`/`cutoff`, lowpass; bright/airy → higher brightness, `eq high +3`; wide → pan guitars L/R, chorus, `width`; lo-fi / dusty / tape → `lofi`; wet/spacious → reverb mix 0.3-0.5 + delay; dry/intimate → little reverb.

## Craft notes
- Keep the loop length a whole number of phrases (4 or 8 bars). Seamless looping is automatic when `loop` is true.
- Give each part its own register and stereo spot: bass center, guitars ±0.3, pads wide, lead center.
- Let one part carry rhythm; keep others sustained. Two busy parts in the same register = mud.
- Use `play_bars` for builds: drums from bar 5, a lead only on the second half.
- For one-shots (a single chord stab, a hit, a riser), set `"loop": false`.
- Write melodies with the `notes` part using scale tones; land on chord tones on strong beats.
- `uv run synth check` shows voicings — if a chord sounds wrong on paper, fix it before rendering.
