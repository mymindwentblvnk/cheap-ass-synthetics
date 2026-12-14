"""CLI: synth render|check|analyze|play|info"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

from . import patterns
from .audio_io import analyze, read_wav, write_wav
from .effects import EFFECTS
from .engine import describe, render
from .instruments import GM_DRUMS, INSTRUMENTS
from .midi import write_midi
from .theory import CHORD_QUALITIES, SCALES


def _load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def cmd_render(a):
    spec = _load(a.spec)
    name = spec.get("name") or os.path.splitext(os.path.basename(a.spec))[0]
    out = a.output or os.path.join("out", f"{name}.wav")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    t0 = time.time()
    res = render(spec, sr=a.sr, seed=a.seed)
    audio = res.audio
    if a.repeat > 1:
        audio = np.tile(audio, (a.repeat, 1))
    write_wav(out, audio, res.sr, a.bits)
    print(f"wrote {out}  ({len(res.audio) / res.sr:.2f}s loop, rendered in {time.time() - t0:.1f}s)")
    base = os.path.splitext(out)[0]
    if a.stems:
        d = base + "_stems"
        os.makedirs(d, exist_ok=True)
        for k, v in res.stems.items():
            write_wav(os.path.join(d, f"{k}.wav"), v, res.sr, a.bits)
        print(f"wrote stems to {d}/")
    if a.midi:
        tracks = []
        for i, (k, evs) in enumerate(res.events.items()):
            drum = any(isinstance(e.note, str) for e in evs)
            notes = [(e.t, e.dur if not drum else 0.1, GM_DRUMS[e.note] if drum else e.note, min(e.vel, 1.0)) for e in evs]
            tracks.append({"name": k, "channel": 9 if drum else min(i, 15) if i != 9 else 10, "notes": notes})
        write_midi(base + ".mid", res.timing.bpm, tracks, res.timing.num, res.timing.den)
        print(f"wrote {base}.mid")
    if not a.quiet:
        stats = analyze(res.audio, res.sr)
        print(json.dumps(stats, indent=None))
    if a.play:
        _play(out)


def _play(path):
    player = shutil.which("afplay") or shutil.which("aplay") or shutil.which("ffplay")
    if not player:
        print("no audio player found (afplay/aplay/ffplay)", file=sys.stderr)
        return
    args = [player, path] + (["-nodisp", "-autoexit"] if player.endswith("ffplay") else [])
    subprocess.run(args)


def cmd_promote(a):
    """Copy a rendered loop (wav + mid + stems) and the spec that made it into generated/<name>/."""
    name = a.name[:-4] if a.name.endswith(".wav") else os.path.basename(a.name)
    src_wav = os.path.join("out", f"{name}.wav")
    if not os.path.exists(src_wav):
        raise ValueError(f"{src_wav} not found; render it first")
    dest = os.path.join("generated", name)
    os.makedirs(dest, exist_ok=True)
    copied = []
    for ext in (".wav", ".mid"):
        f = os.path.join("out", name + ext)
        if os.path.exists(f):
            shutil.copy2(f, dest)
            copied.append(os.path.basename(f))
    stems = os.path.join("out", f"{name}_stems")
    if a.stems and os.path.isdir(stems):
        shutil.copytree(stems, os.path.join(dest, "stems"), dirs_exist_ok=True)
        copied.append("stems/")
    spec = a.spec or os.path.join("specs", f"{name}.json")
    if os.path.exists(spec):
        shutil.copy2(spec, os.path.join(dest, "spec.json"))
        copied.append("spec.json")
    else:
        print(f"warning: spec {spec} not found; pass --spec", file=sys.stderr)
    print(f"promoted to {dest}/: {', '.join(copied)}")


def cmd_check(a):
    print(describe(_load(a.spec)))


def cmd_analyze(a):
    x, sr = read_wav(a.wav)
    print(json.dumps(analyze(x, sr), indent=2))


def cmd_play(a):
    _play(a.wav)


def cmd_info(a):
    what = a.what
    if what in (None, "instruments"):
        print("INSTRUMENTS (name [default octave, default voicing]: description; params)")
        for i in INSTRUMENTS.values():
            print(f"  {i.name} [{i.octave}, {i.voicing}]: {i.description}")
            for k, v in i.params.items():
                print(f"      {k}: {v}")
    if what in (None, "fx", "effects"):
        print("EFFECTS")
        for e in EFFECTS.values():
            print(f"  {e.name}: {e.description}")
            for k, v in e.params.items():
                print(f"      {k}: {v}")
    if what in (None, "patterns", "presets"):
        print("PATTERN PRESETS")
        for kind, d in patterns.PRESETS.items():
            print(f"  [{kind}]")
            for k, v in d.items():
                print(f"      {k:<12} {v}")
    if what in (None, "theory"):
        print("SCALES: " + ", ".join(SCALES))
        print("CHORD QUALITIES: " + ", ".join(repr(k) for k in CHORD_QUALITIES))
        print("DRUM VOICES: " + ", ".join(GM_DRUMS))


def main(argv=None):
    p = argparse.ArgumentParser(prog="synth", description="Render sample/loop specs to audio.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="render a JSON spec to WAV")
    r.add_argument("spec")
    r.add_argument("-o", "--output")
    r.add_argument("--sr", type=int)
    r.add_argument("--seed", type=int)
    r.add_argument("--bits", type=int, default=24, choices=[16, 24])
    r.add_argument("--repeat", type=int, default=1, help="tile the loop N times in the file (preview)")
    r.add_argument("--stems", action="store_true")
    r.add_argument("--midi", action="store_true")
    r.add_argument("--play", action="store_true")
    r.add_argument("-q", "--quiet", action="store_true")
    r.set_defaults(fn=cmd_render)
    c = sub.add_parser("check", help="resolve a spec (chords, voicings, events) without rendering")
    c.add_argument("spec")
    c.set_defaults(fn=cmd_check)
    pr = sub.add_parser("promote", help="copy out/<name>.wav/.mid (+spec) into generated/<name>/")
    pr.add_argument("name", help="loop name (as in out/<name>.wav)")
    pr.add_argument("--spec", help="spec path if not specs/<name>.json")
    pr.add_argument("--stems", action="store_true", help="also copy stems")
    pr.set_defaults(fn=cmd_promote)
    an = sub.add_parser("analyze", help="objective stats for a WAV")
    an.add_argument("wav")
    an.set_defaults(fn=cmd_analyze)
    pl = sub.add_parser("play", help="play a WAV")
    pl.add_argument("wav")
    pl.set_defaults(fn=cmd_play)
    i = sub.add_parser("info", help="list instruments, fx, pattern presets, theory")
    i.add_argument("what", nargs="?", choices=["instruments", "fx", "effects", "patterns", "presets", "theory"])
    i.set_defaults(fn=cmd_info)
    a = p.parse_args(argv)
    try:
        a.fn(a)
    except (ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
