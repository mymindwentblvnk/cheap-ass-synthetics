"""Minimal standard MIDI file writer (format 1, no dependencies)."""
from __future__ import annotations

import struct

TPQ = 480


def _vlq(n: int) -> bytes:
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def _track(events: list[tuple[int, bytes]]) -> bytes:
    events.sort(key=lambda e: e[0])
    data = b""
    last = 0
    for tick, msg in events:
        data += _vlq(max(0, tick - last)) + msg
        last = tick
    data += _vlq(0) + b"\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(data)) + data


def write_midi(path: str, bpm: float, tracks: list[dict], beats_per_bar: int = 4, denom: int = 4) -> None:
    """tracks: [{name, channel, notes: [(start_s, dur_s, midi, vel0..1)]}]"""
    sec_to_tick = lambda s: int(round(s * bpm / 60 * TPQ))
    tempo = int(60_000_000 / bpm)
    dd = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4}.get(denom, 2)
    meta = [(0, b"\xff\x51\x03" + tempo.to_bytes(3, "big")),
            (0, b"\xff\x58\x04" + bytes([beats_per_bar, dd, 24, 8]))]
    chunks = [_track(meta)]
    for tr in tracks:
        ch = tr.get("channel", 0) & 0x0F
        name = tr.get("name", "track").encode()[:127]
        ev = [(0, b"\xff\x03" + _vlq(len(name)) + name)]
        for start, dur, note, vel in tr["notes"]:
            if start < 0:
                continue
            v = max(1, min(127, int(vel * 127)))
            n = max(0, min(127, int(note)))
            t0 = sec_to_tick(start)
            t1 = max(t0 + 1, sec_to_tick(start + dur))
            ev.append((t0, bytes([0x90 | ch, n, v])))
            ev.append((t1, bytes([0x80 | ch, n, 0])))
        # note-offs before note-ons at the same tick
        ev.sort(key=lambda e: (e[0], 0 if e[1][0] & 0xF0 == 0x80 else 1))
        chunks.append(_track(ev))
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), TPQ)
    with open(path, "wb") as f:
        f.write(header + b"".join(chunks))
