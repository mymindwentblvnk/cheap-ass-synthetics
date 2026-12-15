"""Named rhythm presets. All are one bar of 16 steps (16th notes in 4/4) unless noted.

Grammar (any part):
  .  rest            -  hold previous hit one more step
  |  and spaces are ignored (use them for readability)
  A pattern whose length is a multiple of the bar's 16th-steps spans that many bars;
  any other length divides ONE bar into that many equal steps (e.g. 12 chars in 4/4 = 8th triplets).
"""

STRUM = {  # D/U = down/up stroke, d/u = soft, x = muted chuck, m = palm-muted down (low strings)
    "whole": "D...............",
    "half": "D.......D.......",
    "quarters": "D...D...D...D...",
    "eighths": "D.D.D.D.D.D.D.D.",
    "pop": "D...D.U...U.D.U.",          # the classic D DU UDU
    "indie": "D...d.U.u.D.u.U.",
    "ballad": "D.....U.D.....U.",
    "slow": "D.......D...u...",
    "chuck": "D...x.U.D.U.x.U.",
    "reggae": "....x.......x...",
    "palm8": "m.m.m.m.m.m.m.m.",
    "driving": "D.DUD.DUD.DUD.DU",
    "waltz": "D...d.u.d.u.",            # 3/4
}

ARP = {  # digits = voicing index (0 = lowest note); (04) plays two at once
    "up": "0.1.2.3.4.5.4.3.",
    "down": "5.4.3.2.1.0.1.2.",
    "updown16": "0123454321012345",
    "travis": "0.4.2.5.1.4.2.5.",
    "indie": "0.2.3.4.1.3.4.2.",
    "melancholy": "0..3..2.4..3..2.",
    "sparse": "0...3...2...4...",
    "pinch": "(05).3.2.4.(15).3.2.4.",
    "rolling": "0.2.4.2.0.2.4.2.",
    "bloom": "0-----3-----5---",
    "waltz": "0.2.3.4.3.2.",               # 3/4
}

BASS = {  # R/1 root, 3, 5, 7 chord tones, 8 octave; lowercase r = soft
    "whole": "R---------------",
    "half": "R-------5-------",
    "quarters": "R---R---R---R---",
    "root8": "R.R.R.R.R.R.R.R.",
    "legato8": "R-R-R-R-R-R-R-R-",
    "rootfifth": "R---5---R---5---",
    "octave": "R.8.R.8.R.8.R.8.",
    "indie": "R--R--R-R---5-8-",
    "syncopated": "R..R..R.R..r.5..",
    "walking": "R---3---5---8---",
    "pedal": "R.rrR.rrR.rrR.rr",
    "house": "R..R..R...R..8..",           # syncopated 90s house bassline (great with m1_organ)
    "house_organ": "R.8..R.8..R.8.R.",         # bouncy octave-jumping organ bass
    "house_offbeat": "..R...R...R...R.",        # classic offbeat house bass
    "waltz": "R---5---5---",              # 3/4
}

CHORDS = {  # x/X = hit (X accented, o soft)
    "sustain": "X---------------",
    "half": "X-------x-------",
    "quarters": "x---x---x---x---",
    "stabs": "x..x..x...x..x..",
    "offbeat": "..x...x...x...x.",
    "pulse8": "x-x-x-x-x-x-x-x-",
    "charleston": "x-.x--------....",
    "waltz": "X---x---x---",
    "house_stab": "..x...x...x..x..",     # offbeat organ/piano stabs
    "piano_house": "x..x..x.x..x..x.",    # 3-3-2 piano-house rhythm
}

DRUMS = {  # X accent, x normal, o ghost
    "rock": {"kick": "x.......x.x.....", "snare": "....x.......x...", "hat": "x.x.x.x.x.x.x.x."},
    "indie": {"kick": "x.....x...x.....", "snare": "....x.......x..o", "hat": "x.xox.x.x.xox.x."},
    "half_time": {"kick": "x.........x.....", "snare": "........x.......", "hat": "x.x.x.x.x.x.x.x."},
    "motorik": {"kick": "x.x.....x.x.....", "snare": "....x.......x...", "hat": "x.x.x.x.x.x.x.x."},
    "boom_bap": {"kick": "x.........x.x...", "snare": "....x.......x...", "hat": "x.x.x.x.x.x.x.xo"},
    "lofi": {"kick": "x......x..x.....", "snare": "....x.......x...", "hat": "x.x.x.x.x.x.x.x.", "shaker": "..o...o...o...o."},
    "four_floor": {"kick": "x...x...x...x...", "clap": "....x.......x...", "hat": "..x...x...x...x.", "shaker": "xoxoxoxoxoxoxoxo"},
    "trap": {"kick808": "x......x..x.....", "clap": "........x.......", "hat": "x.x.x.x.x.xxx.x."},
    "ballad": {"kick": "x.......x.......", "rim": "....x.......x...", "hat": "x...x...x...x..."},
    "shuffle": {"kick": "x.....x.x.......", "snare": "....x.......x...", "hat": "x.xx.xx.xx.xx.x."},
    "brush": {"kick": "x.......x.......", "snare": "....o.......o...", "shaker": "x.ox.ox.x.ox.ox."},
    "waltz": {"kick": "x...........", "snare": "....x...x...", "hat": "x.x.x.x.x.x."},
    "house": {"kick": "x...x...x...x...", "clap": "....x.......x...", "ohat": "..x...x...x...x.", "hat": "xo..xo..xo..xo.."},
    "deep_house": {"kick": "x...x...x...x...", "rim": "...x.....x....x.", "ohat": "..x...x...x...x.", "shaker": "xoxoxoxoxoxoxoxo"},
    # Amen-style 4-bar break (pattern only, played on the synth kit). Use at 160-175 bpm for jungle/DnB.
    "amen": {
        "kick":  "x.x.......xx.... x.x.......xx.... x.x.......x..... ..xx......x.....",
        "snare": "....X..o.o..x..o ....X..o.o..x..o ....X..o.o....x. .o..X..o.o....x.",
        "ride":  "x.x.x.x.x.x.x.x. x.x.x.x.x.x.x.x. x.x.x.x.x.x.x.x. x.x.x.x.x.......",
        "crash": "................ ................ ................ ..........x.....",
    },
    "garage": {"kick": "x.....x...x.....", "snare": "....x.......x...", "hat": "..x...x...x...xx", "rim": ".......x.....x.."},
    "none": {},
}

PRESETS = {"strum": STRUM, "arpeggio": ARP, "bass": BASS, "chords": CHORDS, "drums": DRUMS}
