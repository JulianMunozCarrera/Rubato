"""
The bass player's brain.

A good bass line is mostly simple: play the root with the kick drum, leave
some space, and walk into the next chord. Every line below is one bar cut
into 16 steps:
    R = root   5 = fifth   8 = octave   3 = third   x = dead note
    . = silence            - = let the last note ring
"""

import numpy as np

LINES = {
    "rock": [["R-------R-------", "R-----------R---"],
             ["R-----R-R-------", "R-------R---R-5-"],
             ["R-R-R-R-R-R-R-R-", "R-R-R-R-R-R-5-5-", "R--RR-R-R--RR-5-"],
             ["R-R-R-R-R-R-R-8-", "R-R-R-R-8-8-5-5-"]],
    "half": [["R---------------", "R-----------5---"],
             ["R-----R---------", "R-----R-----5---"],
             ["R-----R---R----5", "R-----8---5-R---"],
             ["R--R--8---R--5--", "R--R--R---8--5--"]],
    "funk": [["R-----R---R-----", "R-------..R-----"],
             ["R-.R..R...R-..5-", "R-.R..8...R-..x."],
             ["R.xR..8.x.R..85-", "R.xR..R.x.8..5R-"],
             ["R.xR.x8.R.R..85-", "R.8R.xR.8.R..858"]],
    "punk": [["R---R---R---R---"],
             ["R-R-R-R-R-R-R-R-"],
             ["R-R-R-R-R-R-R-R-", "R-R-R-R-R-R-5-5-"],
             ["R-R-R-R-R-R-R-R-", "R-R-R-R-8-8-5-5-"]],
}


class Bassist:
    def __init__(self, seed=0):
        self.random = np.random.default_rng(seed)
        self.line = None
        self.playing = None      # the root we are playing on
        self.note = None

    @staticmethod
    def low(root):
        """The root note, as low as a normal bass goes."""
        return 28 + (root - 4) % 12

    def new_bar(self, bar, style, level):
        choices = LINES[style][level]
        # Keep the same line for a while. Repeating is what makes it a groove.
        if bar % 4 == 3 and len(choices) > 1:
            self.line = choices[1 + int(self.random.integers(len(choices) - 1))]
        else:
            self.line = choices[0]

    def step(self, place, chord, coming, level, soft=False):
        """
        chord: (root, quality) right now. coming: the chord on the next beat, if we know it.
        Returns ("play", note, power), ("mute", note, power), ("stop",) or None to let it ring.
        """
        root, quality = chord
        if root is None:
            return None
        low = self.low(root)
        power = (0.35, 0.6, 0.8, 0.95)[level]
        mark = self.line[place]
        if root != self.playing:
            # New chord: hit its root right now, whatever the line says. (If only the
            # quality changed, you probably just moved a finger. Same bass note, so carry on.)
            self.playing = root
            self.note = low
            return ("play", low, min(1.0, power + 0.1))

        # Walk into the next chord on the last 8th note before it.
        if place % 4 == 2 and coming and coming[0] not in (None, root) and level >= 1 and self.random.random() < 0.6:
            goal = self.low(coming[0])
            distance = goal - self.note if self.note else goal - low
            if abs(distance) > 2:
                step = -1 if distance > 0 else 1
                walk = goal + step * (1 if self.random.random() < 0.4 else 2)
                if 28 <= walk <= 47:
                    self.note = walk
                    return ("play", walk, power * 0.85)
        if mark == "-":
            return None
        if mark == ".":
            return ("stop",)
        if mark == "x":
            return ("mute", low, 0.5)
        up = {"R": 0, "5": 7, "8": 12, "3": 3 if quality == "min" else 4}[mark]
        note = low + up
        if mark == "5" and low - 5 >= 28:
            note = low - 5       # the fifth below sounds fatter
        if note > 47:
            note -= 12
        self.note = note
        accent = 0.1 if place in (0, 8) else 0.0
        return ("play", note, float(np.clip(power + accent + self.random.normal(0, 0.04), 0.1, 1)))
