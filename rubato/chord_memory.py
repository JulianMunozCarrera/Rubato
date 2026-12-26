"""
The band's memory for chords.

One note is not a chord. A wrong note, a lead lick or half a strum should not
move the bass player. So instead of believing every moment, we keep a
probability for all 24 chords and only change it as much as the evidence earns:

  1. HOW MUCH WAS PLAYED. A full strum says a lot, a single note only a little.
  2. THE KEY. In A major you expect A, D, E, F#m, Bm... and not D# major.
  3. THE BAR. Chords change on strong beats, hardly ever in between.
  4. MEMORY. "We have been here before, and last time THIS came next."

For the memory we compare the last few beats with every earlier moment of the
jam. Moments that looked the same get a vote on what comes now. That still
works when you stretch a part, skip a bar or play a solo over it, which a
fixed "it repeats every 4 bars" does not. (Language models do the same trick.
There it is called attention.)
"""

import numpy as np

# The dials. Tuned on real guitar playing, see tests/test_chord_memory.py.
FLOOR, FULL = 0.055, 0.85                 # how much a single note counts, and what a full chord is
ON_ONE, ON_THREE, ON_BEAT, OFF_BEAT = 0.62, 0.36, 0.25, 0.08    # how likely a change is there
LEAN = 0.65                              # how much to believe the memory
MATCH = 0.6                             # how picky the memory is
REACH = 0.85                            # how far back "looks the same" goes
DOUBT = 10.0                             # how good a match must be to count
SAME_SPOT = 1.5                         # prefer moments at the same place in the bar
TASTE = 1.0                             # how much the key matters
STUBBORN = 0.2                          # how hard it is to change your mind
GLIMPSE = 1.5                           # how much to believe a half beat that is not over yet
KEEP = 400                              # half beats we remember, a few minutes
LOOK = 16                               # half beats to compare


def key_table():
    """How well each of 24 chords fits each of 12 major keys (its relative minor shares it)."""
    table = np.full((12, 24), -2.6)
    for key in range(12):
        for step in (0, 5, 7):
            table[key, (key + step) % 12] = 0.0
        for step in (2, 4, 9):
            table[key, 12 + (key + step) % 12] = 0.0
        table[key, (key + 4) % 12] = -0.9        # E in A minor, very common
        table[key, (key + 10) % 12] = -1.0       # G in A major, rock loves it
        table[key, (key + 2) % 12] = -1.2
        table[key, 12 + (key + 5) % 12] = -1.5
    return table


KEYS = key_table()
SCALE = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=float)
IN_KEY = np.array([np.roll(SCALE, k) for k in range(12)])


def normal(logs):
    p = np.exp(logs - logs.max())
    return p / p.sum()


class Harmony:
    def __init__(self):
        self.past = np.zeros((0, 24))       # what we heard, one row per half beat
        self.first = 0                      # the number of the first row
        self.belief = np.full(24, 1 / 24)   # what chord is sounding, up to `upto`
        self.upto = None
        self.key_score = np.zeros(12)
        self.chord, self.sure = None, 0.0
        self.known = 0.0                    # how well we know what comes next, 0 to 1

    # ---- listening ----

    @staticmethod
    def weigh(votes, picture):
        """
        votes: the network's log chance per chord. picture: the notes it heard.
        Few notes = weak evidence, so flatten it.
        """
        ringing = picture[36:72].reshape(3, 12)
        notes = np.maximum(ringing.max(axis=0), 0.6 * picture[:36].reshape(3, 12).max(axis=0))
        full = np.clip((np.sort(notes)[::-1][:4].sum() - 0.35) / FULL, FLOOR, 1.0)
        votes = np.maximum(votes[:24] - votes[:24].max(), -5.0)
        return full * votes, notes

    @property
    def key(self):
        return normal(self.key_score)

    def taste(self):
        """How much each chord fits the key we think we are in."""
        return TASTE * np.log(self.key @ np.exp(KEYS) + 1e-9)

    def hear(self, number, votes, picture):
        """One half beat is over. Update everything we believe."""
        evidence, notes = self.weigh(votes, picture)
        inside = IN_KEY @ notes - 1.6 * (1 - IN_KEY) @ notes
        self.key_score = 0.985 * self.key_score + 0.35 * inside + 0.10 * (np.exp(KEYS) @ normal(evidence))
        self.belief = normal(np.log(self.predict(number, self.recall(number)) + 1e-9) + evidence)
        if self.upto is None or number != self.upto + 1:
            self.past, self.first = np.zeros((0, 24)), number       # the count was broken, so start again
        # Remember what we believe, not the raw sound, so slips are smoothed out.
        clear = normal(evidence + 0.7 * self.taste() + 0.5 * np.log(self.belief + 1e-4))
        self.past = np.concatenate([self.past, clear[None]])[-KEEP:]
        self.first = number + 1 - len(self.past)
        self.upto = number

    # ---- predicting ----

    def recall(self, number):
        """
        Which earlier moments looked like the last few beats, and what came after?
        Returns (chances for half beat `number`, how much we trust them).
        """
        ahead = 1 if self.upto is None else number - self.upto
        size = len(self.past)
        if size < 12 or ahead < 1:
            return None, 0.0
        steps = min(LOOK, size - 1)
        now = self.past[-1:-steps - 1:-1]                      # newest first
        alike = np.log(24 * self.past @ now.T + 0.05)          # every past moment against each recent one
        score = np.zeros(size)
        for j in range(steps):
            score[j:] += REACH ** j * alike[:size - j, j]
            score[:j] -= 1.0
        spots = np.arange(size)
        last = size - 1 - max(ahead, 4)                        # must have an "after", and not be right now
        if last < 4:
            return None, 0.0
        shift = size - 1 - spots
        score = MATCH * score + SAME_SPOT * ((shift % 8 == 0) * 1.0 + (shift % 16 == 0) * 0.5 - (shift % 2 == 1) * 1.0)
        score = score[4:last + 1]
        weight = np.exp(score - DOUBT)
        total = weight.sum()
        mix = weight @ self.past[4 + ahead:last + 1 + ahead] / (total + 1e-12)
        return mix, float(total / (1 + total))

    def predict(self, number, memory):
        """The chances for half beat `number`, before hearing it."""
        mix, trust = memory
        spot = number % 8
        change = ON_ONE if spot == 0 else ON_THREE if spot == 4 else ON_BEAT if spot % 2 == 0 else OFF_BEAT
        plain = (1 - change) * self.belief + change * normal(self.taste())
        self.known = trust
        if mix is None:
            return plain
        lean = LEAN * trust
        # The memory says where to go. If it agrees with what we hear, even better.
        return (1 - lean) * plain + lean * mix

    def choose(self, number, glimpse=None):
        """
        The chord to play at half beat `number`.
        glimpse: (votes, picture) of the half beat that is not finished yet.
        """
        if self.upto is None:
            return None
        chances, belief = None, self.belief
        first = self.upto + 1
        for n in range(first, number + 1):
            chances = self.predict(n, self.recall(n))
            if n == first and glimpse is not None:
                chances = normal(np.log(chances + 1e-9) + GLIMPSE * self.weigh(*glimpse)[0])
            self.belief = chances
        self.belief = belief
        if chances is None:
            chances = belief
        best = int(np.argmax(chances))
        # Changing your mind needs a reason. In the middle of a beat, a very good one.
        need = (1.15 if number % 4 == 0 else 1.6 if number % 2 == 0 else 2.6) ** STUBBORN
        if self.chord is not None and best != self.chord and chances[best] < need * chances[self.chord]:
            best = self.chord
        self.chord, self.sure = best, float(chances[best])
        return best

    def move(self, half_beats):
        """The count of the bar was wrong, so shift what we remember."""
        if self.upto is not None:
            self.upto += half_beats
            self.first += half_beats
