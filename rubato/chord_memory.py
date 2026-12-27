"""
The band's memory for chords.

One note is not a chord. A wrong note, a lead lick or half a strum should not
move the bass player. So instead of believing every moment, we keep a
probability for all 24 chords and only change it as much as the evidence earns:

  1. HOW MUCH WAS PLAYED. A full strum says a lot, a single note only a little.
  2. THE KEY. In A major you expect A, D, E, F#m, Bm... and not D# major.
  3. THE BAR. Chords change on strong beats, hardly ever in between.
  4. MEMORY. "We have been here before, and last time THIS came next."

There are two kinds of memory, and the surer one gets more say:

  - SHAPE. Compare the last few beats with every earlier moment. Moments that
    looked the same get a vote on what comes now. (Language models do the same
    trick. There it is called attention.) Good for riffs.
  - LENGTH. "G for two bars, then B." Good for chords that last, where the last
    few beats all look the same and only the clock tells you a change is coming.
"""

import numpy as np

# The dials. Tuned on real guitar playing, see tests/test_chord_memory.py.
FLOOR, FULL = 0.09, 1.1                  # how much a single note counts, and what a full chord is
ON_ONE, ON_THREE, ON_BEAT, OFF_BEAT = 0.78, 0.36, 0.14, 0.13    # how likely a change is there
LEAN = 0.52                              # how much to believe the memory
MATCH = 0.6                           # how picky the memory is
REACH = 0.79                          # how far back "looks the same" goes
DOUBT = 10.0                             # how good a match must be to count
SAME_SPOT = 1.95                         # prefer moments at the same place in the bar
TASTE = 0.69                             # how much the key matters
STUBBORN = 0.0                         # how hard it is to change your mind
GLIMPSE = 1.15                           # how much to believe a half beat that is not over yet
ROOT = 0.41                              # how much the lowest note says about the chord
STAY = 1.5                               # and how much more if it did not move: then you only moved a finger
SAME, WORST = 0.5, -0.15               # notes this alike count for, less alike count a little against
RIFF = 3.1                             # how much the notes themselves count when comparing
HINDSIGHT = 0.53                         # how much to correct the memory afterwards
WAY, SHORT = 0.5, 2.42                   # how much "we came here the same way" says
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
        self.riff = np.zeros((0, 24))       # the notes themselves: which ones were hit, which ones rang
        self.raw = np.zeros((0, 24))        # the evidence, for looking back
        self.best, self.back = None, []     # the best way to explain everything so far
        self.path = np.zeros(0, dtype=int)  # looking back: which chord was it really?
        self.first = 0                      # the number of the first row
        self.belief = np.full(24, 1 / 24)   # what chord is sounding, up to `upto`
        self.upto = None
        self.key_score = np.zeros(12)
        self.chord, self.sure = None, 0.0
        self.known = 0.0                    # how well we know what comes next, 0 to 1
        self.guessed = {}                   # what we expected, before we heard it
        self.score = 0.0                    # how often that was right lately, 0 to 1

    # ---- listening ----

    @staticmethod
    def weigh(votes, picture, now=None):
        """
        votes: the network's log chance per chord. picture: the notes it heard.
        Few notes = weak evidence, so flatten it. now: the root we are on.
        """
        ringing = picture[36:72].reshape(3, 12)
        notes = np.maximum(ringing.max(axis=0), 0.6 * picture[:36].reshape(3, 12).max(axis=0))
        full = np.clip((np.sort(notes)[::-1][:4].sum() - 0.35) / FULL, FLOOR, 1.0)
        votes = np.maximum(votes[:24] - votes[:24].max(), -5.0)
        # Lift a finger and a chord sounds different, but it is still the same chord.
        # What names it is the lowest note with its fifth, so listen to those extra well.
        low = np.flatnonzero(np.roll(ringing[0], -4) > 0.4)          # from the low E string up
        if len(low):
            root = (low[0] + 4) % 12
            if notes[(root + 7) % 12] > 0.35:
                votes = votes.copy()
                votes[[root, root + 12]] += ROOT + (STAY if root == now else 0)
        return full * votes, notes

    @property
    def root(self):
        """The root we believe in right now."""
        return int(np.argmax(self.belief[:12] + self.belief[12:])) if self.upto is not None else None

    @property
    def key(self):
        return normal(self.key_score)

    def taste(self):
        """How much each chord fits the key we think we are in."""
        return TASTE * np.log(self.key @ np.exp(KEYS) + 1e-9)

    def hear(self, number, votes, picture):
        """One half beat is over. Update everything we believe."""
        evidence, notes = self.weigh(votes, picture, self.root)
        inside = IN_KEY @ notes - 1.6 * (1 - IN_KEY) @ notes
        self.key_score = 0.985 * self.key_score + 0.35 * inside + 0.10 * (np.exp(KEYS) @ normal(evidence))
        self.belief = normal(np.log(self.predict(number, self.recall(number)) + 1e-9) + evidence)
        if self.upto is None or number != self.upto + 1:
            self.past = self.riff = self.raw = np.zeros((0, 24))    # the count was broken, so start again
            self.best, self.back, self.guessed = None, [], {}
        # Remember what we believe, not the raw sound, so slips are smoothed out.
        clear = normal(evidence + 0.7 * self.taste() + 0.5 * np.log(self.belief + 1e-4))
        self.past = np.concatenate([self.past, clear[None]])[-KEEP:]
        sound = np.concatenate([picture[:36].reshape(3, 12).max(axis=0), notes])
        self.riff = np.concatenate([self.riff, (sound / (np.linalg.norm(sound) + 0.3))[None]])[-KEEP:]
        self.first = number + 1 - len(self.past)
        self.upto = number
        self._look_back(number, evidence)

    def _look_back(self, number, evidence):
        """
        Afterwards it is much easier to say which chord it was. Find the path of
        chords that explains everything so far best (the Viterbi algorithm).
        """
        evidence = evidence + 0.5 * self.taste()
        if self.best is None:
            self.best, self.back = evidence.copy(), [np.arange(24)]
        else:
            spot = number % 8
            price = 1.2 if spot == 0 else 2.0 if spot == 4 else 2.8 if spot % 2 == 0 else 3.6
            top = int(np.argmax(self.best))
            stay = self.best >= self.best[top] - price
            self.back = (self.back + [np.where(stay, np.arange(24), top)])[-KEEP:]
            self.best = np.maximum(self.best, self.best[top] - price) + evidence
            self.best -= self.best.max()
        chord, path = int(np.argmax(self.best)), []
        for step in reversed(self.back):
            path.append(chord)
            chord = int(step[chord])
        self.path = np.array(path[::-1])
        # Were we right about this half beat? (Judge the one before, that one is settled.)
        if number - 1 in self.guessed and len(self.path) > 1:
            right = self.guessed[number - 1] == self.path[-2] % 12
            self.score += 0.09 * (right - self.score)
        self.guessed = {n: c for n, c in self.guessed.items() if n >= number}

    def carry_on(self, number):
        """The band started counting again, but it is still your song. Keep the memory."""
        if self.upto is not None:
            self.upto = number - 1
            self.first = number - len(self.past)
            self.guessed = {}

    def heard_round(self):
        """
        Did your chords come around again? Compare the last bar with one, two, three...
        rounds ago. Returns how long the round is in half beats, or 0 if we can't tell yet.
        """
        roots = self.path % 12
        if len(roots) < 32:                                  # at least 4 bars, or anything looks like a round
            return 0
        if np.mean(roots == np.bincount(roots).argmax()) > 0.9:
            return 8                                         # one chord all the time is a round too
        for length in range(8, len(roots) - 16 + 1, 4):
            bars = 8 if length >= 16 else 16                 # a short round must come by twice
            same = np.mean(roots[-bars:] == roots[-bars - length:len(roots) - length])
            others = np.sum(roots[-length:] != np.bincount(roots[-length:]).argmax())
            if same > 0.85 and others > length / 8:          # and there must be a real change in it
                return length
        return 0

    def so_far(self):
        """The chords we heard, in order. Very short ones are probably slips."""
        chords = []
        for chord in self.path[-64:]:
            if chords and chords[-1][0] % 12 == chord % 12:
                chords[-1][1] += 1
            else:
                chords.append([int(chord), 1])
        chords = [c for c, long in chords if long > 1]
        return [c for i, c in enumerate(chords) if i == 0 or c % 12 != chords[i - 1] % 12]

    # ---- predicting ----

    def recall(self, number):
        """What do we remember about half beat `number`? (chances, trust)"""
        a, b = self.by_shape(number), self.by_length(number)
        if a[0] is None or b[0] is None:
            return b if a[0] is None else a
        total = a[1] ** 2 + b[1] ** 2 + 1e-9
        return (a[1] ** 2 * a[0] + b[1] ** 2 * b[0]) / total, max(a[1], b[1])

    def by_length(self, number):
        """
        "G for two bars, then B." Find earlier times when we came from the same
        chord into this one, and see how long it lasted and what came after.
        """
        if self.upto is None or len(self.path) < 12:
            return None, 0.0
        roots = self.path % 12
        starts = np.concatenate([[0], np.flatnonzero(np.diff(roots)) + 1])
        lengths = np.diff(np.concatenate([starts, [len(roots)]]))
        if len(starts) < 3:
            return None, 0.0
        names = roots[starts]
        inside = len(roots) - 1 - starts[-1] + (number - self.upto)       # how long we will be in this chord
        mix, total = np.zeros(24), 0.0
        for k in range(len(starts) - 1):
            if names[k] != names[-1]:
                continue
            alike = 0.0
            for back in range(1, 4):                 # did we get here the same way?
                if k - back < 0 or names[k - back] != names[-1 - back]:
                    break
                alike += 1.0 if k - back == 0 or abs(lengths[k - back] - lengths[-1 - back]) <= 2 else 0.4
            place = starts[k] + inside
            if place >= starts[-1] or alike == 0:
                continue
            age = (len(starts) - 1 - k) / 16
            weight = np.exp(WAY * alike - age - SHORT)
            mix[self.path[place]] += 0.8 * weight
            for near in (place - 1, place + 1):      # nobody is exact, so blur a little
                mix[self.path[min(near, starts[-1] - 1)]] += 0.1 * weight
            total += weight
        if total == 0:
            return None, 0.0
        return 0.97 * mix / total + 0.03 / 24, float(total / (0.5 + total))

    def by_shape(self, number):
        """
        Which earlier moments looked like the last few beats, and what came after?
        Compares the chords, and also the notes, because a riff is always the same notes.
        """
        ahead = 1 if self.upto is None else number - self.upto
        size = len(self.past)
        if size < 12 or ahead < 1:
            return None, 0.0
        steps = min(LOOK, size - 1)
        now = self.past[-1:-steps - 1:-1]                      # newest first
        alike = np.log(24 * self.past @ now.T + 0.05)          # every past moment against each recent one
        alike += RIFF * np.maximum(self.riff @ self.riff[-1:-steps - 1:-1].T - SAME, WORST)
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
        weight = np.exp(np.minimum(score - DOUBT, 30))
        total = weight.sum()
        after = np.arange(4 + ahead, last + 1 + ahead)
        # What it sounded like then, and what we now know it was.
        what = (1 - HINDSIGHT) * self.past[after] + HINDSIGHT * np.eye(24)[self.path[after]]
        return weight @ what / (total + 1e-12), float(total / (1 + total))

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
                chances = normal(np.log(chances + 1e-9) + GLIMPSE * self.weigh(*glimpse, self.root)[0])
            self.belief = chances
        self.belief = belief
        if chances is None:
            chances = belief
        # First choose the root, that is what the bass plays. Major or minor matters less.
        roots = chances[:12] + chances[12:]
        best = int(np.argmax(roots))
        # Changing your mind needs a reason. In the middle of a beat, a very good one.
        need = (1.15 if number % 4 == 0 else 1.6 if number % 2 == 0 else 2.6) ** STUBBORN
        if self.chord is not None and best != self.chord % 12 and roots[best] < need * roots[self.chord % 12]:
            best = self.chord % 12
        minor = chances[best + 12] > chances[best]
        if self.chord is not None and best == self.chord % 12 and max(chances[best], chances[best + 12]) < 3 * chances[self.chord]:
            minor = self.chord >= 12                 # same root? Then don't flicker between major and minor
        self.chord, self.sure = best + 12 * int(minor), float(roots[best])
        self.guessed[number] = best
        return self.chord

    def move(self, half_beats):
        """The count of the bar was wrong, so shift what we remember."""
        if self.upto is not None:
            self.upto += half_beats
            self.first += half_beats
