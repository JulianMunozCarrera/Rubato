"""
Knows where you are in a song.

The song is a long row of half beats, and we remember which notes the
recording has in each one. While you play, every place in the song gets
points for how well it matches your notes. The place moves along with the
beat by itself. If you skip to the chorus, another place starts winning.
"""

import numpy as np


class Follower:
    SHARP = 5.0        # how much one half beat of evidence counts
    SKIP = 2e-3        # how likely you are to jump somewhere else

    def __init__(self, memory, chords):
        self.middle = memory.mean(axis=0)
        self.song = self._tidy(memory)
        self.chords = np.array(chords)
        self.size = len(memory)
        self.table = np.full(self.size, 1.0 / self.size)

    def _tidy(self, notes):
        notes = notes - self.middle
        return notes / (np.linalg.norm(notes, axis=-1, keepdims=True) + 0.3)

    def place(self, half):
        """Someone told us where we are, like the start of the song."""
        self.table[:] = 0.1 / self.size
        self.table[int(np.clip(half, 0, self.size - 1))] += 0.9

    def step(self, notes):
        """One half beat went by, and this is what we heard."""
        moved = np.roll(self.table, 1)
        moved[0] = 0
        # Jumps land on the same spot in a bar, because the beat goes on.
        by_spot = np.array([self.table[i::8].sum() for i in range(8)])
        jumped = by_spot[(np.arange(self.size) - 1) % 8] / (self.size / 8)
        table = (1 - self.SKIP) * moved + self.SKIP * jumped
        if notes is not None and notes.max() > 0.2:
            table = table * np.exp(self.SHARP * (self.song @ self._tidy(notes)))
        self.table = table / table.sum()

    def alternative(self, ours):
        """
        Is there a better place than where the band is (half beat 'ours')?
        Returns (place, how sure). Places with the same chords coming up count
        as the same, because then there is nothing to fix.
        """
        best = int(np.argmax(self.table))
        ahead = np.arange(16)
        coming = self.chords[np.minimum(best + ahead, self.size - 1)]
        same = np.array([np.mean(self.chords[np.minimum(k + ahead, self.size - 1)] == coming) > 0.85
                         for k in range(ours % 8, self.size, 8)])
        places = np.arange(ours % 8, self.size, 8)
        sure = float(self.table[places[same]].sum())
        if np.any(places[same] == ours):
            return ours, sure
        return int(best), sure
