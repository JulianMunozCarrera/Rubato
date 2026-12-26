"""
Plays a learned song with its real drums, bass and singer, and leaves the
guitar to you.

The band (band.py) follows you. This does the opposite, like a record does: it
counts you in and keeps going, so you always know where you are. What a record
can't do, but this can: jump to any part, repeat a part, or slow down while
every note keeps its pitch.
"""

import numpy as np

from .band_sounds import RealDrums, soft_limit
from .config import BLOCK, SAMPLE_RATE

STEMS = ("drums", "bass", "vocals", "guitar")
HOP = 1024                       # we build the sound from overlapping pieces of 2 hops
SEARCH = 480                     # how far a piece may move to line up with the last one
WINDOW = (0.5 - 0.5 * np.cos(np.pi * (np.arange(2 * HOP) + 0.5) / HOP)).astype(np.float32)


class Tape:
    """
    Plays the stems at any speed without changing the pitch.

    Playing slower means moving through the song in smaller steps, while each
    little piece still sounds at normal speed. The pieces must line up, or it
    warbles, so each one may shift a little to where it fits best on the last
    one. (This is called WSOLA.) At normal speed every piece fits perfectly
    and you get exactly the original sound back.
    """

    def __init__(self, stems):
        self.stems = stems                          # {name: int16 (samples, 2)}
        self.size = len(next(iter(stems.values())))
        self.go(0)

    def go(self, place):
        """Jump somewhere. The old sound fades out while the new one fades in."""
        self.place = float(place)                   # where we should be in the song
        self.next = None                            # where the last piece would naturally go on

    def cut(self, start, volumes):
        """One piece of the song, mixed at these volumes. Outside the song it is silent."""
        out = np.zeros((2 * HOP, 2), dtype=np.float32)
        a, b = max(0, start), min(self.size, start + 2 * HOP)
        if b > a:
            for name, volume in volumes.items():
                if volume > 0:
                    out[a - start:b - start] += self.stems[name][a:b] * (volume / 32768)
        return out

    def shape(self, start, length):
        """All stems together as one line, to see how pieces line up."""
        out = np.zeros(length, dtype=np.float32)
        a, b = max(0, start), min(self.size, start + length)
        if b > a:
            for sound in self.stems.values():
                out[a - start:b - start] += sound[a:b, 0]
        return out

    def read(self, speed, volumes):
        """The next piece, 2 hops long. The caller overlaps them."""
        start = int(round(self.place))
        if self.next is not None:
            if abs(speed - 1) < 1e-3 and abs(self.next - self.place) <= SEARCH:
                start = self.next                   # just go on, sample for sample
                self.place = float(start)
            else:
                want = self.shape(self.next, 2 * HOP)
                area = self.shape(start - SEARCH, 2 * HOP + 2 * SEARCH)
                n = 4096
                match = np.fft.irfft(np.fft.rfft(area, n) * np.conj(np.fft.rfft(want, n)), n)[:2 * SEARCH + 1]
                power = np.cumsum(np.concatenate([[0], area.astype(np.float64) ** 2]))
                power = power[2 * HOP:2 * HOP + 2 * SEARCH + 1] - power[:2 * SEARCH + 1]
                start += int(np.argmax(match / np.sqrt(power + 1e4))) - SEARCH
        self.next = start + HOP
        self.place += HOP * speed
        return self.cut(start, volumes)


class Player:
    def __init__(self, song, stems, sound_delay=0.0, from_bar=1, speed=1.0):
        self.song, self.tape = song, Tape(stems)
        self.sound_delay = sound_delay
        self.beats = np.array(song["beat_times"]) * SAMPLE_RATE      # where every beat is, in samples
        self.volumes = {"drums": 1.0, "bass": 1.0, "vocals": 0.9, "guitar": 0.0}
        self.smooth = dict(self.volumes)
        self.speed = speed
        self.from_bar = from_bar - 1
        self.playing = False
        self.repeat = None            # the part to play over and over
        self.jump = None              # the bar to go to at the next bar line
        self.kit = RealDrums(0)       # for the count-in sticks
        self.counted = 0
        self.clicks = []              # (samples from now, number to show)
        self.ready = np.zeros((0, 2), dtype=np.float32)
        self.tail = np.zeros((HOP, 2), dtype=np.float32)
        self.sent = 0                 # samples played so far
        self.shown = 0.0

    # ---- controls ----

    def start(self, bar=None):
        """Count in, like a drummer: "one... two... one two three four"."""
        bar = self.from_bar if bar is None else bar
        bar = self.from_bar = int(np.clip(bar, 0, self.song["bars"] - 1))
        first = self.beats[4 * bar]
        beat = (self.beats[4 * bar + 4] - first) / 4 / self.speed      # how long one beat lasts now
        fast = 60 * SAMPLE_RATE / beat > 110
        count = [(0, 1), (2, 2), (4, 1), (5, 2), (6, 3), (7, 4)] if fast else [(0, 1), (1, 2), (2, 3), (3, 4)]
        total = 8 if fast else 4
        lead = SAMPLE_RATE // 4
        self.kit = RealDrums(0)
        self.clicks = [(self.sent + lead + int(b * beat), n) for b, n in count]
        for b, _ in count:
            self.kit.hit(lead + int(b * beat), "stick", 0.95)
        self.kit_from = self.sent
        self.first = first
        self.tape.go(first - (lead + total * beat) * self.speed)
        self.ready, self.tail = np.zeros((0, 2), np.float32), np.zeros((HOP, 2), np.float32)
        self.counted, self.jump, self.playing = 0, None, True

    def stop(self):
        """Pause. Starting again counts you in at the bar where you stopped."""
        if self.playing:
            self.from_bar = max(0, int(self.bar))
        self.playing, self.clicks, self.counted = False, [], 0

    def toggle(self):
        self.stop() if self.playing else self.start()

    def go_to(self, bar):
        bar = int(np.clip(bar, 0, self.song["bars"] - 1))
        if self.repeat is not None:
            self.repeat = self.part_at(bar)
        if self.playing and not self.counting:
            self.jump = bar
        else:
            self.from_bar = bar
            if self.playing:
                self.start(bar)

    def part_at(self, bar):
        return next((p for p in self.song["parts"] if p["start"] <= bar < p["end"]), self.song["parts"][-1])

    def skip(self, direction):
        parts = self.song["parts"]
        here = parts.index(self.part_at(int(self.bar) if self.playing else self.from_bar))
        self.go_to(parts[int(np.clip(here + direction, 0, len(parts) - 1))]["start"])

    def toggle_repeat(self):
        self.repeat = None if self.repeat else self.part_at(int(self.bar) if self.playing else self.from_bar)

    # ---- sound ----

    @property
    def counting(self):
        return bool(self.playing and self.tape.place < self.first)

    def bar_of(self, place):
        return float(np.interp(place, self.beats, np.arange(len(self.beats)))) / 4

    @property
    def bar(self):
        """Which bar you hear right now, like 12.5 for the middle of bar 13."""
        if not self.playing:
            return float(self.from_bar)
        behind = (len(self.ready) + HOP + self.sound_delay / 2 * SAMPLE_RATE) * self.speed
        place = self.tape.place - behind
        before = getattr(self, "left", None)
        if before and place < before[1]:             # just jumped, but you still hear the old place
            place += before[0] - before[1]
        return self.bar_of(max(self.first if self.counting else 0, place))

    @property
    def bpm(self):
        i = int(np.clip(4 * self.bar, 0, len(self.beats) - 5))
        return 60 * SAMPLE_RATE * 4 / (self.beats[i + 4] - self.beats[i]) * self.speed

    def _next_piece(self):
        """Make one more hop of sound, and jump if we reached the right bar line."""
        for name, volume in self.volumes.items():
            self.smooth[name] += 0.4 * (volume - self.smooth[name])
        if not self.counting:
            place = self.tape.place
            bar = int(self.bar_of(place + 1))
            step = HOP * self.speed
            goal, line = None, None
            if self.repeat and self.jump is None and bar + 1 >= self.repeat["end"]:
                goal, line = self.repeat["start"], self.beats[min(4 * self.repeat["end"], len(self.beats) - 1)]
            elif self.jump is not None:
                goal, line = self.jump, self.beats[min(4 * (bar + 1), len(self.beats) - 1)]
            if goal is not None and place + step > line:
                to = self.beats[4 * goal] - (line - place)       # keep the beat going right through the jump
                self.left = (place, to)
                self.tape.go(to)
                self.jump = None
        volumes = {n: v for n, v in self.smooth.items() if v > 0.003}
        # During the count-in you only hear the song if it is its own beginning.
        quiet = self.counting and self.from_bar > 0 and self.tape.place + HOP * self.speed < self.first
        piece = self.tape.read(self.speed, {} if quiet else volumes) * WINDOW[:, None]
        out = piece[:HOP] + self.tail
        self.tail = piece[HOP:]
        self.ready = np.concatenate([self.ready, out])

    def process(self, block):
        """Same shape as Band.process, so the app can use either one."""
        out = np.zeros((BLOCK, 2), dtype=np.float32)
        if self.playing:
            while len(self.ready) < BLOCK:
                self._next_piece()
            out += 0.8 * self.ready[:BLOCK]
            self.ready = self.ready[BLOCK:]
            while self.clicks and self.clicks[0][0] <= self.sent - self.sound_delay / 2 * SAMPLE_RATE:
                self.counted = self.clicks.pop(0)[1]
            if self.tape.place > self.beats[-1] + SAMPLE_RATE * 2:
                self.stop()
                self.from_bar = 0
        out += 0.7 * self.kit.render()
        self.sent += BLOCK
        return soft_limit(out)

    def close(self):
        self.playing = False
