"""
The ears. Turns guitar sound into: where are we in the bar, how fast is it,
which chord is this, and which chord comes next.

Three steps:
  1. Basic Pitch (a small open model by Spotify) hears single notes.
  2. Our own network (scripts/train_ears.py), trained on hundreds of real
     songs, turns those notes into "this feels like a beat" and "this is G".
  3. BarClock puts it together. It keeps thousands of guesses alive at once,
     like "72 BPM, just after beat 3", and drops the ones that stop fitting.
"""

import os

import numpy as np
import onnxruntime as ort

from .config import SAMPLE_RATE, BLOCK
from .pulse import HitMeter

MODELS = os.path.join(os.path.dirname(__file__), "..", "models")
RATE = SAMPLE_RATE // 2            # Basic Pitch works at 22050
HOP = 256
FPS = RATE / HOP / 2               # our network looks 43 times a second
WINDOW = 43844                     # Basic Pitch always hears 2 seconds at once
WAIT = 9                           # it needs about 0.1 s after a note to be sure
NO_CHORD = 24


def session(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(os.path.join(MODELS, name), options, providers=["CPUExecutionProvider"])


def _low_pass():
    n = np.arange(-24, 25)
    f = 0.5 * np.sinc(0.5 * n) * np.hamming(49)
    return (f / f.sum()).astype(np.float32)


SMOOTH = _low_pass()


def half_rate(audio):
    """44100 to 22050: remove what is too high for the new rate, then keep every second sample."""
    return np.convolve(audio, SMOOTH, "same")[::2]


def soften(scores):
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


class BarClock:
    """
    Follows tempo and place in the bar.

    Picture a table. Every row is a speed, every column a place in the bar.
    Each cell holds how likely it is. As time passes, each row slides along at
    its own speed. When we hear a beat, cells that expected one get stronger.
    """

    PER_BEAT = 64

    def __init__(self, bpm=None):
        self.tempos = np.geomspace(52, 184, 72)
        self.places = 4 * self.PER_BEAT
        middle, spread = (bpm, 0.10) if bpm else (86, 0.42)
        self.taste = np.exp(-0.5 * (np.log2(self.tempos / middle) / spread) ** 2)
        self.table = np.repeat((self.taste / self.taste.sum())[:, None], self.places, 1) / self.places
        speed = self.tempos / 60 / FPS * self.PER_BEAT
        self.whole = np.floor(speed).astype(int)
        self.part = (speed - self.whole)[:, None]
        column = np.arange(self.places)
        self.from_a = (column[None] - self.whole[:, None]) % self.places
        self.from_b = (self.from_a - 1) % self.places
        self.row = np.arange(len(self.tempos))[:, None]
        near = np.minimum(column % self.PER_BEAT, self.PER_BEAT - column % self.PER_BEAT)
        self.on_beat = np.exp(-0.5 * (near / 2.2) ** 2)
        self.on_one = np.where((column < self.PER_BEAT // 2) | (column > self.places - self.PER_BEAT // 2), self.on_beat, 0)

    def expect(self, bpm, place):
        """Someone told us the answer (a count-in or the tap key), so believe it."""
        row = np.exp(-0.5 * (np.log2(self.tempos / bpm) / 0.04) ** 2)
        column = np.arange(self.places)
        away = (column - place * self.PER_BEAT + self.places / 2) % self.places - self.places / 2
        self.table = np.outer(row, np.exp(-0.5 * (away / 5) ** 2)) + 1e-9
        self.table /= self.table.sum()

    def step(self, beat, one):
        """beat, one: how sure the network is (0 to 1) that this moment is a beat / beat 1."""
        t = self.table
        t = (1 - self.part) * t[self.row, self.from_a] + self.part * t[self.row, self.from_b]
        change = 0.004                     # speeds can drift a little
        up, down = np.roll(t, 1, 0), np.roll(t, -1, 0)
        up[0], down[-1] = 0, 0
        t = (1 - 2 * change) * t + change * (up + down)
        # How much more likely is this moment if a beat was due? And beat 1?
        b = float(np.clip(beat, 0.01, 0.99))
        o = float(np.clip(one / max(beat, 0.05), 0.03, 0.97))
        due = (2.2 * b / (1 - b)) ** 0.8
        lean = min(1.0, 1.5 * beat)
        t = t * (1 + self.on_beat * (due - 1))
        t = t * (1 + self.on_beat * lean * (np.where(self.on_one > 0, o / 0.25, (1 - o) / 0.75) ** 0.8 - 1))
        t = t / t.sum() + 1e-7 * self.taste[:, None] / self.places    # never rule anything out
        self.table = t / t.sum()

    def read(self):
        """Returns (bpm, place in the bar in beats 0-4, how sure 0-1, how sure about beat 1)."""
        t = self.table
        # Fold the bar onto one beat, to find tempo and beat without caring about beat 1.
        folded = t.reshape(len(t), 4, self.PER_BEAT).sum(1)
        wide = folded + np.roll(folded, 1, 1) + np.roll(folded, -1, 1)
        r, c = np.unravel_index(np.argmax(wide), wide.shape)
        rows = slice(max(0, r - 2), r + 3)
        reach = self.PER_BEAT // 10
        columns = np.arange(c - reach, c + reach + 1)
        near = folded[rows][:, columns % self.PER_BEAT]
        sure = near.sum()
        bpm = float(np.exp((near.sum(1) * np.log(self.tempos[rows])).sum() / near.sum()))
        place = (near.sum(0) * columns).sum() / near.sum() / self.PER_BEAT
        votes = np.array([t[rows][:, (columns + k * self.PER_BEAT) % self.places].sum() for k in range(4)])
        k = int(np.argmax(votes))
        return bpm, float((k + place) % 4), float(sure), float(votes[k] / votes.sum())


class Ears:
    """Feed it blocks with push(), then call think() about 10 times a second."""

    def __init__(self, bpm=None):
        self.notes_model = session("basic_pitch.onnx")
        self.song_model = session("ears.onnx")
        self.input_name = self.notes_model.get_inputs()[0].name
        self.meter = HitMeter()
        self.audio = np.zeros(WINDOW * 2 + 8192, dtype=np.float32)   # at 44100
        self.blocks = 0
        self.flux = np.zeros(1024)          # one per block, a ring
        self.reset(bpm)

    def reset(self, bpm=None):
        shape = self.song_model.get_inputs()[1].shape
        self.memory = np.zeros([d if isinstance(d, int) else 1 for d in shape], dtype=np.float32)
        self.clock = BarClock(bpm)
        self.done = self.blocks // 2        # how many pictures the network has seen
        self.chord_now = np.full(25, 1 / 25)
        self.chord_next = np.full(25, 1 / 25)
        self.votes = np.full(25, np.log(1 / 25))
        self.diary = []                     # (time, chord votes) for the last 6 seconds
        self.beat_level = 0.0
        self.pitches = np.zeros(88)         # what is ringing, for the bass
        self.trace = None                   # set to [] to keep a log, for testing

    def push(self, block):
        self.audio[:-BLOCK] = self.audio[BLOCK:]
        self.audio[-BLOCK:] = block
        self.flux[self.blocks % len(self.flux)] = self.meter.process(block)
        self.blocks += 1

    def snapshot(self):
        """Copy what think() needs, so sound can keep coming in meanwhile."""
        return self.audio.copy(), self.flux.copy(), self.blocks

    def think(self, snapshot=None):
        audio, flux, blocks = snapshot or self.snapshot()
        ready = (blocks - WAIT) // 2        # pictures that are finished by now
        if ready <= self.done:
            return
        # The window must start on a picture edge, so everything lines up.
        first = int(np.floor((blocks - WINDOW / HOP) / 2)) * 2
        start = len(audio) - (blocks - first) * BLOCK
        piece = half_rate(audio[max(0, start):])[:WINDOW].astype(np.float32)
        piece = np.pad(piece, (0, WINDOW - len(piece)))
        ringing, started = self.notes_model.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"], {self.input_name: piece[None, :, None]})
        a = max(self.done, first // 2)
        self.done = ready
        rows = np.arange(a, ready)
        x = np.stack([self._picture(started[0], ringing[0], 2 * r - first, flux, 2 * r) for r in rows])
        beats, chord, after, self.memory = self.song_model.run(None, {"x": x[None], "memory_in": self.memory})
        beats = 1 / (1 + np.exp(-beats[0]))
        chord, after = soften(chord[0]), soften(after[0])
        for i in range(len(rows)):
            self.clock.step(beats[i, 0], beats[i, 1])
            # Averaging the logarithms means one strong "no" counts, like in a jury.
            self.votes += 0.14 * (np.log(chord[i] + 0.003) - self.votes)
            self.chord_next += 0.16 * (after[i] - self.chord_next)
            self.diary.append((rows[i] / FPS, np.log(chord[i] + 0.003), x[i]))
            self.beat_level = max(self.beat_level * 0.99, float(beats[i, 0]))
            if self.trace is not None:
                self.trace.append((rows[i] / FPS, beats[i, 0], beats[i, 1], chord[i], after[i]))
        self.chord_now = soften(self.votes)
        self.diary = self.diary[-260:]
        k = 2 * (ready - 1) - first
        self.pitches = ringing[0][max(0, k - 5):k + 2].mean(0)

    @staticmethod
    def _picture(started, ringing, k, flux, block):
        x = np.zeros(78, dtype=np.float32)
        s = np.clip((started[k:k + 2].max(0) - 0.28) / 0.55, 0, 1)
        r = np.clip((ringing[k:k + 2].max(0) - 0.30) / 0.55, 0, 1)
        midi = np.arange(88) + 21
        cell = np.where(midi < 52, 0, np.where(midi < 64, 12, 24)) + midi % 12
        np.maximum.at(x, cell, s)
        np.maximum.at(x, 36 + cell, r)
        x[72] = min(1.5, max(flux[block % len(flux)], flux[(block + 1) % len(flux)]))
        x[73:76] = x[:36].reshape(3, 12).max(1)
        x[76] = (x[36:72].reshape(3, 12).max(0) > 0.25).sum() / 6
        x[77] = min(1.0, x[36:72].sum() / 6)
        return x

    def chord_between(self, start, end):
        """Looking back: which chord was it from start to end? Much surer than guessing live."""
        votes = [v for t, v, _ in self.diary if start <= t < end]
        return int(np.argmax(np.mean(votes, axis=0))) if votes else None

    def notes_between(self, start, end):
        """The notes that started and rang from start to end, in the same form songs are stored."""
        seen = [p for t, _, p in self.diary if start <= t < end]
        if not seen:
            return None
        seen = np.array(seen)
        return np.concatenate([seen[:, :36].max(axis=0), seen[:, 36:72].mean(axis=0)])

    @property
    def heard_until(self):
        """The time (in seconds of input sound) our knowledge runs up to."""
        return self.done / FPS

    def position(self):
        """bpm, time of a recent beat, which beat of the bar it was (0-3), sureness, sureness of beat 1."""
        bpm, place, sure, sure_one = self.clock.read()
        number = int(place)
        return bpm, self.heard_until - (place - number) * 60 / bpm, number, sure, sure_one
