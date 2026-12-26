"""
Plays real recorded drums and bass (see scripts/build_sounds.py).

Real drummers never hit a drum exactly the same way twice. So every drum has
several recordings, from soft to hard, and we never play the same one twice
in a row. That is most of the difference between "drummer" and "machine".
"""

import json
import os

import numpy as np
import soundfile as sf

from .config import SAMPLE_RATE, BLOCK

SOUNDS = os.path.join(os.path.dirname(__file__), "..", "sounds")
_loaded = {}


def load_sounds():
    """Read the recordings once and share them."""
    if not _loaded:
        drums, _ = sf.read(os.path.join(SOUNDS, "drums.flac"), dtype="float32")
        bass, _ = sf.read(os.path.join(SOUNDS, "bass.flac"), dtype="float32")
        for name, (start, length) in json.load(open(os.path.join(SOUNDS, "index.json"))).items():
            tape = bass if name.startswith(("bass", "mute")) else drums
            _loaded[name] = tape[start:start + length]
    return _loaded


class Tape:
    """Upcoming audio. We drop sounds onto it ahead of time and read it block by block."""

    def __init__(self, seconds=6):
        self.audio = np.zeros((int(seconds * SAMPLE_RATE / BLOCK) * BLOCK, 2), dtype=np.float32)
        self.position = 0

    def add(self, at_sample, sound, gain):
        offset = max(0, int(at_sample) - self.position)
        size = len(self.audio)
        length = min(len(sound), size - offset)
        if length <= 0:
            return
        # The tape is a loop, so a long sound can wrap around to the front.
        start = (self.position + offset) % size
        first = min(length, size - start)
        self.audio[start:start + first] += gain * sound[:first]
        if length > first:
            self.audio[:length - first] += gain * sound[first:length]

    def read(self):
        start = self.position % len(self.audio)
        out = self.audio[start:start + BLOCK].copy()
        self.audio[start:start + BLOCK] = 0
        self.position += BLOCK
        return out


class RealDrums:
    def __init__(self, seed=0):
        sounds = load_sounds()
        self.kit = {}
        for name in sorted(sounds):
            if name.startswith(("bass", "mute")):
                continue
            drum, level, _ = name.split("_")
            self.kit.setdefault(drum, {}).setdefault(int(level), []).append(sounds[name])
        self.tape = Tape()
        self.random = np.random.default_rng(seed)
        self.last = {}
        self.hat_ringing = None  # an open hi-hat that still needs closing

    def hit(self, at_sample, drum, power):
        """power: 0 = barely touch it, 1 = as hard as you can."""
        layers = self.kit[drum]
        level = min(len(layers) - 1, int(power * len(layers)))
        choices = layers[level]
        pick = int(self.random.integers(len(choices)))
        if len(choices) > 1 and self.last.get((drum, level)) == pick:
            pick = (pick + 1) % len(choices)
        self.last[(drum, level)] = pick
        sound = choices[pick]
        gain = 0.55 + 0.45 * power

        if drum in ("hat", "pedal", "half", "open"):
            # Closing the hi-hat stops the open sound, like a real foot would.
            self._choke(at_sample)
            if drum in ("open", "half"):
                self.hat_ringing = (int(at_sample), sound, gain)
        self.tape.add(at_sample, sound, gain)

    def _choke(self, at_sample):
        if self.hat_ringing is None:
            return
        started, sound, gain = self.hat_ringing
        self.hat_ringing = None
        played = int(at_sample) - max(started, 0)
        rest = sound[max(0, played):]
        if played <= 0 or len(rest) == 0:
            return
        fade = 1 - np.exp(-np.arange(len(rest)) / (0.012 * SAMPLE_RATE))
        self.tape.add(at_sample, rest * fade[:, None].astype(np.float32), -gain)

    def render(self):
        return self.tape.read()


class RealBass:
    """A real Jazz Bass. One note at a time, with a short fade so nothing clicks."""

    LOW, HIGH = 28, 47

    def __init__(self, seed=0):
        self.sounds = load_sounds()
        self.events = []
        self.position = 0
        self.voices = []  # [sound, place in it, gain, fade per sample]
        self.turn = 0

    def note_on(self, at_sample, midi, power=0.8):
        self.events.append((int(at_sample), int(midi), power))

    def note_off(self, at_sample):
        self.events.append((int(at_sample), None, 0))

    def mute(self, at_sample, midi, power=0.5):
        """A dead note: the string is touched, so you hear a thump and no pitch."""
        self.events.append((int(at_sample), -int(midi), power))

    def _sound(self, midi, power):
        self.turn ^= 1    # swap between two recordings of the same note
        return self.sounds[f"bass_{midi}_{1 if power > 0.72 else 0}_{self.turn}"]

    def render(self):
        self.events.sort(key=lambda e: e[0])
        out = np.zeros(BLOCK, dtype=np.float32)
        end = self.position + BLOCK
        start = 0
        while self.events and self.events[0][0] < end:
            when, midi, power = self.events.pop(0)
            stop = max(start, when - self.position)
            self._mix(out, start, stop)
            start = stop
            for voice in self.voices:
                voice[3] = 0.9985  # let the old note go in about 20 ms, like lifting a finger
            if midi is not None:
                sound = self.sounds[f"mute_{-midi}_0_0"] if midi < 0 else self._sound(midi, power)
                self.voices.append([sound, 0, 0.6 + 0.5 * power, 1.0])
        self._mix(out, start, BLOCK)
        self.position = end
        return np.repeat(out[:, None], 2, axis=1)

    def _mix(self, out, start, stop):
        count = stop - start
        if count <= 0:
            return
        alive = []
        for voice in self.voices:
            sound, place, gain, fade = voice
            part = sound[place:place + count]
            if len(part):
                shape = gain * (fade ** np.arange(1, len(part) + 1) if fade < 1 else 1.0)
                out[start:start + len(part)] += part * shape
                voice[1] += count
                voice[2] = gain * fade ** count
                if voice[2] > 1e-3 and voice[1] < len(sound):
                    alive.append(voice)
        self.voices = alive


def soft_limit(audio):
    """Stops loud moments from crackling. Quiet audio is not touched."""
    size = np.abs(audio)
    return np.where(size > 0.7, np.sign(audio) * (0.7 + 0.3 * np.tanh((size - 0.7) / 0.3)), audio).astype(np.float32)
