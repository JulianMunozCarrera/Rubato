"""
Stops Rubato from hearing itself.

Without an audio interface, the computer's microphone hears the speakers too.
Then the band listens to its own bass, thinks that is you, and follows itself.

But we know exactly what we just played. So we learn how the speakers and the
room change a sound on its way to the microphone, work out what our own sound
must be like by the time it gets there, and subtract it. What is left is you.
Video calls do the same thing. It is called echo cancelling.

The learning part is a Kalman filter, one for each pitch. It learns quickly
when only the band plays, and slows down by itself while you play too.
"""

from collections import deque

import numpy as np

from .config import BLOCK, SAMPLE_RATE

PARTS = 20              # how many blocks of echo we can undo, about 0.23 seconds
STAY = 0.9995           # the room hardly changes
DOUBT = 6.0             # how much to turn down what might still be echo
RATTLE = 0.12           # leftovers quieter than this part of the echo are not you
LEFTOVER = 0.02         # how much echo is typically left after subtracting
MICROPHONES = ("microphone", "macbook", "built-in", "imac", "airpods", "iphone", "webcam", "camera", "headset")


def is_microphone(name):
    """A microphone can hear the speakers. A guitar plugged into an audio interface can't."""
    return any(word in name.lower() for word in MICROPHONES)


def room_check(seconds=2.0):
    """
    A soft "shhh" that rises and falls, with every pitch in it. We play it once,
    so we know the room before the band comes in instead of 20 seconds after.
    """
    size = int(seconds * SAMPLE_RATE) // BLOCK * BLOCK
    spectrum = np.fft.rfft(np.random.default_rng(1).normal(0, 1, size))
    pitch = np.fft.rfftfreq(size, 1 / SAMPLE_RATE)
    sound = np.fft.irfft(spectrum / np.sqrt(np.maximum(pitch, 60)) * (pitch > 40), size)
    swell = np.sin(np.pi * np.arange(size) / size) ** 0.5
    return (0.10 * sound / sound.std() * swell).astype(np.float32)


class EchoCanceller:
    def __init__(self, sound_delay=0.0):
        # With a slow sound card (Bluetooth) our sound comes back late, so start looking later.
        # The margin is wide, because computers often report this delay wrong.
        wait = max(0, int((sound_delay - 0.12) * SAMPLE_RATE / BLOCK))
        self.waiting = deque([np.zeros(BLOCK)] * wait)
        bins = BLOCK + 1
        self.played = np.zeros((PARTS, bins), dtype=np.complex128)    # our last sounds, newest first
        self.room = np.zeros((PARTS, bins), dtype=np.complex128)      # what the room does to them
        fade = np.exp(-np.arange(PARTS) / 6)[:, None]
        self.unsure = 0.1 * fade * np.ones((PARTS, bins))             # how unsure we are about the room
        self.rest = np.full(bins, 1e-3)                               # how loud everything else is
        self.last_out = np.zeros(BLOCK)
        self.last_left = np.zeros(BLOCK)
        self.echo_power = np.zeros(bins)
        self.left_power = np.zeros(bins)
        self.echo_level = 0.0           # how loud our own sound is in the mic
        self.level = 0.0                # how loud the rest is

    def clean(self, mic, out):
        """
        mic: the new block from the microphone.
        out: what we sent to the speakers one block ago.
        Returns the block without our own sound.
        """
        self.waiting.append(np.asarray(out, dtype=np.float64))
        out = self.waiting.popleft()
        self.played = np.roll(self.played, 1, axis=0)
        self.played[0] = np.fft.rfft(np.concatenate([self.last_out, out]))
        self.last_out = out

        echo = np.fft.irfft((self.room * self.played).sum(axis=0))[BLOCK:]
        left = mic - echo
        error = np.fft.rfft(np.concatenate([np.zeros(BLOCK), left]))

        # Learn from what was left over.
        power = np.abs(self.played) ** 2
        self.rest = 0.9 * self.rest + 0.1 * np.abs(error) ** 2
        gain = self.unsure / ((self.unsure * power).sum(axis=0) + 2 * self.rest + 1e-9)
        step = np.fft.irfft(gain * np.conj(self.played) * error, axis=1)
        step[:, BLOCK:] = 0
        self.room = STAY * (self.room + np.fft.rfft(step, axis=1))
        self.unsure = STAY ** 2 * (1 - 0.5 * gain * power) * self.unsure + (1 - STAY ** 2) * np.abs(self.room) ** 2 + 1e-9

        # Small speakers rattle and distort, and that part can't be subtracted.
        # So turn down the pitches where most of the sound was ours anyway.
        both = np.fft.rfft(np.concatenate([self.last_left, left]))
        guess = np.fft.rfft(np.concatenate([np.zeros(BLOCK), echo]))
        self.last_left = left
        self.echo_power = np.maximum(np.abs(guess) ** 2, 0.8 * self.echo_power)
        self.left_power = 0.5 * self.left_power + 0.5 * np.abs(both) ** 2
        mine = LEFTOVER * self.echo_power
        keep = np.clip(1 - DOUBT * mine / (self.left_power + 1e-9), 0.05, 1)
        clean = np.fft.irfft(both * keep)[BLOCK:].astype(np.float32)

        # Next to loud speakers, something this quiet is only their rattle, not you.
        self.echo_level = max(0.98 * self.echo_level, float(np.sqrt(np.mean(echo ** 2))))
        self.level = max(0.97 * self.level, float(np.sqrt(np.mean(clean ** 2))))
        return clean * 0.1 if self.level < RATTLE * self.echo_level else clean

