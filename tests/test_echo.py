"""Rubato must not hear itself when it listens through a microphone."""

import numpy as np

from rubato.config import BLOCK
from rubato.echo import EchoCanceller, is_microphone

BLOCKS = 1700            # about 20 seconds


def through_the_room(seed=0):
    """What the band plays, and how the mic hears it: later, quieter, with some room sound."""
    random = np.random.default_rng(seed)
    out = random.normal(0, 0.12, BLOCKS * BLOCK)
    room = random.normal(0, 1, 3000) * np.exp(-np.arange(3000) / 400)
    room = np.concatenate([np.zeros(3900), 0.3 * room / np.sqrt(np.sum(room ** 2))])
    size = 2 ** 21
    heard = np.fft.irfft(np.fft.rfft(out, size) * np.fft.rfft(room, size), size)[:len(out)]
    return out, heard


def clean(mic, out):
    canceller, silence = EchoCanceller(0.09), np.zeros(BLOCK)
    done = []
    for i in range(BLOCKS):
        before = out[(i - 1) * BLOCK:i * BLOCK] if i else silence
        done.append(canceller.clean(mic[i * BLOCK:(i + 1) * BLOCK], before))
    return np.concatenate(done)


def loud(sound):
    return np.sqrt(np.mean(sound[len(sound) // 2:] ** 2))


def test_its_own_sound_disappears():
    out, heard = through_the_room()
    assert loud(clean(heard, out)) < 0.05 * loud(heard)


def test_your_guitar_stays():
    out, heard = through_the_room()
    t = np.arange(len(out)) / 44100
    guitar = 0.03 * sum(np.sin(2 * np.pi * f * t) for f in (110, 220, 277.2, 329.6)) * (0.3 + 0.7 * np.exp(-3 * (t % 0.5)))
    left = clean(heard + guitar, out)
    half = len(left) // 2
    assert np.corrcoef(left[half:], guitar[half:])[0, 1] > 0.9
    assert loud(left) > 0.7 * loud(guitar)


def test_only_microphones_need_it():
    assert is_microphone("MacBook Pro Microphone")
    assert not is_microphone("Scarlett Solo USB")
