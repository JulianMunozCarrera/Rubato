"""A guitar tuner. Finds the pitch of one string."""

import numpy as np

from .config import SAMPLE_RATE

NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def pitch(sound):
    """
    The pitch in Hz, or None if there isn't a clear one.

    A steady note repeats itself. So slide the sound over itself and look for
    the shortest shift where it matches again. That shift is one wave.
    (The YIN method, de Cheveigne and Kawahara, 2002.)
    """
    sound = np.asarray(sound, dtype=np.float64) - np.mean(sound)
    size = len(sound) // 2
    if np.sqrt(np.mean(sound ** 2)) < 0.0015:
        return None
    n = 4 * size
    match = np.fft.irfft(np.fft.rfft(sound, n) * np.conj(np.fft.rfft(sound[:size], n)), n)[:size]
    power = np.concatenate([[0], np.cumsum(sound ** 2)])
    difference = power[size] + power[size:2 * size] - power[:size] - 2 * match
    difference[0] = 1
    difference[1:] *= np.arange(1, size) / np.maximum(np.cumsum(difference[1:]), 1e-12)
    low, high = SAMPLE_RATE // 1000, min(size - 2, SAMPLE_RATE // 60)
    good = np.flatnonzero(difference[low:high] < 0.15)
    if not len(good):
        return None
    i = low + good[0]
    while i + 1 < high and difference[i + 1] < difference[i]:
        i += 1
    a, b, c = difference[i - 1:i + 2]
    return SAMPLE_RATE / (i + 0.5 * (a - c) / (a - 2 * b + c + 1e-12))


def reading(sound):
    """{"note": "E", "octave": 2, "cents": -4}. 0 cents is perfectly in tune, 100 is the next note."""
    hz = pitch(sound)
    if hz is None:
        return None
    exact = 69 + 12 * np.log2(hz / 440)
    note = int(round(exact))
    return {"note": NOTES[note % 12], "octave": note // 12 - 1, "cents": round(100 * (exact - note))}


def strings(pitches, open_strings=(40, 45, 50, 55, 59, 64)):
    """
    Which of the six strings are ringing, 0 to 1 each? Only for the picture.
    pitches: how strongly each piano key sounds. Goes from low to high, one note per string.
    """
    ringing, last = [0.0] * 6, 6
    for key in np.flatnonzero(pitches > 0.3)[::-1]:              # from high to low
        fits = [s for s in range(last) if open_strings[s] <= key + 21]
        if fits:
            last = fits[-1]
            ringing[last] = round(float(pitches[key]), 2)
    return ringing
