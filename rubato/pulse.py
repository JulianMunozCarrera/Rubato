"""Notices when something new starts: a strum, a pick, a slap."""

import numpy as np

from .config import SAMPLE_RATE, BLOCK


class HitMeter:
    """One number per block: how much new sound just started."""

    WINDOW = 1024

    def __init__(self):
        self.buffer = np.zeros(self.WINDOW, dtype=np.float32)
        self.fade = np.hanning(self.WINDOW).astype(np.float32)
        freqs = np.fft.rfftfreq(self.WINDOW, 1 / SAMPLE_RATE)
        edges = np.geomspace(70, 8000, 25)
        self.bands = [(np.searchsorted(freqs, a), max(np.searchsorted(freqs, b), np.searchsorted(freqs, a) + 1))
                      for a, b in zip(edges[:-1], edges[1:])]
        self.before = [np.full(24, -5.6), np.full(24, -5.6)]

    def process(self, block):
        self.buffer[:-BLOCK] = self.buffer[BLOCK:]
        self.buffer[-BLOCK:] = block
        power = np.abs(np.fft.rfft(self.buffer * self.fade)) ** 2 / 65536
        # Logarithm, because ears hear loudness that way. The floor hides hiss.
        now = np.array([max(-5.6, np.log10(power[a:b].mean() + 1e-12)) for a, b in self.bands])
        jump = np.maximum(0, now - np.minimum(self.before[0], self.before[1]))
        self.before = [self.before[1], now]
        return float(jump.mean())
