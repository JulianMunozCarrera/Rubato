"""Your saved takes: list them, listen back, share or delete them."""

import io
import os

import numpy as np
import soundfile as sf

from .config import HOME, SAMPLE_RATE

FOLDER = os.path.join(HOME, "takes")


def path_of(name):
    """The file of a take. Only files that are really in the takes folder."""
    path = os.path.join(FOLDER, os.path.basename(name))
    if os.path.basename(name) != name or not name.endswith(".wav") or not os.path.isfile(path):
        raise ValueError("I can't find that take.")
    return path


def all_takes():
    """Newest first."""
    found = []
    for name in sorted(os.listdir(FOLDER) if os.path.isdir(FOLDER) else [], reverse=True):
        if name.endswith(".wav"):
            try:
                info = sf.info(os.path.join(FOLDER, name))
            except Exception:
                continue
            day, clock, title = (name[:-4].split(" ", 2) + ["", ""])[:3]
            found.append({"name": name, "title": title, "day": day, "time": clock[:5].replace(".", ":"),
                          "seconds": round(info.duration)})
    return found


def mix(name):
    """
    One nice stereo file out of a take. In the take itself you are on the left
    and the band is on the right. Here both are in the middle, equally loud.
    """
    sound, _ = sf.read(path_of(name), dtype="float32", always_2d=True)
    guitar, band = sound[:, 0], sound[:, -1]

    def loudness(x):
        parts = x[:len(x) // 4410 * 4410].reshape(-1, 4410)
        levels = np.sqrt((parts ** 2).mean(axis=1)) if len(parts) else np.zeros(1)
        return float(np.percentile(levels, 85)) + 1e-5
    guitar = guitar * min(30.0, 0.13 / loudness(guitar))
    band = band * min(4.0, 0.13 / loudness(band)) if np.abs(band).max() > 0.01 else band
    both = np.tanh(0.9 * (guitar + band))
    out = io.BytesIO()
    sf.write(out, np.stack([both, both], axis=1), SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return out.getvalue()


def delete(name):
    os.remove(path_of(name))
