"""
Builds sounds/, the real drum and bass recordings Rubato plays.

You don't need to run this, the finished file is already in the repo.
It is here so you can see where the sounds came from.

Both packs are CC0 (free for anyone to use):
  drums: https://github.com/sfzinstruments/virtuosity_drums
  bass:  https://github.com/sfzinstruments/karoryfer.black-and-blue-basses

    python scripts/build_sounds.py DRUMS_FOLDER BASS_FOLDER
"""

import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

RATE = 44100

# How much of each microphone goes into the mix: (close mic, overhead, room)
MIX = {"kick": ("kickmic", 1.0, 0.35, 0.25), "snare": ("snaremic", 0.8, 0.6, 0.3),
       "hh": ("mid", 0.5, 1.0, 0.15), "ride": ("mid", 0.3, 1.0, 0.2),
       "crash": ("mid", 0.3, 1.0, 0.3), "htom": ("mid", 0.7, 0.8, 0.3), "ltom": ("mid", 0.7, 0.8, 0.3)}

# name in Rubato: (folder, file names from soft to hard, seconds to keep)
DRUMS = {
    "kick": ("kick", [[f"kick_snon_vl{v}_rr{r}" for r in (1, 2, 3)] for v in (2, 3, 4)], 0.7),
    "snare": ("snare", [[f"snare_center_vl{v}" for v in g] for g in ((12, 16), (20, 23), (26, 28, 30), (32, 33, 34), (35, 36))], 0.7),
    "ghost": ("snare", [[f"snare_center_vl{v}" for v in (2, 3, 4)]], 0.3),
    "rim": ("snare", [[f"snare_rimshot_vl{v}" for v in (10, 11, 12)]], 0.7),
    "stick": ("snare", [[f"snare_crossstick_vl{v}" for v in (8, 10, 12)]], 0.4),
    "hat": ("hh", [[f"hh_closed_vl{v}_rr{r}" for r in (1, 2, 3, 4)] for v in (1, 2, 3, 4)], 0.3),
    "half": ("hh", [[f"hh_half_vl{v}_rr{r}" for r in (1, 2)] for v in (2, 3, 4)], 0.8),
    "open": ("hh", [[f"hh_open_vl{v}_rr{r}" for r in (1, 2)] for v in (2, 3, 4)], 1.2),
    "pedal": ("hh", [[f"hh_pedal_vl2_rr{r}" for r in (1, 2)]], 0.3),
    "ride": ("ride", [[f"ride_ride_vl{v}_rr{r}" for r in (1, 2, 3)] for v in (1, 2, 3)], 1.6),
    "bell": ("ride", [[f"ride_bell_vl{v}_rr1" for v in (2, 3)]], 1.6),
    "crash": ("crash", [[f"crash_crash_vl{v}_rr{r}" for r in (1, 2)] for v in (2, 3)], 3.0),
    "tom1": ("htom", [[f"htom_center_vl{v}"] for v in (9, 12, 16)], 0.9),
    "tom2": ("ltom", [[f"ltom_center_vl{v}"] for v in (9, 12, 16)], 1.1),
}
PEAK = {"kick": 0.8, "snare": 0.85, "ghost": 0.2, "rim": 0.9, "stick": 0.5, "hat": 0.3, "half": 0.42, "open": 0.45,
        "pedal": 0.14, "ride": 0.34, "bell": 0.42, "crash": 0.65, "tom1": 0.8, "tom2": 0.85}
BASS_NAMES = "c db d eb e f gb g ab a bb b".split()   # note 28 is the low E, called e2 in this pack


def read(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    return audio if rate == RATE else resample_poly(audio, RATE // 300, rate // 300, axis=0).astype(np.float32)


def shape(audio, name):
    """
    Make the low sounds come through on small speakers.

    A laptop can't play deep bass at all, so a raw kick drum just disappears.
    We trim the deepest part and add grit: gentle distortion creates higher
    overtones, and your ear fills in the low note by itself.
    """
    def keep(kind, hz):
        return sosfilt(butter(2, hz, kind, fs=RATE, output="sos"), audio, axis=0)

    size = np.abs(audio).max()
    if name == "kick":
        body = 0.45 * keep("low", 110) + 1.3 * keep("high", 110) + 2.2 * keep("high", 1800)
        body = body / np.abs(body).max()
        return (np.tanh(3.0 * body) / np.tanh(3.0) * size).astype(np.float32)
    if name in ("tom1", "tom2"):
        body = audio + 1.2 * keep("high", 900)
        body = body / np.abs(body).max()
        return (np.tanh(1.8 * body) * size).astype(np.float32)
    if name in ("snare", "rim"):
        return (audio + 0.7 * keep("high", 2500)).astype(np.float32)
    return audio


def finish(audio, seconds, peak):
    """Trim the start, fade the end, set the loudness, store as small whole numbers."""
    size = np.abs(audio).max(axis=1)
    start = max(0, int(np.argmax(size > 0.08 * size.max())) - 30)
    audio = audio[start:start + int(seconds * RATE)].copy()
    fade = min(len(audio) // 3, int(0.25 * seconds * RATE))
    audio[-fade:] *= np.linspace(1, 0, fade)[:, None] ** 2
    return (audio * peak / np.abs(audio).max() * 32767).astype(np.int16)


def finish_bass(audio, seconds, loudness):
    audio = audio.mean(axis=1, keepdims=True)
    audio = sosfilt(butter(2, 32, "high", fs=RATE, output="sos"), audio, axis=0)
    audio = audio + 0.35 * sosfilt(butter(1, [500, 2200], "band", fs=RATE, output="sos"), audio, axis=0)
    size = np.abs(audio[:, 0])
    start = max(0, int(np.argmax(size > 0.1 * size.max())) - 60)
    audio = audio[start:start + int(seconds * RATE)].copy()
    audio[:40] *= np.linspace(0, 1, 40)[:, None]
    fade = int(0.3 * len(audio))
    audio[-fade:] *= np.linspace(1, 0, fade)[:, None] ** 2
    # Same loudness for every note, so the line is even like a good player's.
    level = np.sqrt((audio[:int(0.35 * RATE)] ** 2).mean())
    audio *= min(loudness / level, 0.95 / np.abs(audio).max())
    return (audio * 32767).astype(np.int16)


def main():
    drums, bass = sys.argv[1], sys.argv[2]
    out = {}
    for name, (folder, layers, seconds) in DRUMS.items():
        close, a, b, c = MIX[folder]
        for level, files in enumerate(layers):
            loud = 0.45 + 0.55 * (level + 1) / len(layers)
            for i, f in enumerate(files):
                parts = [g * read(os.path.join(drums, "Samples", mic, folder, f"{mic}_{f}.flac"))
                         for mic, g in ((close, a), ("oh", b), ("room", c))]
                n = min(len(p) for p in parts)
                out[f"{name}_{level}_{i}"] = finish(shape(sum(p[:n] for p in parts), name), seconds, PEAK[name] * loud)
    # The bass gets no tricks, only a tiny bit of tone. Every note is a real
    # recording, so nothing is stretched.
    folder = os.path.join(bass, "Samples", "darkblack")
    for midi in range(28, 48):
        name = f"darkblack_{BASS_NAMES[midi % 12]}{midi // 12}"
        for level, power in enumerate(("mf", "f")):
            for i in range(2):
                out[f"bass_{midi}_{level}_{i}"] = finish_bass(read(os.path.join(folder, "reg", f"{name}_{power}_rr{i + 1}.wav")), 2.0, 0.17)
        out[f"mute_{midi}_0_0"] = finish_bass(read(os.path.join(folder, "ghost", f"{name}_ghost_f_rr1.wav")), 0.2, 0.05)

    place, index = {1: 0, 2: 0}, {}
    tape = {1: [], 2: []}
    for name, audio in out.items():
        sides = audio.shape[1]
        index[name] = [place[sides], len(audio)]
        place[sides] += len(audio)
        tape[sides].append(audio)
    where = os.path.join(os.path.dirname(__file__), "..", "sounds")
    sf.write(os.path.join(where, "drums.flac"), np.concatenate(tape[2]), RATE)
    sf.write(os.path.join(where, "bass.flac"), np.concatenate(tape[1]), RATE)
    json.dump(index, open(os.path.join(where, "index.json"), "w"))
    print(len(out), "sounds")


if __name__ == "__main__":
    main()
