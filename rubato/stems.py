"""
Splits a song you own into drums, bass, vocals and everything else (the guitars).

The three networks are "KUIELab-MDX-Net", which came out of the
2021 Music Demixing Challenge. Each one looks at a picture of the sound and
answers: which part of this is the drums (or the bass, or the singer)?
What is left over after taking those three out is mostly guitar.

Everything runs on this computer. The songs never leave it.
"""

import os
import subprocess

import numpy as np

from .config import HOME

FOLDER = os.path.join(HOME, "models")
SOURCE = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/"
HOP, BINS = 1024, 2048
# How finely each network looks at pitch. Low notes need a longer look.
NETWORKS = {"drums": 4096, "bass": 16384, "vocals": 6144}
NAMES = ("drums", "bass", "vocals", "guitar")


def model_file(name):
    """The networks are 30 MB each, so they are fetched once, the first time you need them."""
    os.makedirs(FOLDER, exist_ok=True)
    path = os.path.join(FOLDER, f"kuielab_a_{name}.onnx")
    if not os.path.exists(path):
        print(f"Getting the {name} splitter (30 MB, only this once)...", flush=True)
        # curl comes with every Mac. Python's own download often fails there on certificates.
        got = subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", path + ".part", SOURCE + os.path.basename(path)])
        if got.returncode:
            raise SystemExit("I couldn't download the song splitter. Check your internet and try again.")
        os.replace(path + ".part", path)
    return path


def to_picture(audio, size, window):
    """Sound (2, samples) to the network's picture (4, bins, frames)."""
    padded = np.pad(audio, ((0, 0), (size // 2, size // 2)), mode="reflect")
    count = (padded.shape[1] - size) // HOP + 1
    spots = np.arange(count)[:, None] * HOP + np.arange(size)
    spectrum = np.fft.rfft(padded[:, spots] * window, axis=2)[:, :, :BINS].transpose(0, 2, 1)
    return np.stack([spectrum[0].real, spectrum[0].imag, spectrum[1].real, spectrum[1].imag]).astype(np.float32)


def to_sound(picture, size, window):
    """And back again."""
    count = picture.shape[2]
    full = np.zeros((2, count, size // 2 + 1), dtype=np.complex64)
    full[0, :, :BINS] = (picture[0] + 1j * picture[1]).T
    full[1, :, :BINS] = (picture[2] + 1j * picture[3]).T
    pieces = np.fft.irfft(full, size, axis=2) * window
    out = np.zeros((2, size + HOP * (count - 1)))
    weight = np.zeros(out.shape[1])
    for i in range(count):
        out[:, i * HOP:i * HOP + size] += pieces[:, i]
        weight[i * HOP:i * HOP + size] += window ** 2
    return (out / np.maximum(weight, 1e-8))[:, size // 2:-(size // 2)].astype(np.float32)


def split(audio, tell=print):
    """audio: (samples, 2) at 44100. Returns {name: (samples, 2)}. They add up to the song again."""
    import onnxruntime
    audio = np.asarray(audio, dtype=np.float32).T
    total = audio.shape[1]
    parts = {}
    for name, size in NETWORKS.items():
        net = onnxruntime.InferenceSession(model_file(name), providers=["CPUExecutionProvider"])
        frames = net.get_inputs()[0].shape[3]
        window = np.hanning(size + 1)[:-1].astype(np.float32)
        length = HOP * (frames - 1)
        edge = max(size // 2, 8192)          # the ends of each piece are less good, so blend them
        step = length - 2 * edge
        padded = np.pad(audio, ((0, 0), (edge, edge + length)))
        fade = np.ones(length, dtype=np.float32)
        ramp = np.linspace(0, 1, 2 * edge, dtype=np.float32)
        fade[:2 * edge], fade[-2 * edge:] = ramp, ramp[::-1]
        out, weight = np.zeros_like(padded), np.full(padded.shape[1], 1e-6, dtype=np.float32)
        starts = list(range(0, total + edge, step))
        for i, start in enumerate(starts):
            piece = padded[:, start:start + length]
            if piece.shape[1] < length:
                piece = np.pad(piece, ((0, 0), (0, length - piece.shape[1])))
            picture = to_picture(piece, size, window)
            picture[:, :3] = 0
            answer = to_sound(net.run(None, {"input": picture[None]})[0][0], size, window)
            end = min(out.shape[1], start + length)
            out[:, start:end] += (answer * fade)[:, :end - start]
            weight[start:end] += fade[:end - start]
            tell(f"Taking out the {name}: {100 * (i + 1) // len(starts)}%")
        parts[name] = (out / weight)[:, edge:edge + total]
    parts["guitar"] = audio - parts["drums"] - parts["bass"] - parts["vocals"]
    return {name: sound.T for name, sound in parts.items()}
