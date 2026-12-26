"""
Trains the "ears": the network that hears beats, bars and chords.

The idea:
  1. Take 909 real pop songs (POP909). We know every beat, bar and chord.
  2. Replay each one as a guitarist would: strums, picking, riffs, power
     chords, solos. Loose timing, missed notes, speeding up, slowing down.
  3. Describe it the way Spotify's Basic Pitch would hear it: which notes
     just started, and which are still ringing.
  4. Train a small network to answer four questions, many times a second:
     Is this a beat? Is this beat 1? Which chord is this? Which chord is next?

It only ever looks at the past, because live there is no future to look at.

    git clone https://github.com/music-x-lab/POP909-Dataset data/POP909-Dataset
    python scripts/train_ears.py --data data/POP909-Dataset/POP909
"""

import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

FPS = 22050 / 256 / 2          # about 43 pictures of the sound per second
FEATURES = 78
NOTE_NUMBER = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
NO_CHORD = 24


# ---------------------------------------------------------------- the songs

def read_chord(label):
    if label == "N":
        return NO_CHORD
    name, kind = label.split(":")
    root = (NOTE_NUMBER[name[0]] + name.count("#") - name.count("b")) % 12
    return root + (12 if kind.startswith(("min", "dim", "hdim")) else 0)


def load_songs(folder, cache):
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    import pretty_midi
    songs = []
    for path in sorted(glob.glob(os.path.join(folder, "*/"))):
        number = os.path.basename(path.rstrip("/"))
        beats = np.loadtxt(os.path.join(path, "beat_midi.txt"))
        ones = np.where(beats[:, 2] > 0)[0]
        if len(ones) < 8 or np.mean(np.diff(ones) == 4) < 0.95:
            continue  # only songs in 4/4
        times = beats[:, 0]
        spans = [line.split() for line in open(os.path.join(path, "chord_midi.txt"))]
        spans = [(float(a), float(b), read_chord(c)) for a, b, c in spans]
        chords = np.full(len(times), NO_CHORD)
        for i, t in enumerate(times):
            for a, b, c in spans:
                if a - 0.05 <= t < b - 0.05:
                    chords[i] = c
                    break
        midi = pretty_midi.PrettyMIDI(os.path.join(path, number + ".mid"))
        spots = np.arange(len(times))
        tracks = {}
        for part in midi.instruments:
            notes = [(np.interp(n.start, times, spots), np.interp(n.end, times, spots), n.pitch) for n in part.notes
                     if times[0] <= n.start < times[-1]]
            tracks[part.name.strip().upper()] = np.array(notes, dtype=np.float32).reshape(-1, 3)
        first = int(ones[0])
        songs.append({"id": number, "chords": chords[first:], "first": first,
                      "melody": tracks.get("MELODY", np.zeros((0, 3))) - [first, first, 0],
                      "piano": tracks.get("PIANO", np.zeros((0, 3))) - [first, first, 0]})
    pickle.dump(songs, open(cache, "wb"))
    return songs


# ---------------------------------------------------------------- the guitarist

STRUMS = ["D...D...D...D...", "D...D.U.D...D.U.", "D...D.U...U.D.U.", "D.D.D.D.D.D.D.D.", "D.....U...U.D...", "D...............",
          "D.......D.......", "D..D..D...D.D...", "D.DUD.DUD.DUD.DU", "D...D...D.U.D.U.", "..D...D...D...D.", "D.....D.....D...",
          "D.......D.....U.", "D...xDU.xU.UxDU.", "D..xD..xD..xD..x", "D.D.U.D.U.U.D.U."]
FUNKY = ["D..U..D...U.D...", "DU.UD.xUDx.UD.x.", "x.D.x.DUx.D.x.DU"]
RIFFS = [((0, 0), (2, 0), (4, 3), (6, 0), (8, 5), (10, 3), (12, 0), (14, 10)), ((0, 0), (3, 0), (6, 3), (8, 5), (11, 3), (14, 0)),
         ((0, 0), (4, 7), (6, 5), (8, 3), (12, 0)), ((0, 0), (2, 0), (4, 12), (6, 0), (8, 10), (10, 0), (12, 7), (14, 5))]


def shape_for(chord, rng, fancy=True):
    """Which notes ring when a guitarist grabs this chord."""
    root, minor = chord % 12, chord >= 12
    low = 40 + (root - 4) % 12
    tones = [0, 3 if minor else 4, 7]
    if fancy and rng.random() < 0.3:
        tones.append([10, 11, 14, 10][rng.integers(4)] if not minor else [10, 10, 14, 5][rng.integers(4)])
    allowed = {(root + t) % 12 for t in tones}
    notes = [low]
    if rng.random() < 0.12:       # slash chord: another note at the bottom
        notes = [40 + (root + tones[rng.integers(1, 3)] - 4) % 12]
    at = notes[0] + rng.integers(3, 8)
    top = rng.integers(59, 72)
    while at <= top and len(notes) < 6:
        if at % 12 in allowed:
            notes.append(int(at))
            at += rng.integers(2, 6)
        else:
            at += 1
    return notes


def perform(song, start_bar, bars, rng):
    """Play some bars as guitar. Returns notes as (beat, length in beats, pitch, power)."""
    out, ringing_style = [], None
    chords = song["chords"]
    style = None
    ring = rng.random() < 0.5
    loop = rng.integers(1, 3) * 4 if rng.random() < 0.45 else None  # often guitarists loop a few bars
    half = rng.random() < 0.15   # two song beats per real beat
    used = np.full(bars * 4 + 4, NO_CHORD)
    for i in range(len(used)):
        j = i % (loop * 4) if loop else i
        k = start_bar * 4 + (j * 2 if half else j)
        used[i] = chords[k] if k < len(chords) else NO_CHORD
    # Many songs change chord just BEFORE the beat ("pushing" it). So from here
    # we count in half beats, and move some changes half a beat early. The same
    # spot in the loop always gets pushed, like in a real riff.
    halves = np.repeat(used, 2)
    push = rng.uniform(0.2, 0.9) if rng.random() < 0.5 else 0.0
    pushed = rng.random(loop * 4 if loop else 16) < push
    for i in range(1, len(used)):
        if used[i] != used[i - 1] and pushed[i % len(pushed)]:
            halves[2 * i - 1] = used[i]
    for bar in range(bars):
        if style is None or rng.random() < 0.16:
            style = rng.choice(["strum", "funk", "pick", "hold", "piano", "power", "riff", "solo", "free"],
                               p=[0.26, 0.04, 0.17, 0.08, 0.13, 0.08, 0.05, 0.13, 0.06])
            strum = (STRUMS if style != "funk" else FUNKY)[rng.integers(len(STRUMS) if style != "funk" else len(FUNKY))]
            order = rng.permutation(6)
            speed = rng.choice([2, 4], p=[0.65, 0.35])
            riff = RIFFS[rng.integers(len(RIFFS))]
        b0 = bar * 4
        if rng.random() < 0.02:
            continue
        now = lambda step: halves[2 * b0 + step // 2]
        new = lambda step: step % 2 == 0 and (step == 0 or now(step) != halves[2 * b0 + step // 2 - 1])
        held = {}
        def grab(step):
            beat = 2 * b0 + step // 2
            while beat > 2 * b0 and halves[beat] == halves[beat - 1]:
                beat -= 1
            if beat not in held:
                held[beat] = shape_for(halves[beat], rng) if halves[beat] != NO_CHORD else []
            return held[beat]
        if style in ("strum", "funk", "hold"):
            line = strum if style != "hold" else "".join(
                "D" if new(s) else "." for s in range(16))
            hits = [s for s in range(16) if line[s] != "."]
            for s in range(2, 16, 2):      # a change nearly always gets a strum
                if new(s) and s not in hits and rng.random() < 0.9:
                    hits.append(s)
            hits = sorted(set(hits))
            for n, s in enumerate(hits):
                notes = grab(s)
                kind = line[s] if line[s] != "." else "D"
                gap = ((hits[n + 1] if n + 1 < len(hits) else 16) - s) / 4
                if kind == "x":
                    out += [(b0 + s / 4, 0.05, p, 0.25) for p in notes[:3]]
                    continue
                picked = notes if kind == "D" else notes[-(rng.integers(2, 5)):]
                if kind == "D" and rng.random() < 0.25 and s % 8:
                    picked = notes[1:]
                power = (1.0 if s % 4 == 0 else 0.75) * rng.uniform(0.7, 1.0)
                for i, p in enumerate(picked):
                    out.append((b0 + s / 4 + i * 0.012, gap * (1.0 if ring else rng.uniform(0.5, 1)), p, power))
        elif style == "pick":
            for s in range(0, 16, 4 // speed):
                notes = grab(s)
                if not notes or rng.random() < 0.08:
                    continue
                change = new(s)
                if change or s % 8 == 0:
                    out.append((b0 + s / 4, 2.0, notes[0], rng.uniform(0.8, 1)))
                    if rng.random() < 0.35:
                        out.append((b0 + s / 4, 1.5, notes[-1], 0.8))
                else:
                    out.append((b0 + s / 4, 1.2, notes[order[(s // (4 // speed)) % 6] % len(notes)], rng.uniform(0.5, 0.9)))
        elif style == "power":
            for s in range(0, 16, 2):
                c = now(s)
                if c == NO_CHORD or (rng.random() < 0.15 and s % 4):
                    continue
                low = 40 + (c % 12 - 4) % 12
                for p in (low, low + 7, low + 12):
                    out.append((b0 + s / 4, 0.4, p, 1.0 if s % 4 == 0 else 0.8))
        elif style == "riff":
            for s, step in riff:
                c = now(s)
                if c != NO_CHORD:
                    out.append((b0 + s / 4, 0.4, 40 + (c % 12 - 4) % 12 + step, 1.0 if s % 4 == 0 else 0.8))
        elif style == "piano":
            a = (start_bar + (bar % loop if loop else bar)) * 4
            part = song["piano"]
            if half:
                continue
            for on, off, p in part[(part[:, 0] >= a - 0.1) & (part[:, 0] < a + 3.9)]:
                p = int(p)
                while p < 40: p += 12
                while p > 79: p -= 12
                out.append((b0 + on - a, min(2.0, off - on), p, rng.uniform(0.6, 1)))
        elif style == "solo":
            part = song["melody"]
            a = (start_bar + bar) * 4
            mine = part[(part[:, 0] >= a - 0.1) & (part[:, 0] < a + 3.9)]
            if len(mine) > 3 and rng.random() < 0.5:
                for on, off, p in mine:
                    out.append((b0 + on - a, off - on, int(p), rng.uniform(0.6, 1)))
            else:
                key = used[b0] if used[b0] != NO_CHORD else 0
                scale = np.array([0, 3, 5, 7, 10]) if key >= 12 else np.array([0, 2, 4, 7, 9])
                s, at = 0.0, rng.integers(0, 10)
                while s < 4:
                    long = rng.choice([0.25, 0.5, 1 / 3, 1.0, 1.5], p=[0.3, 0.35, 0.1, 0.15, 0.1])
                    at = int(np.clip(at + rng.integers(-2, 3), 0, 12))
                    if rng.random() < 0.88:
                        out.append((b0 + s, long, 52 + (key % 12 - 4) % 12 + scale[at % 5] + 12 * (at // 5), rng.uniform(0.6, 1)))
                    s += long
        elif style == "free":     # a strum, then little fills around the chord
            notes = grab(0)
            for i, p in enumerate(notes):
                out.append((b0 + i * 0.012, 2.0, p, 1.0))
            for s in range(3, 16):
                notes = grab(s)
                if new(s):
                    out += [(b0 + s / 4 + i * 0.012, 1.5, p, 1.0) for i, p in enumerate(notes)]
                elif notes and rng.random() < 0.38:
                    out.append((b0 + s / 4, 0.7, notes[rng.integers(len(notes))] + rng.choice([0, 0, 0, 2, -2, 12]), rng.uniform(0.4, 0.8)))
    return np.array(out, dtype=np.float32).reshape(-1, 4), halves


# ---------------------------------------------------------------- what the ears receive

def register(pitch):
    return 0 if pitch < 52 else 1 if pitch < 64 else 2


def picture(notes, beat_time, frames, rng):
    """Turn played notes into the same numbers Basic Pitch gives us live, mistakes included."""
    x = np.zeros((frames, FEATURES), dtype=np.float32)
    hits = np.zeros(frames, dtype=np.float32)
    miss, ghost = rng.uniform(0.03, 0.2), rng.uniform(0.0, 0.12)
    sloppy = rng.uniform(0.004, 0.024)
    swing = rng.uniform(0, 0.12) if rng.random() < 0.2 else 0.0
    spots = np.arange(len(beat_time))
    if len(notes):
        beat = notes[:, 0].copy()
        inside = beat % 1.0
        beat += np.where(np.abs(inside - 0.5) < 0.05, swing, 0)
        # Notes of one strum move together, like a real hand.
        group = np.round(beat * 12).astype(int)
        names, back = np.unique(group, return_inverse=True)
        at = np.interp(beat, spots, beat_time) + rng.normal(0, sloppy, len(names))[back]
        end = np.interp(np.minimum(beat + notes[:, 1], spots[-1]), spots, beat_time)
        for t, e, p, power in zip(at, end, notes[:, 2].astype(int), notes[:, 3]):
            f = int(round(t * FPS))
            if f < 0 or f >= frames:
                continue
            hits[f] += power
            if rng.random() < 0.1 * ghost * 10:
                p += int(rng.choice([12, 12, -12, 19, 7]))
            cell = register(p) * 12 + p % 12
            if rng.random() > miss:
                v = np.clip(power * rng.uniform(0.35, 0.95), 0, 1)
                x[f, cell] = max(x[f, cell], v)
                for g in (f - 1, f + 1):
                    if 0 <= g < frames:
                        x[g, cell] = max(x[g, cell], 0.45 * v)
            if rng.random() > 0.5 * miss:
                n = max(2, int((max(e - t, 0.08)) * FPS))
                fade = np.clip(power * rng.uniform(0.6, 1.1), 0, 1) * np.exp(-np.arange(n) / (FPS * rng.uniform(0.6, 2.5)))
                part = x[f:f + n, 36 + cell]
                np.maximum(part, fade[:len(part)], out=part)
    # Little false alarms.
    for _ in range(rng.poisson(frames / FPS * rng.uniform(0, 4))):
        f = rng.integers(frames)
        x[f, rng.integers(36)] = rng.uniform(0.1, 0.5)
    hits = np.sqrt(np.minimum(hits, 6) / 6) * rng.uniform(0.7, 1.2)
    blur = np.convolve(hits, [0.15, 1.0, 0.25])[1:frames + 1]
    blur = np.roll(blur, rng.integers(0, 2)) * rng.uniform(0.6, 1.2)
    x[:, 72] = np.clip(blur + np.abs(rng.normal(0.05, 0.06, frames)), 0, 1.5)
    x[:, 73:76] = x[:, :36].reshape(frames, 3, 12).max(axis=2)
    ringing = (x[:, 36:72].reshape(frames, 3, 12).max(axis=1) > 0.25).sum(axis=1)
    x[:, 76] = ringing / 6
    x[:, 77] = np.minimum(1, x[:, 36:72].sum(axis=1) / 6)
    return x


def make_example(songs, frames, rng):
    song = songs[rng.integers(len(songs))]
    # Pick a tempo. Songs can be played faster or slower than the original.
    bpm = float(np.exp(rng.normal(np.log(92), 0.3)))
    bpm = float(np.clip(bpm, 54, 176))
    seconds = frames / FPS
    bars = int(np.ceil(seconds * bpm / 240 * 1.25)) + 3
    total = len(song["chords"]) // 4
    start = int(rng.integers(0, max(1, total - bars)))
    notes, used = perform(song, start, bars, rng)
    # People drift: a slow random walk, and sometimes a real speed change.
    n = bars * 4 + 2
    drift = np.cumsum(rng.normal(0, rng.uniform(0.001, 0.012), n))
    drift -= 0.05 * np.arange(n) / n * drift[-1]
    if rng.random() < 0.15:
        a, b = sorted(rng.integers(0, n, 2))
        drift += np.interp(np.arange(n), [a, b + 1], [0, rng.uniform(-0.25, 0.25)])
    gaps = 60 / bpm * np.exp(np.clip(drift, -0.35, 0.35)) * np.exp(rng.normal(0, rng.uniform(0, 0.015), n))
    offset = rng.uniform(0, 2.0) if rng.random() < 0.5 else -rng.uniform(0, 4) * 60 / bpm
    beat_time = offset + np.concatenate([[0], np.cumsum(gaps)])
    x = picture(notes, beat_time, frames, rng)

    beat, one = np.zeros(frames, np.float32), np.zeros(frames, np.float32)
    chord, after = np.full(frames, NO_CHORD), np.full(frames, NO_CHORD)
    for i, t in enumerate(beat_time[:-1]):
        f, g = int(round(t * FPS)), int(round(beat_time[i + 1] * FPS))
        for shift, value in ((-1, 0.4), (0, 1.0), (1, 0.4)):
            if 0 <= f + shift < frames:
                beat[f + shift] = max(beat[f + shift], value)
                if i % 4 == 0:
                    one[f + shift] = max(one[f + shift], value)
        a, b = max(0, f), max(0, min(frames, g))
        middle = max(0, min(frames, (f + g) // 2))
        chord[a:middle], chord[middle:b] = used[2 * i], used[2 * i + 1]
        after[a:b] = used[2 * i + 2]
    # Any key: turn the wheel of 12 notes.
    turn = int(rng.integers(12))
    for part in range(6):
        x[:, part * 12:(part + 1) * 12] = np.roll(x[:, part * 12:(part + 1) * 12], turn, axis=1)
    def move(c):
        return np.where(c == NO_CHORD, c, (c % 12 + turn) % 12 + 12 * (c // 12))
    return x, beat, one, move(chord), move(after)


# ---------------------------------------------------------------- the network

def build():
    import torch
    import torch.nn as nn

    class Ears(nn.Module):
        SIZE = 128

        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(FEATURES, 128), nn.ReLU(), nn.Dropout(0.1))
            self.gru = nn.GRU(128, self.SIZE, 2, batch_first=True, dropout=0.15)
            self.beats = nn.Linear(self.SIZE, 2)
            self.chord = nn.Linear(self.SIZE, 25)
            self.next = nn.Linear(self.SIZE, 25)

        def forward(self, x, memory=None):
            y, memory = self.gru(self.inp(x), memory)
            return self.beats(y), self.chord(y), self.next(y), memory
    return Ears()


def main():
    import torch
    import torch.nn.functional as F

    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--cache", default="/tmp/pop909.pkl")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--frames", type=int, default=690)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "models"))
    p.add_argument("--rate", type=float, default=2e-3)
    p.add_argument("--resume", default=None)
    args = p.parse_args()

    songs = load_songs(args.data, args.cache)
    hold = [s for i, s in enumerate(songs) if i % 10 == 0]   # never trained on
    train = [s for i, s in enumerate(songs) if i % 10]
    print(len(train), "songs to train on,", len(hold), "kept for testing", flush=True)

    class Endless(torch.utils.data.IterableDataset):
        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            rng = np.random.default_rng([int(time.time()), info.id if info else 0])
            while True:
                yield make_example(train, args.frames, rng)

    rng = np.random.default_rng(7)
    test = [torch.as_tensor(np.stack(t)) for t in zip(*[make_example(hold, args.frames, rng) for _ in range(48)])]

    net = build()
    if args.resume:
        net.load_state_dict(torch.load(args.resume))
    best = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    begin = time.time()

    def loss_of(batch):
        x, beat, one, chord, after = batch
        b, c, n, _ = net(x)
        skip = 86          # the first 2 seconds are a free warm-up
        weight = 1 + 5 * beat[:, skip:]
        l1 = F.binary_cross_entropy_with_logits(b[:, skip:, 0], beat[:, skip:], weight=weight)
        l2 = F.binary_cross_entropy_with_logits(b[:, skip:, 1], one[:, skip:], weight=1 + 12 * one[:, skip:])
        l3 = F.cross_entropy(c[:, skip:].reshape(-1, 25), chord[:, skip:].reshape(-1).long())
        l4 = F.cross_entropy(n[:, skip:].reshape(-1, 25), after[:, skip:].reshape(-1).long())
        right = (c[:, skip:].argmax(2) == chord[:, skip:]).float().mean()
        guess = (n[:, skip:].argmax(2) == after[:, skip:]).float().mean()
        return 2 * l1 + 1.5 * l2 + 0.6 * l3 + 0.4 * l4, (l1, l2, right, guess)

    history = []
    loader = iter(torch.utils.data.DataLoader(Endless(), batch_size=args.batch, num_workers=1, prefetch_factor=6))
    for step in range(1, args.steps + 1):
        part = max(step / args.steps, (time.time() - begin) / 60 / args.minutes)
        if part >= 1:
            break
        for g in best.param_groups:
            g["lr"] = args.rate * min(1, step / 100) * (0.5 + 0.5 * np.cos(np.pi * part)) + 2e-5
        net.train()
        loss, _ = loss_of(next(loader))
        best.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        if step % 100 == 0:
            net.eval()
            with torch.no_grad():
                l, (l1, l2, right, guess) = loss_of(test)
            history.append([step, round(float(l), 4), round(float(right), 4), round(float(guess), 4)])
            print(f"{step:5d} {(time.time() - begin) / 60:5.1f} min | train {loss.item():.3f} test {l:.3f} | "
                  f"beat {l1:.3f} bar {l2:.3f} | chord {right:.3f} next {guess:.3f}", flush=True)
            torch.save(net.state_dict(), "/tmp/ears.pt")
    net.eval()
    torch.save(net.state_dict(), "/tmp/ears.pt")
    json.dump(history, open(os.path.join(args.out, "ears_training.json"), "w"))
    x, m = torch.zeros(1, 1, FEATURES), torch.zeros(2, 1, net.SIZE)
    torch.onnx.export(net, (x, m), os.path.join(args.out, "ears.onnx"), input_names=["x", "memory_in"],
                      output_names=["beats", "chord", "next", "memory"], dynamic_axes={"x": {1: "time"}}, dynamo=False)
    print("saved")


if __name__ == "__main__":
    main()
