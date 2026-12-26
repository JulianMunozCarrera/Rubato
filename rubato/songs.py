"""
Learns a song from a recording you own, so the band can really play it.

    python -m rubato.songs "path/to/song.m4a" --name "sex on fire"

It listens to the whole song and writes down, like a session musician would:
  - where every beat and bar is
  - which chord each half beat has
  - what the drums do, how hard the band plays, and where the drums stay out
  - what the song sounds like note by note, to recognise where you are

First it splits the song into drums, bass, vocals and guitar (stems.py), so it
can listen to each one alone, and so player.py can leave the guitar to you.

Everything lands in songs/, which stays on your computer (it is in .gitignore).
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

from .config import BLOCK, SAMPLE_RATE, chord_name
from .ears import NO_CHORD, Ears

FOLDER = os.path.join(os.path.dirname(__file__), "..", "songs")
HOP = 256
TICKS = SAMPLE_RATE / HOP


def load(path, stereo=False):
    """Read any audio file. m4a needs a helper, which every Mac has built in."""
    try:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        with tempfile.TemporaryDirectory() as folder:
            wav = os.path.join(folder, "song.wav")
            for command in (["afconvert", "-f", "WAVE", "-d", f"LEI16@{SAMPLE_RATE}", path, wav],
                            ["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ar", str(SAMPLE_RATE), wav]):
                try:
                    if subprocess.run(command, capture_output=True).returncode == 0:
                        break
                except FileNotFoundError:
                    continue
            else:
                raise SystemExit("I can't open that file. If it comes from Apple Music or Spotify it is locked.")
            audio, rate = sf.read(wav, dtype="float32", always_2d=True)
    audio = np.repeat(audio, 2, axis=1) if audio.shape[1] == 1 else audio[:, :2]
    if rate != SAMPLE_RATE:
        spots = np.arange(0, len(audio) - 1, rate / SAMPLE_RATE)
        audio = np.stack([np.interp(spots, np.arange(len(audio)), side) for side in audio.T], axis=1).astype(np.float32)
    return audio if stereo else audio.mean(axis=1)


def drum_hits(audio):
    """How strongly something low / middle / high starts, 172 times a second."""
    window = np.hanning(1024).astype(np.float32)
    count = (len(audio) - 1024) // HOP
    bands = [(35, 110), (1500, 5500), (7500, 16000)]
    freqs = np.fft.rfftfreq(1024, 1 / SAMPLE_RATE)
    level = np.zeros((3, count))
    for start in range(0, count, 2000):
        rows = np.arange(start, min(count, start + 2000))
        spectrum = np.abs(np.fft.rfft(audio[rows[:, None] * HOP + np.arange(1024)] * window, axis=1))
        for i, (a, b) in enumerate(bands):
            level[i, rows] = np.log1p(3 * np.sqrt((spectrum[:, (freqs >= a) & (freqs < b)] ** 2).mean(1)))
    jump = np.maximum(0, level[:, 2:] - level[:, :-2])
    jump = np.pad(jump, ((0, 0), (2, 0)))
    # Frame i covers a window, so the hit is heard around its middle.
    return jump / (np.percentile(jump, 98, axis=1, keepdims=True) + 1e-9), 512 / SAMPLE_RATE


def track_beats(pull, bpm):
    """
    Find the beats over the whole song at once: they must land on strong hits,
    and the gap between them may only change very slowly, so it can't slip.
    """
    gap = 60 / bpm * TICKS
    n = len(pull)
    best, back = pull.copy(), np.full(n, -1)
    reach = np.arange(int(round(0.94 * gap)), int(round(1.06 * gap)) + 1)
    cost = 2500 * np.log(reach / gap) ** 2
    for i in range(int(reach[0]), n):
        before = i - reach
        ok = before >= 0
        score = best[before[ok]] - cost[ok]
        k = int(np.argmax(score))
        best[i] = pull[i] + score[k]
        back[i] = before[ok][k]
    i = n - int(gap) + int(np.argmax(best[-int(gap):]))
    beats = []
    while i >= 0:
        beats.append(i)
        i = back[i]
    beats = np.array(beats[::-1], dtype=float)
    # Smooth out the tiny wobble.
    index = np.arange(len(beats))
    return np.array([np.polyval(np.polyfit(index[max(0, k - 8):k + 9], beats[max(0, k - 8):k + 9], 1), k) for k in index])


def listen(audio):
    """Run the normal ears over the whole song and keep everything they say."""
    ears = Ears()
    ears.trace, pictures = [], []
    make = ears._picture

    def keep(*a):
        pictures.append(make(*a))
        return pictures[-1]
    ears._picture = keep
    tempos = []
    audio = np.concatenate([audio, np.zeros(SAMPLE_RATE, dtype=np.float32)])
    for i in range(0, len(audio) - BLOCK + 1, BLOCK):
        ears.push(audio[i:i + BLOCK])
        if (i // BLOCK) % 8 == 7:
            ears.think()
            bpm, _, _, sure, _ = ears.position()
            if sure > 0.6:
                tempos.append(bpm)
    times = np.array([t[0] for t in ears.trace])
    return times, np.array(pictures), np.array([t[3] for t in ears.trace]), float(np.median(tempos))


def best_path(votes, first_of_bar=None):
    """The most likely chords, knowing that chords mostly change at the start of a bar (if we know where that is)."""
    n = len(votes)
    score, back = votes[0].copy(), np.zeros((n, votes.shape[1]), int)
    for i in range(1, n):
        spot = 1 if first_of_bar is None else (i - first_of_bar) % 8
        price = 4.0 if first_of_bar is None else 1.5 if spot == 0 else 4.0 if spot == 4 else 6.0 if spot % 2 == 0 else 8.0
        top = int(np.argmax(score))
        change = score[top] - price
        back[i] = np.where(score >= change, np.arange(len(score)), top)
        score = np.maximum(score, change) + votes[i]
    path = [int(np.argmax(score))]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    return np.array(path[::-1])


def learn(audio, bpm=None, stems=None):
    """
    stems: the split song from stems.py. With it, chords come from only the
    guitar and bass, and the beat from only the drums, so nothing gets in the way.
    """
    if stems:
        single = {name: sound.mean(axis=1) for name, sound in stems.items()}
        times, pictures, chords, heard = listen(single["guitar"] + single["bass"])
        hits, late = drum_hits(single["drums"])
        hits = hits + 0.35 * drum_hits(audio)[0]             # for the parts without drums
    else:
        times, pictures, chords, heard = listen(audio)
        hits, late = drum_hits(audio)
    bpm = bpm or heard
    pull = hits[0] + 0.6 * hits[1] + 0.3 * hits[2]
    pull = np.minimum(np.convolve(pull, [0.3, 1, 0.3], "same"), 3)
    # The ears give the tempo roughly. Find it exactly.
    spread = np.fft.irfft(np.abs(np.fft.rfft(pull - pull.mean(), 2 * len(pull))) ** 2)
    options = np.arange(bpm * 0.96, bpm * 1.04, 0.05)
    fit = [np.mean([np.interp(60 / b * TICKS * k, np.arange(len(pull)), spread[:len(pull)]) for k in (4, 8, 16)]) for b in options]
    bpm = float(options[int(np.argmax(fit))])
    beats = track_beats(pull, bpm)

    def strength(env, places):
        return np.array([env[max(0, int(p) - 4):int(p) + 6].max(initial=0) for p in places])

    # On the beat or between beats? The kick drum knows.
    index = np.arange(len(beats))
    between = np.interp(index[:-1] + 0.5, index, beats)
    if strength(hits[0], between).mean() > 1.15 * strength(hits[0], beats).mean():
        beats = between
        index = np.arange(len(beats))

    halves = np.interp(np.arange(0, len(beats) - 1, 0.5), index, beats) / TICKS + late
    votes = np.zeros((len(halves) - 1, 24))
    memory = np.zeros((len(halves) - 1, 72), dtype=np.float32)
    logs = np.log(chords[:, :24] + 0.003)
    for i, (a, b) in enumerate(zip(halves[:-1], halves[1:])):
        now = (times >= a + 0.05) & (times < b + 0.05)       # the network answers slightly late
        if now.any():
            votes[i] = logs[now].mean(axis=0)
            memory[i, :36] = pictures[now][:, :36].max(axis=0)
            memory[i, 36:] = pictures[now][:, 36:72].mean(axis=0)

    # Which beat is beat 1? Chords change there, and the snare is on 2 and 4.
    rough = best_path(votes)
    changes = np.where(np.diff(rough))[0] + 1
    snare = strength(hits[1], beats)
    score = [np.exp(-0.5 * (np.minimum((changes - 2 * q) % 8, (2 * q - changes) % 8) / 0.8) ** 2).sum() / max(1, len(changes))
             + 0.3 * (snare[q + 1::4].mean() + snare[q + 3::4].mean() - snare[q::4].mean() - snare[q + 2::4].mean()) / snare.mean()
             for q in range(4)]
    one = int(np.argmax(score))
    path = best_path(votes, 2 * one)

    beats, path, memory = beats[one:], path[2 * one:], memory[2 * one:]
    bars = min(len(path) // 8, (len(beats) - 1) // 4)
    beats = beats[:4 * bars + 1]
    path, memory = path[:8 * bars], memory[:8 * bars]

    # The drums, bar by bar on a grid of 16 steps.
    steps = np.interp(np.arange(16 * bars) / 4, np.arange(len(beats)), beats)
    grid = np.stack([strength(h, steps).reshape(bars, 16) for h in hits])
    edges = (beats[::4] * HOP).astype(int)
    loud = np.array([np.sqrt(np.mean(audio[a:b] ** 2)) for a, b in zip(edges[:-1], edges[1:])])
    loud = loud / np.percentile(loud, 90)
    has_drums = grid[2].mean(axis=1) > 0.35 * np.median(grid[2].mean(axis=1))
    if stems:
        per_bar = np.array([np.sqrt(np.mean(single["drums"][a:b] ** 2)) for a, b in zip(edges[:-1], edges[1:])])
        has_drums = per_bar > 0.25 * np.percentile(per_bar, 80)
    level = np.digitize(loud, [0.45, 0.72, 0.93])

    # Low notes per 8th note: this is the rhythm of the bass player.
    low = np.zeros((bars, 8))
    for i, (a, b) in enumerate(zip(halves[2 * one:], halves[2 * one + 1:])):
        if i < 8 * bars:
            now = (times >= a - 0.03) & (times < b - 0.03)
            if now.any():
                low[i // 8, i % 8] = pictures[now][:, :12].max()
    parts = find_parts(path.reshape(bars, 8), level, has_drums, loud)
    # One loud or quiet bar is usually a mistake, so decide per 4 bars.
    drums = np.zeros(bars, bool)
    for part in parts:
        for a in range(part["start"], part["end"], 4):
            b = min(part["end"], a + 4)
            drums[a:b] = part["name"] not in ("Intro", "Break") and has_drums[a:b].mean() >= 0.5
    grooves = [None] * bars
    for part in parts:
        # The same part comes back later in the song. Use every time it is
        # played, so the noise averages out and only the real groove is left.
        twins = [b for other in parts if other["name"] == part["name"] for b in range(other["start"], other["end"])]
        groove = groove_of(grid[:, twins].mean(axis=1), low[twins].mean(axis=0))
        for bar in range(part["start"], part["end"]):
            grooves[bar] = groove
    return {"bpm": bpm, "bars": bars, "chords": path.tolist(), "level": level.tolist(),
            "drums": drums.tolist(), "grooves": grooves, "parts": parts,
            "beat_times": np.round(beats / TICKS + late, 4).tolist()}, memory


def find_parts(chords, level, drums, loud):
    """
    Cut the song into parts of 8 bars and see which ones are the same.
    Returns a list of {start, end, name}, with names like "Part A".
    """
    bars = len(chords)
    first = 0
    if not drums[0]:                       # an intro without drums is its own part
        while first < bars - 1 and not drums[first]:
            first += 1
    # Count parts from where the band comes in, unless that is not on a 4 bar line.
    first = int(round(first / 4) * 4)
    # Parts start where chords change. If shifting by a bar fits better, do it.
    new = np.array([False] + [chords[b, 0] != chords[b - 1, 0] or chords[b, 0] != chords[b - 1, -1] for b in range(1, bars)])
    fits = [new[first + k::4].mean() for k in range(4)]
    if max(fits) > fits[0] + 0.25:
        first += int(np.argmax(fits))
    edges = ([0] if first else []) + list(range(first, bars, 8))
    if bars - edges[-1] < 4 and len(edges) > 1:
        edges.pop()                        # a tiny leftover belongs to the last part
    edges.append(bars)
    parts, kinds = [], []
    for start, end in zip(edges[:-1], edges[1:]):
        mine, power = chords[start:end], float(np.mean(loud[start:end]))
        playing = np.mean(drums[start:end]) > 0.5
        name = None
        if not playing:
            name = "Intro" if start == 0 else "Break"
        else:
            for kind in kinds:
                size = min(len(kind["chords"]), len(mine))
                if size >= 4 and np.mean(kind["chords"][:size] == mine[:size]) > 0.82 and abs(kind["power"] - power) < 0.2:
                    name = kind["name"]
                    break
            if name is None:
                name = "Part " + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[len(kinds) % 26]
                kinds.append({"name": name, "chords": mine, "power": power})
        parts.append({"start": start, "end": end, "name": name})
    return parts


def groove_of(mean, low):
    """
    Turn averages into a groove. mean: how strongly kick, snare and hi-hat hit
    on each of the 16 steps. low: the same for the bass on each 8th note.
    """
    kick, snare, hat = mean
    lines = {}
    # Only trust 8th notes, and always start the bar with a kick.
    lines["kick"] = "".join("X" if i == 0 or (i % 2 == 0 and v > 0.75 * kick.max()) else "." for i, v in enumerate(kick))
    # Nearly every snare part is one of these. Pick the one that fits best.
    shapes = {"....X.......X...": 0.1, "........X.......": 0.0, "..X...X...X...X.": -0.1}
    def fit(line):
        on = np.array([c == "X" for c in line])
        return (snare[on].mean() - snare[::2][~on[::2]].mean()) / snare.mean() + shapes[line]
    lines["snare"] = max(shapes, key=fit)
    sixteenth = hat[1::2].mean() > 0.6 * hat[::2].mean()
    eighth = hat[2::4].mean() > 0.45 * hat[::4].mean()
    lines["hat"] = "XoxoXoxoXoxoXoxo" if sixteenth else "X.x.X.x.X.x.X.x." if eighth else "X...X...X...X..."
    # The bass: play on the 8th notes where the record plays, and always on 1.
    line = [i == 0 or v > 0.62 * low.max() for i, v in enumerate(low)]
    lines["bass"] = "".join("R-" if on else "--" for on in line)
    return lines


def file_for(name):
    return os.path.join(FOLDER, re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-"))


def save_stems(name, stems):
    """The split song, one file per instrument. FLAC loses nothing and is half the size."""
    folder = file_for(name)
    os.makedirs(folder, exist_ok=True)
    for part, sound in stems.items():
        sf.write(os.path.join(folder, part + ".flac"), np.clip(sound, -1, 1), SAMPLE_RATE, subtype="PCM_16")


def open_stems(name):
    """{instrument: samples}, or None if this song was learned before we could split songs."""
    folder = file_for(name)
    if not os.path.exists(os.path.join(folder, "guitar.flac")):
        return None
    return {part: sf.read(os.path.join(folder, part + ".flac"), dtype="int16", always_2d=True)[0]
            for part in ("drums", "bass", "vocals", "guitar")}


def forget(name):
    for end in (".json", ".npz"):
        if os.path.exists(file_for(name) + end):
            os.remove(file_for(name) + end)
    if os.path.isdir(file_for(name)):
        shutil.rmtree(file_for(name))


def save(name, song, memory):
    os.makedirs(FOLDER, exist_ok=True)
    song = dict(song, name=name)
    json.dump(song, open(file_for(name) + ".json", "w"))
    np.savez_compressed(file_for(name) + ".npz", memory=memory)


def open_song(name):
    path = file_for(name)
    if not os.path.exists(path + ".json"):
        known = sorted(f[:-5] for f in os.listdir(FOLDER) if f.endswith(".json")) if os.path.isdir(FOLDER) else []
        raise SystemExit(f"I haven't learned '{name}' yet. I know: {', '.join(known) or 'nothing'}")
    song = json.load(open(path + ".json"))
    with np.load(path + ".npz") as file:
        song["memory"] = file["memory"]
    return song


def describe(song):
    print(f"{song['bpm']:.1f} BPM, {song['bars']} bars")
    for part in song["parts"]:
        row = []
        for bar in range(part["start"], part["end"]):
            mine = song["chords"][8 * bar:8 * bar + 8]
            names = [mine[0]] + [c for a, c in zip(mine[:-1], mine[1:]) if c != a]
            row.append(" ".join(chord_name(c % 12, "min" if c > 11 else "maj") for c in names))
        g = song["grooves"][part["start"]]
        print(f"  {song['beat_times'][4 * part['start']]:6.1f}s  {part['name']:7s} {' | '.join(row)}")
        if song["drums"][part["start"]]:
            print(f"           level {song['level'][part['start']]}   kick {g['kick']}  snare {g['snare']}  hat {g['hat']}  bass {g['bass']}")


def main():
    parser = argparse.ArgumentParser(description="Teach Rubato a song from a file you own.")
    parser.add_argument("file")
    parser.add_argument("--name", required=True)
    parser.add_argument("--bpm", type=float, default=None, help="only if it gets the speed wrong")
    args = parser.parse_args()
    from .stems import split

    def tell(text):
        print(text, flush=True)
    audio = load(args.file, stereo=True)
    stems = split(audio, tell)
    tell("Writing down the chords and the beat")
    song, memory = learn(audio.mean(axis=1), args.bpm, stems)
    save_stems(args.name, stems)
    save(args.name, song, memory)
    describe(song)
    print("\nLearned! Open the app to play it:  python -m rubato.app")


if __name__ == "__main__":
    sys.exit(main())
