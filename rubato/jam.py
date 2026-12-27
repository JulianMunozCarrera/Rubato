"""
Play live with Rubato.

    python -m rubato.jam --input 2

Two ways to start:
  - Count it in: mute the strings and hit them 4 times, evenly. The band
    comes in on the next beat, at that speed. The bass waits until it
    knows your chords.
  - Or just play. It listens until it knows your riff, then joins.

While you play, these keys work in the Terminal window:
    space  tap 4 times to set the speed, any time
    enter  come in now, don't wait
    g      next groove (rock, half, funk, punk)
    f      play a fill at the end of this bar
    h      hold this chord (press again to let go)
    d      count half or double speed
    c      band stops, ready for a new count-in
    n / b  in a song: next / previous part
    q      quit

Useful options:
    --bpm 90             you know roughly how fast you will play
    --song "sex on fire" play a song it knows (teach it with: python -m rubato.songs)
    --from-bar 33        start the song at that bar
    --chords "G D Em C"  the exact chords, one per bar, if they never change
    --steady             never change speed once it has started
    --record jam.wav     save it, guitar on the left and band on the right
"""

import argparse
import os
import select
import sys
import time

import numpy as np

from .band import Band
from .config import SAMPLE_RATE, BLOCK
from .grooves import STYLES
from .songs import open_song

NOTES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def read_chart(text, beats_each=4):
    """Turn "G D Em C" into a list with one chord per beat."""
    beats = []
    for word in text.replace("|", " ").replace(",", " ").split():
        root, rest = word[0].upper(), word[1:]
        if root not in NOTES:
            raise ValueError(f"I don't know the chord '{word}'. Try something like: G D Em C")
        root = NOTES[root]
        if rest[:1] in ("#", "b"):
            root += 1 if rest[0] == "#" else -1
            rest = rest[1:]
        minor = rest.startswith("m") and not rest.startswith("maj")
        beats += [(root % 12, "min" if minor else "maj")] * beats_each
    if not beats:
        raise ValueError("The chord list is empty. Try something like: G D Em C")
    return beats


def press(band, key):
    """What each key does."""
    if key == " ":
        band.tap()
    elif key == "g":
        band.next_style()
    elif key == "f":
        band.drummer.fill_asked = True
    elif key in ("\n", "\r"):
        band.come_in()
    elif key == "h":
        band.hold = not band.hold
    elif key == "n":
        band.skip(1)
    elif key == "b":
        band.skip(-1)
    elif key == "d":
        band.half_or_double()
    elif key == "c":
        band.stop()


class Keys:
    """Reads single key presses without needing Enter (Mac and Linux)."""

    def __enter__(self):
        self.old = None
        try:
            import termios
            import tty
            self.old = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin)
        except Exception:
            pass  # no real terminal, so just go without keys
        return self

    def get(self, wait):
        if self.old is None:
            time.sleep(wait)
            return None
        ready, _, _ = select.select([sys.stdin], [], [], wait)
        return sys.stdin.read(1).lower() if ready else None

    def __exit__(self, *_):
        if self.old is not None:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old)


def save_recording(path, guitar, band, delay):
    import soundfile as sf
    guitar, band = np.concatenate(guitar), np.concatenate(band)
    # The band plays early to beat the sound delay. Shift it back so both line up.
    shift = int(delay * SAMPLE_RATE)
    band = np.concatenate([np.zeros(shift, dtype=np.float32), band])[:len(guitar)]
    sf.write(path, np.stack([guitar, band], axis=1), SAMPLE_RATE)


def main():
    import sounddevice as sd

    parser = argparse.ArgumentParser(description="Play live with Rubato.")
    parser.add_argument("--input", type=int, default=1, help="which input the guitar is plugged into")
    parser.add_argument("--groove", default="rock", choices=list(STYLES))
    parser.add_argument("--bpm", type=float, default=None, help="roughly how fast you will play")
    parser.add_argument("--chords", default=None, help='the chords, one per bar, like "G D Em C"')
    parser.add_argument("--song", default=None, help="play a song it learned with rubato.songs")
    parser.add_argument("--from-bar", type=int, default=1, help="start the song at this bar")
    parser.add_argument("--steady", action="store_true", help="never change speed once started")
    parser.add_argument("--record", default=None, help="save the jam to this file, like jam.wav")
    parser.add_argument("--volume", type=float, default=0.9)
    parser.add_argument("--drums", type=float, default=1.0, help="drum volume, 0 to 1.5")
    parser.add_argument("--bass", type=float, default=1.0, help="bass volume, 0 to 1.5")
    parser.add_argument("--delay-ms", type=float, default=None, help="leave empty to use what the sound card reports")
    args = parser.parse_args()
    chart = read_chart(args.chords) if args.chords else None

    print("Loading the band...")
    band = Band(style=args.groove, bpm=args.bpm, chart=chart, song=open_song(args.song) if args.song else None,
                from_bar=args.from_bar, follow=not args.steady,
                bass=args.bass > 0, drums=args.drums > 0, bass_volume=args.bass, drum_volume=args.drums, live=True)
    ready, guitar, recorded = False, [], []

    def on_audio(mic, speakers, frames, when, status):
        if not ready:
            speakers[:] = 0
            return
        block = mic[:, args.input - 1].copy()
        out = args.volume * band.process(block)
        speakers[:] = out
        if args.record:
            guitar.append(block)
            recorded.append(out.mean(axis=1))

    with sd.Stream(samplerate=SAMPLE_RATE, blocksize=BLOCK, channels=(args.input, 2), dtype="float32",
                   latency="low", callback=on_audio) as stream:
        delay = sum(stream.latency) if args.delay_ms is None else args.delay_ms / 1000
        band.sound_delay = delay
        ready = True
        print(f"Ready. Sound delay: {delay * 1000:.0f} ms.")
        if args.song:
            print(f"Song: {args.song}. Mute the strings and hit them 4 times, evenly. Beat 1 comes right after.")
            print("Keys: n = next part, b = back a part, space = tap speed, c = start over, q = quit\n")
        else:
            print("Count in with 4 even muted hits, or just start playing.")
        if not args.song:
            print("Keys: space = tap speed, g = groove, f = fill, h = hold chord, c = stop band, q = quit\n")
        with Keys() as keys:
            try:
                while True:
                    key = keys.get(0.2)
                    if key == "q":
                        break
                    if key:
                        press(band, key)
                    print("\r" + band.status().ljust(78), end="", flush=True)
            except KeyboardInterrupt:
                pass
        ready = False
        if args.record and guitar:
            save_recording(args.record, guitar, recorded, delay)
            print(f"\nSaved {args.record}", end="")
        print("\nBye!", flush=True)
        # Closing two different sound devices can freeze on a Mac, so just quit.
        os._exit(0)


if __name__ == "__main__":
    main()
