"""
The Rubato app. Opens in your browser, runs only on your computer.

    python -m rubato.app

The sound engine runs here in Python. The browser is only the window: it asks
"what is happening?" many times a second and shows the answer.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from .band import Band
from . import account, plan, takes, tuner
from .config import BLOCK, HOME, PACKED, SAMPLE_RATE, chord_name
from .echo import EchoCanceller, is_microphone, room_check
from .grooves import STYLES
from .jam import save_recording
from .player import Player
from .songs import FOLDER, forget, open_song, open_stems

PORT = 8321
PAGE = os.path.join(os.path.dirname(__file__), "app.html")
FONT = os.path.join(os.path.dirname(__file__), "archivo.woff2")
TAKES = takes.FOLDER


def name_of(number):
    return chord_name(number % 12, "min" if number > 11 else "maj")


def best_input(names, usual):
    """The guitar is probably in the audio interface, not in front of the Mac's microphone."""
    if not is_microphone(usual):
        return usual
    pretend = ("blackhole", "zoom", "teams", "loopback", "aggregate", "soundflower", "virtual")      # made by apps, not real
    real = [n for n in names if not is_microphone(n) and not any(word in n.lower() for word in pretend)]
    return real[0] if real else usual


class Studio:
    """Holds the band, the sound card and everything the window can ask for."""

    def __init__(self):
        self.band, self.title = None, None
        self.choice = {"song": None, "style": "rock"}
        self.volumes = {"drums": 1.0, "bass": 1.0, "vocals": 0.9, "guitar": 0.0}
        self.speed = 1.0
        self.channel, self.auto = 0, True      # which input the guitar is on
        self.levels = np.zeros(2)
        self.heard = np.zeros(2)
        self.delay = 0.0
        self.card = None                       # name of the sound card, or None if it failed
        self.problem = None
        self.guitar, self.playback = [], []
        self.recording = False
        self.saved = None
        self.plan = plan.Plan()
        self.account = account.Account()
        self.full = False                      # a free jam reached its time limit
        self.tuning = False
        self.recent = np.zeros(8192, dtype=np.float32)   # the last bit of guitar, for the tuner
        self.silent_for = 0.0                  # how long we have heard nothing at all
        self.learning = None                   # {"name", "done", "error"}
        self.stream = None
        self.inputs, self.outputs, self.speakers = [], [], None    # the sound devices we can choose from
        self.echo = None                       # only when we listen through a microphone
        self.sent = np.zeros(BLOCK, dtype=np.float32)    # what we played last
        self.check, self.checked = None, False           # the soft "shhh" that measures the room
        self.lock = threading.Lock()

    # ---- sound ----

    def open_sound(self, guitar=None, speakers=None):
        """
        guitar, speakers: names of devices. Without a name, an audio interface wins
        from the Mac's microphone, and the sound comes out where the Mac sends it.
        """
        self.close_sound()
        try:
            import sounddevice as sd
            # Forget the old list, or a cable you just plugged in stays invisible.
            sd._terminate()
            sd._initialize()
            devices = list(sd.query_devices())
            inputs = [d["name"] for d in devices if d["max_input_channels"] > 0]
            outputs = [d["name"] for d in devices if d["max_output_channels"] > 0]
            self.inputs, self.outputs = inputs, outputs
            guitar = guitar if guitar in inputs else best_input(inputs, sd.query_devices(kind="input")["name"])
            speakers = speakers if speakers in outputs else sd.query_devices(kind="output")["name"]
            place = [next(i for i, d in enumerate(devices) if d["name"] == name and d[f"max_{way}_channels"] > 0)
                     for name, way in ((guitar, "input"), (speakers, "output"))]
            channels = min(2, devices[place[0]]["max_input_channels"])
            stream = sd.Stream(samplerate=SAMPLE_RATE, blocksize=BLOCK, device=tuple(place), channels=(channels, 2),
                               dtype="float32", latency="low", callback=self.on_audio)
            self.delay = sum(stream.latency)
            self.card, self.speakers = guitar, speakers
            self.echo = EchoCanceller(self.delay) if is_microphone(guitar) else None
            self.stream = stream
            stream.start()
        except Exception as problem:
            self.problem = f"No sound: {problem}. Check the cable, then choose your guitar input at the top."

    def close_sound(self):
        if self.stream:
            self.stream.close()
        self.stream, self.card, self.problem, self.echo = None, None, None, None
        self.check, self.checked = None, False
        self.auto, self.channel, self.levels, self.heard = True, 0, np.zeros(2), np.zeros(2)

    def on_audio(self, mic, speakers, frames, when, status):
        for c in range(mic.shape[1]):
            loud = float(np.sqrt(np.mean(mic[:, c] ** 2)))
            self.levels[c] = max(loud, self.levels[c] * 0.93)
            self.heard[c] = max(loud, self.heard[c] * 0.9995)
        # Listen to whichever input the guitar is really plugged into.
        if self.auto and mic.shape[1] > 1 and self.heard[1 - self.channel] > 4 * self.heard[self.channel] + 0.004:
            self.channel = 1 - self.channel
        band = self.band
        block = mic[:, min(self.channel, mic.shape[1] - 1)].copy()
        if self.echo and frames == BLOCK:
            block = self.echo.clean(block, self.sent)      # take our own sound out of the mic
        self.silent_for = 0.0 if np.abs(block).max() > 0.004 else self.silent_for + frames / SAMPLE_RATE
        if self.tuning:
            self.recent = np.concatenate([self.recent[len(block):], block])
        if band is None:
            speakers[:] = 0
            self.sent = np.zeros(BLOCK, dtype=np.float32)
            return
        if self.check is not None:
            # Measure the room first. The band waits.
            sound, self.check = self.check[:BLOCK], self.check[BLOCK:]
            if len(self.check) == 0:
                self.check = None
            if len(sound) == BLOCK:
                self.sent = sound
                speakers[:] = sound[:, None]
                return
        if isinstance(band, Player):
            band.volumes, band.speed = self.volumes, self.speed
        else:
            band.drum_volume, band.bass_volume = self.volumes["drums"], self.volumes["bass"]
        out = 0.9 * band.process(block)
        speakers[:] = out
        if isinstance(band, Band) and not self.plan.pro and len(self.guitar) * BLOCK > 60 * plan.FREE_MINUTES * SAMPLE_RATE:
            self.full = True
            speakers[:] = 0
            return
        self.sent = out.mean(axis=1)
        if self.recording and (band.playing or not isinstance(band, Player)):
            self.guitar.append(block)
            self.playback.append(out.mean(axis=1))

    # ---- what the buttons do ----

    def load(self, song=None, style="rock", from_bar=1):
        if not song and not self.plan.pro and style not in plan.FREE_STYLES:
            raise ValueError("That groove is part of Rubato Pro.")
        self.full, self.tuning = False, False
        self.finish_take(self.band)
        self.choice = {"song": song, "style": style}
        stems = open_stems(song) if song else None
        if stems:                    # the real record, without the guitar
            band = Player(open_song(song), stems, self.delay, from_bar, self.speed)
        else:
            band = Band(sound_delay=self.delay, style=style, song=open_song(song) if song else None,
                        from_bar=from_bar, live=True, microphone=self.echo is not None)
        self.guitar, self.playback, self.saved = [], [], None
        old, self.band = self.band, band
        self.title = song or "Free jam"
        self.recording = True
        if self.echo and not self.checked and isinstance(band, Band):
            self.checked = True
            self.check = np.concatenate([room_check(), np.zeros(SAMPLE_RATE // 2 // BLOCK * BLOCK, dtype=np.float32)])
        if old:
            old.close()

    def leave(self):
        old, self.band = self.band, None
        self.finish_take(old)
        if old:
            old.close()

    def finish_take(self, band=None):
        """Every take is saved by itself, so a good one is never lost."""
        self.recording = False
        guitar, playback = self.guitar, self.playback
        self.guitar, self.playback = [], []
        # Skip the silence before you started.
        loud = [i for i, block in enumerate(guitar) if np.abs(block).max() > 0.02]
        if not loud or len(guitar) - loud[0] < 8 * SAMPLE_RATE / BLOCK:
            return
        begin = 0 if self.choice["song"] else max(0, loud[0] - 2 * SAMPLE_RATE // BLOCK)
        guitar, playback = guitar[begin:], playback[begin:]
        os.makedirs(TAKES, exist_ok=True)
        name = f"{time.strftime('%Y-%m-%d %H.%M.%S')} {file_name(self.title)}.wav"
        size = min(len(guitar), len(playback))
        save_recording(os.path.join(TAKES, name), guitar[:size], playback[:size], self.delay)
        self.saved = name
        if band:
            self.account.add(self.about(band, size * BLOCK / SAMPLE_RATE))

    def about(self, band, seconds):
        """The summary of a jam for your account. Only numbers and chord names, never sound."""
        if band.song:
            chords, style = [name_of(c) for c in band.song["chords"]], "song"
        else:
            chords, style = [chord_name(*c) for _, _, c in band.log if c[0] is not None], self.choice["style"]
        return account.summary(self.title, style, seconds, band.bpm if band.song or band.log else 0, chords)

    def do(self, order):
        what = order.get("do")
        band = self.band
        if what == "jam":
            self.load(None, order.get("style") if order.get("style") in STYLES else "rock")
        elif what == "song":
            self.load(str(order["name"]), from_bar=max(1, int(order.get("bar", 1))))
        elif what == "leave":
            self.leave()
        elif what in self.volumes:
            self.volumes = {**self.volumes, what: float(np.clip(order["value"], 0, 1.5))}
        elif what == "speed":
            self.speed = float(np.clip(order["value"], 0.5, 1.1))
        elif what == "tuner":
            self.tuning = bool(order.get("on"))
        elif what == "delete_take":
            takes.delete(str(order["name"]))
        elif what == "unlock":
            self.plan.unlock(str(order["key"]))
        elif what == "connect":
            page = self.account.page if self.account.code else self.account.connect()
            if order.get("open", True):
                webbrowser.open(page)
        elif what == "connect_cancel":
            self.account.cancel()
        elif what == "disconnect":
            self.account.disconnect()
        elif what == "my_page" and account.WEB:
            webbrowser.open(account.WEB + "/jams")
        elif what == "sign_out":
            self.plan.sign_out()
        elif what == "sound":
            if band:
                raise ValueError("Press Done first, then change the sound.")
            self.open_sound(order.get("guitar"), order.get("speakers"))
        elif what == "input":
            self.auto, self.channel = False, int(order["value"]) % 2
        elif what == "forget":
            forget(str(order["name"]))
        elif band is None:
            return
        elif isinstance(band, Player):
            if what == "tap":
                band.toggle()
            elif what == "again":
                band.start(0)
            elif what == "next":
                band.skip(1)
            elif what == "back":
                band.skip(-1)
            elif what == "part":
                band.go_to(int(order["bar"]))
            elif what == "repeat":
                band.toggle_repeat()
        elif what == "tap":
            band.tap()
        elif what == "come_in":
            band.come_in()
        elif what == "feel":
            band.half_or_double()
        elif what == "again":
            self.load(self.choice["song"], self.choice["style"])
        elif what == "next":
            band.skip(1)
        elif what == "back":
            band.skip(-1)
        elif what == "part":
            band.go_to(int(order["bar"]))
        elif what == "style" and order.get("style") in STYLES:
            band.drummer.style = self.choice["style"] = order["style"]
        elif what == "fill":
            band.drummer.fill_asked = True
        elif what == "hold":
            band.hold = not band.hold

    def learn(self, name, path, bpm=None):
        """Learning is heavy work, so it runs as its own program next to this one."""
        self.learning = {"name": name, "done": False, "error": None}

        def work():
            program = [sys.executable, "--learn"] if PACKED else [sys.executable, "-m", "rubato.songs"]
            command = program + [path, "--name", name] + (["--bpm", str(bpm)] if bpm else [])
            with tempfile.TemporaryFile("w+") as mistakes:
                program = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=mistakes, text=True,
                                           cwd=HOME)
                for line in program.stdout:              # "Taking out the drums: 40%"
                    if line.strip() and not program.poll():
                        self.learning = {"name": name, "done": False, "error": None, "now": line.strip()[:80]}
                error = None
                if program.wait():
                    mistakes.seek(0)
                    error = (mistakes.read().strip().splitlines() or ["Something went wrong."])[-1]
            os.remove(path)
            self.learning = {"name": name, "done": True, "error": error}
        threading.Thread(target=work, daemon=True).start()

    # ---- what the window shows ----

    def songs(self):
        found = []
        if os.path.isdir(FOLDER):
            for f in sorted(os.listdir(FOLDER)):
                if f.endswith(".json"):
                    s = json.load(open(os.path.join(FOLDER, f)))
                    keys = [name_of(c) for c in dict.fromkeys(s["chords"])]
                    found.append({"name": s["name"], "bpm": round(s["bpm"]), "bars": s["bars"], "chords": keys[:5],
                                  "seconds": round(s["bars"] * 240 / s["bpm"]),
                                  "record": os.path.isdir(os.path.join(FOLDER, f[:-5]))})
        return found

    def map(self):
        """The whole song at once: one entry per bar. Only needed when a song opens."""
        song = self.band and self.band.song
        if not song:
            return None
        bars = []
        for b in range(song["bars"]):
            mine = song["chords"][8 * b:8 * b + 8]
            changes = [[0, name_of(mine[0])]] + [[i / 8, name_of(c)] for i, (a, c) in enumerate(zip(mine[:-1], mine[1:]), 1) if a != c]
            bars.append({"chords": changes, "level": song["level"][b], "drums": song["drums"][b]})
        return {"name": song["name"], "bpm": song["bpm"], "bars": bars, "record": isinstance(self.band, Player), "parts": song.get("parts", [])}

    def state(self):
        band = self.band
        base = {"card": self.card, "speakers": self.speakers, "inputs": self.inputs, "outputs": self.outputs,
                 "microphone": self.echo is not None, "problem": self.problem, "levels": [round(float(v), 4) for v in self.levels],
                "input": self.channel, "delay": round(self.delay * 1000), "learning": self.learning, "checking": self.check is not None,
                "saved": self.saved, "volumes": self.volumes, "speed": self.speed, "on": band is not None,
                "plan": self.plan.state(), "account": self.account.state(), "full": self.full, "quiet": self.silent_for > 5}
        if self.tuning:
            base["tuner"] = tuner.reading(self.recent)
        if band is None:
            return base
        if isinstance(band, Player):
            bar = band.bar
            base.update({"title": self.title, "song": True, "record": True, "playing": band.playing and not band.counting,
                         "counting": band.counting, "counted": band.counted, "bar": round(bar, 4), "beat": round(4 * bar, 3),
                         "bpm": round(band.bpm, 1), "repeat": band.repeat and band.repeat["start"], "resting": False,
                         "take": len(self.guitar) * BLOCK // SAMPLE_RATE})
            return base
        # The band plans a little ahead, so show what you HEAR now, not what it plans.
        base.update({"title": self.title, "song": bool(band.song), "playing": band.playing, "bpm": round(band.bpm, 1),
                     "style": band.drummer.style, "hold": band.hold, "knows": round(band.harmony.known, 2),
                     "counted": min(4, max(len(band.strums), len(band.taps))) if not band.playing else 0,
                     "take": len(self.guitar) * BLOCK // SAMPLE_RATE})
        base["strings"] = tuner.strings(band.ears.pitches)
        guess = getattr(band, "guess", (0, 0))
        base["guess"] = [round(float(guess[0])), round(float(guess[1]), 2)]
        if band.playing:
            ahead = (band.next_step - band.now) / (band.period / 4)
            step = max(0.0, band.step - ahead)
            base["beat"] = round(step / 4, 3)
            base["bar"] = round((step / 2 + band.shift) / 8, 4) if band.song else round(step / 16, 4)
            base["chord"] = chord_name(*band.chord)
            base["resting"] = band.resting
            base["level"] = band.level
            base["sure"] = round(band.harmony.sure, 2)
            base["listening"], base["drums"], base["asked"] = not band.bass_in, band.joined, band.asked
            if not band.bass_in:
                base["heard"] = [name_of(c) for c in band.harmony.so_far()][-8:]
                base["progress"] = round(band.progress, 2)
        return base


def file_name(text):
    return "".join(c if c.isalnum() or c in " -" else "" for c in text).strip() or "jam"


def handler_for(studio, port):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def ours(self):
            """Only this computer, and only our own page. Other websites get nothing."""
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (origin is None or origin.split("//")[-1] in hosts)

        def send(self, body, kind="application/json", code=200):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")          # no other page may show ours inside it
            if kind.startswith("text/html"):
                self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                 "style-src 'self' 'unsafe-inline'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def send_sound(self, body, save_as=None):
            """Browsers ask for a piece at a time when you skip through a recording."""
            start, end, code = 0, len(body) - 1, 200
            wanted = self.headers.get("Range", "")
            if wanted.startswith("bytes=") and wanted[6:].split("-")[0].isdigit():
                a, _, b = wanted[6:].partition("-")
                start, code = min(int(a), end), 206
                end = min(int(b), end) if b.isdigit() else end
            self.send_response(code)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
            if save_as:
                self.send_header("Content-Disposition", f'attachment; filename="{file_name(save_as[:-4])}.wav"')
            self.end_headers()
            try:
                self.wfile.write(body[start:end + 1])
            except ConnectionError:
                self.close_connection = True         # they skipped ahead or closed the player

        def do_GET(self):
            if not self.ours():
                return self.send({"error": "no"}, code=403)
            path = self.path.split("?")[0]
            if path == "/":
                self.send(open(PAGE, "rb").read(), "text/html; charset=utf-8")
            elif path == "/archivo.woff2":
                self.send(open(FONT, "rb").read(), "font/woff2")
            elif path == "/state":
                self.send(studio.state())
            elif path == "/songs":
                self.send(studio.songs())
            elif path == "/takes":
                self.send(takes.all_takes())
            elif path == "/listen":
                from urllib.parse import parse_qs, urlparse
                asked = parse_qs(urlparse(self.path).query)
                try:
                    self.send_sound(takes.mix(asked["name"][0]), asked["name"][0] if asked.get("save") else None)
                except (KeyError, ValueError) as problem:
                    self.send({"error": str(problem)}, code=404)
            elif path == "/map":
                self.send(studio.map())
            else:
                self.send({"error": "not found"}, code=404)

        def do_POST(self):
            size = int(self.headers.get("Content-Length", 0))
            if not self.ours() or size > 300_000_000:
                self.close_connection = True
                return self.send({"error": "no"}, code=403)
            try:
                if self.path.startswith("/learn"):
                    from urllib.parse import parse_qs, urlparse
                    asked = parse_qs(urlparse(self.path).query)
                    name = asked["name"][0].strip()[:80]
                    end = os.path.splitext(asked.get("file", ["song.m4a"])[0])[1][:6]
                    if not file_name(name) or not end[1:].isalnum():
                        raise ValueError("Give the song a name.")
                    handle, path = tempfile.mkstemp(suffix=end)
                    with os.fdopen(handle, "wb") as out:
                        left = size
                        while left:
                            part = self.rfile.read(min(left, 1 << 20))
                            if not part:
                                break
                            out.write(part)
                            left -= len(part)
                    studio.learn(name, path, float(asked["bpm"][0]) if asked.get("bpm") else None)
                else:
                    order = json.loads(self.rfile.read(size) or b"{}")
                    with studio.lock:
                        studio.do(order)
                self.send({"ok": True})
            except (Exception, SystemExit) as problem:
                self.send({"error": str(problem)}, code=400)
    return Handler


def open_window(address, server):
    """In the Mac app, Rubato gets its own window. Returns False if that isn't possible."""
    if not PACKED:
        return False
    try:
        import webview
    except ImportError:
        return False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.create_window("Rubato", address, width=1240, height=860, min_size=(760, 640), background_color="#2b0a08")
    webview.start()
    return True


def main():
    parser = argparse.ArgumentParser(description="Open the Rubato app.")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    studio = Studio()
    studio.open_sound()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(studio, args.port))
    server.daemon_threads = True
    threading.Thread(target=studio.plan.refresh, daemon=True).start()
    studio.account.send_soon()                 # jams from when there was no internet
    address = f"http://127.0.0.1:{args.port}"
    print(f"Rubato is running at {address}")
    print(studio.problem or f"Sound card: {studio.card}, delay {studio.delay * 1000:.0f} ms")
    print("Press Ctrl+C here to quit.")
    if not args.no_browser and open_window(address, server):
        studio.leave()
        os._exit(0)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        studio.leave()
        print("\nBye!", flush=True)
        os._exit(0)


if __name__ == "__main__":
    main()
