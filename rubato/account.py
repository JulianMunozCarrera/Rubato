"""
Connects the app to your account on the Rubato website.

It only sends a summary of each jam: when, how long, how fast, which chords.
Never the sound. And nothing at all until you press Connect.

You never type your password here. The app shows a code, you say yes on the
website, and the website gives this computer its own key.
"""

import json
import os
import platform
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone

from .config import HOME, PACKED

# Where the website is. Fill in the real address here when it is online.
LIVE = ""
WEB = os.environ.get("RUBATO_WEB", LIVE or ("" if PACKED else "http://localhost:3000")).rstrip("/")
FILE = os.path.join(HOME, "account.json")


def ask_web(path, body, token=None):
    """Returns (status, answer). Status 0 means the website can't be reached."""
    def quoted(text):
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
    # The settings go in through the back door (stdin), so the key never shows up in the list of programs.
    lines = [f"url = {quoted(WEB + '/api' + path)}", f"data = {quoted(json.dumps(body))}",
             'header = "Content-Type: application/json"', 'write-out = "\\n%{http_code}"', "silent", "max-time = 10"]
    if token:
        lines.append(f"header = {quoted('Authorization: Bearer ' + token)}")
    try:
        done = subprocess.run(["curl", "--config", "-"], input="\n".join(lines), capture_output=True, text=True, timeout=15)
        words, _, status = done.stdout.rpartition("\n")
        return int(status or 0), json.loads(words or "{}")
    except (ValueError, OSError, subprocess.TimeoutExpired):
        return 0, {}


def summary(title, style, seconds, bpm, chords):
    """What the website gets to know about one jam."""
    counted = {}
    for chord in chords:
        counted[chord] = counted.get(chord, 0) + 1
    enough = [c for c, n in sorted(counted.items(), key=lambda x: -x[1]) if n >= 0.03 * len(chords)]
    started = datetime.fromtimestamp(time.time() - seconds, timezone.utc)
    return {"id": str(uuid.uuid4()), "title": title[:80], "style": style, "seconds": max(1, round(seconds)),
            "bpm": round(float(bpm), 1) if 20 <= bpm <= 400 else None, "chords": enough[:8],
            "started_at": started.isoformat().replace("+00:00", "Z")}


class Account:
    def __init__(self, ask=ask_web, pause=3.0):
        self.ask, self.pause = ask, pause
        self.token, self.waiting = None, []       # waiting: jams that still have to be sent
        self.code, self.page, self.problem = None, None, None
        self.file = FILE
        self.lock, self.sending = threading.RLock(), threading.Lock()
        try:
            with open(self.file) as saved:
                saved = json.load(saved)
            if saved.get("web") == WEB:            # a key only goes to the website it came from
                self.token, self.waiting = saved["token"], saved["waiting"]
        except (OSError, ValueError, KeyError):
            pass

    def save(self):
        with self.lock:
            if not self.token:
                if os.path.exists(self.file):
                    os.remove(self.file)
                return
            # Only you can read this file.
            with os.fdopen(os.open(self.file + ".new", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as out:
                json.dump({"web": WEB, "token": self.token, "waiting": self.waiting}, out)
            os.replace(self.file + ".new", self.file)

    # ---- connecting ----

    def connect(self):
        """Ask for a code. Returns the page where you say yes."""
        if not WEB or self.token:
            raise ValueError("There is nothing to connect.")
        status, answer = self.ask("/device/start", {"name": (platform.node().split(".")[0] or "My Mac")[:60]})
        if status != 200:
            raise ValueError(answer.get("error") or "I can't reach the Rubato website. Is it running?")
        self.code, self.page, self.problem = answer["code"], answer["page"], None
        if not self.page.startswith(WEB + "/"):
            self.code = None
            raise ValueError("The website sent a strange address, so I stopped.")
        threading.Thread(target=self.wait, args=(answer["secret"], self.code, answer["seconds"]), daemon=True).start()
        return self.page

    def wait(self, secret, code, seconds):
        end = time.time() + seconds
        while self.code == code and time.time() < end:
            time.sleep(self.pause)
            status, answer = self.ask("/device/token", {"secret": secret})
            if self.code != code:
                return
            if status == 200 and answer.get("token"):
                self.token, self.code = answer["token"], None
                self.save()
                return
            if status == 410:
                break
        if self.code == code:
            self.code, self.problem = None, "That code has expired. Press Connect to get a new one."

    def cancel(self):
        self.code = None

    def disconnect(self):
        token, self.token, self.waiting = self.token, None, []
        self.save()
        if token:
            threading.Thread(target=self.ask, args=("/device/leave", {}, token), daemon=True).start()

    # ---- sending jams ----

    def add(self, jam):
        if self.token:
            with self.lock:
                self.waiting = (self.waiting + [jam])[-500:]
                self.save()
            self.send_soon()

    def send_soon(self):
        threading.Thread(target=self.send, daemon=True).start()

    def send(self):
        """Send what is waiting. Without internet it stays on the list for next time."""
        with self.sending:
            while self.token and self.waiting:
                jam = self.waiting[0]
                status, answer = self.ask("/jams", jam, self.token)
                if status == 0 or status == 429 or status >= 500:
                    return
                with self.lock:
                    if status == 401:
                        self.token, self.waiting = None, []
                        self.problem = "This computer was disconnected on the website."
                    else:                           # saved, or it will never be accepted
                        self.waiting = [j for j in self.waiting if j["id"] != jam["id"]]
                    self.save()

    def state(self):
        return {"web": WEB, "connected": bool(self.token), "code": self.code, "page": self.page if self.code else None,
                "waiting": len(self.waiting), "problem": self.problem}
