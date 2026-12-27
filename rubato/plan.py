"""
Free and Pro.

Payments go through Lemon Squeezy. They take the card, handle sales tax and
email the customer a licence key. Rubato only checks that key.

Until CHECKOUT and PRODUCT are filled in below, there is no store, so everything
is unlocked for everybody. See LAUNCH.md for how to switch it on.
"""

import json
import os
import subprocess
import time

from .config import HOME

CHECKOUT = ""           # the link where people buy Pro
PRODUCT = 0             # the product's number in Lemon Squeezy

FREE_STYLES = ("rock",)
FREE_MINUTES = 10       # per jam
FREE_TAKES = 3          # how many takes a free user keeps on the list

API = "https://api.lemonsqueezy.com/v1/licenses/"
FILE = os.path.join(HOME, "licence.json")
CHECK_EVERY = 3 * 86400       # ask the store again after 3 days
WITHOUT_INTERNET = 21 * 86400  # but keep working offline for 3 weeks


def ask_store(action, **fields):
    """Send a form to the store. Returns the answer, or None without internet."""
    command = ["curl", "-sS", "--max-time", "15", "-H", "Accept: application/json", API + action]
    for name, value in fields.items():
        command += ["--data-urlencode", f"{name}={value}"]
    try:
        return json.loads(subprocess.run(command, capture_output=True, text=True, timeout=20).stdout)
    except (ValueError, OSError, subprocess.TimeoutExpired):
        return None


class Plan:
    def __init__(self, ask=ask_store, now=time.time):
        self.ask, self.now = ask, now
        self.licence = None
        if os.path.exists(FILE):
            try:
                self.licence = json.load(open(FILE))
            except ValueError:
                pass

    @property
    def selling(self):
        return bool(CHECKOUT and PRODUCT)

    @property
    def pro(self):
        if not self.selling:
            return True
        return bool(self.licence and self.licence["good"] and self.now() - self.licence["checked"] < WITHOUT_INTERNET)

    def save(self):
        with open(FILE, "w") as out:
            json.dump(self.licence, out)
        os.chmod(FILE, 0o600)

    def unlock(self, key):
        """The customer typed in their key."""
        key = key.strip()
        if not 8 <= len(key) <= 100:
            raise ValueError("That doesn't look like a licence key. It is in the email from your purchase.")
        answer = self.ask("activate", license_key=key, instance_name="Rubato on a Mac")
        if answer is None:
            raise ValueError("I couldn't reach the store. Check your internet and try again.")
        if not answer.get("activated"):
            raise ValueError(answer.get("error") or "That key didn't work.")
        if answer.get("meta", {}).get("product_id") != PRODUCT:
            raise ValueError("That key is for a different product.")
        self.licence = {"key": key, "copy": answer["instance"]["id"], "good": True, "checked": self.now()}
        self.save()

    def refresh(self):
        """Did they cancel? Ask now and then. No internet is not a reason to lock anyone out."""
        if not self.selling or not self.licence or self.now() - self.licence["checked"] < CHECK_EVERY:
            return
        answer = self.ask("validate", license_key=self.licence["key"], instance_id=self.licence["copy"])
        if answer is None or "valid" not in answer:
            return
        self.licence.update(good=bool(answer["valid"]), checked=self.now())
        self.save()

    def sign_out(self):
        """Free up the key, so it can be used on another computer."""
        if self.licence:
            self.ask("deactivate", license_key=self.licence["key"], instance_id=self.licence["copy"])
            self.licence = None
            os.remove(FILE)

    def state(self):
        return {"selling": self.selling, "pro": self.pro, "checkout": CHECKOUT, "minutes": FREE_MINUTES,
                "styles": None if self.pro else list(FREE_STYLES), "takes": None if self.pro else FREE_TAKES,
                "key": bool(self.licence)}
