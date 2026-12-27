"""Tests for connecting to the website, without a website."""

import os
import stat
import time

import pytest

from rubato import account, app


@pytest.fixture(autouse=True)
def own_file(tmp_path, monkeypatch):
    monkeypatch.setattr(account, "FILE", str(tmp_path / "account.json"))
    monkeypatch.setattr(account, "WEB", "http://site.test")


class Website:
    def __init__(self):
        self.jams, self.online, self.yes, self.calls = [], True, False, []

    def __call__(self, path, body, token=None):
        self.calls.append(path)
        if not self.online:
            return 0, {}
        if path == "/device/start":
            return 200, {"secret": "s", "code": "BKLM-RSTV", "page": "http://site.test/link#BKLM-RSTV", "seconds": 5}
        if path == "/device/token":
            return 200, {"token": "t" * 64} if self.yes else {"waiting": True}
        if path == "/jams":
            if token != "t" * 64:
                return 401, {}
            self.jams.append(body)
            return 201, {"ok": True}
        return 200, {"ok": True}


def until(check):
    for _ in range(200):
        if check():
            return True
        time.sleep(0.01)
    return False


def connected(site):
    mine = account.Account(ask=site, pause=0.01)
    site.yes = True
    mine.connect()
    assert until(lambda: mine.token)
    return mine


def test_connecting_with_a_code_survives_a_restart():
    site = Website()
    mine = account.Account(ask=site, pause=0.01)
    assert mine.connect().endswith("#BKLM-RSTV") and mine.state()["code"] == "BKLM-RSTV"
    time.sleep(0.05)
    assert not mine.token
    site.yes = True
    assert until(lambda: mine.token) and mine.state()["code"] is None
    assert until(lambda: os.path.exists(account.FILE))
    assert stat.S_IMODE(os.stat(account.FILE).st_mode) == 0o600
    assert account.Account(ask=site).state()["connected"]


def test_a_key_never_goes_to_another_website(monkeypatch):
    connected(Website())
    until(lambda: os.path.exists(account.FILE))
    monkeypatch.setattr(account, "WEB", "http://other.test")
    assert not account.Account().token


def test_jams_wait_for_the_internet():
    site = Website()
    mine = connected(site)
    site.online = False
    mine.add(account.summary("Free jam", "rock", 60, 92, ["A"] * 40 + ["E"] * 20 + ["C#m"]))
    time.sleep(0.05)
    again = account.Account(ask=site)
    assert len(again.waiting) == 1
    site.online = True
    again.send()
    assert not again.waiting and site.jams[0]["chords"] == ["A", "E"]       # the one stray C#m is left out


def test_nothing_is_sent_without_an_account():
    site = Website()
    mine = account.Account(ask=site)
    mine.add(account.summary("Free jam", "rock", 60, 92, ["A"]))
    time.sleep(0.05)
    assert not site.calls and not mine.waiting


def test_disconnected_on_the_website():
    site = Website()
    mine = connected(site)
    mine.token = "old"
    mine.add(account.summary("Free jam", "rock", 60, 92, ["A"]))
    assert until(lambda: not mine.token) and "disconnected" in mine.state()["problem"]


def test_a_summary_has_no_sound_in_it(tmp_path, monkeypatch):
    from test_app import feed
    monkeypatch.setattr(app, "TAKES", str(tmp_path))
    studio = app.Studio()
    studio.account = connected(Website())
    studio.do({"do": "jam", "style": "funk"})
    feed(studio, 9)
    studio.do({"do": "leave"})
    (jam,) = studio.account.waiting or studio.account.ask.jams
    assert set(jam) == {"id", "title", "style", "seconds", "bpm", "chords", "started_at"}
    assert jam["style"] == "funk" and 8 <= jam["seconds"] <= 10
