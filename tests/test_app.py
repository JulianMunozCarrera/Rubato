"""Tests for the app's engine, without a real sound card."""

import json

import numpy as np

from rubato import app, songs
from rubato.songs import find_parts


def feed(studio, seconds, channel=1, loud=0.05):
    random = np.random.default_rng(0)
    for _ in range(int(seconds * 44100 / 512)):
        mic = np.zeros((512, 2), dtype=np.float32)
        mic[:, channel] = random.normal(0, loud, 512)
        studio.on_audio(mic, np.zeros((512, 2), dtype=np.float32), 512, None, None)


def test_finds_the_guitar_and_saves_the_take(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "TAKES", str(tmp_path))
    studio = app.Studio()
    studio.do({"do": "jam", "style": "funk"})
    feed(studio, 9)
    assert studio.channel == 1
    json.dumps(studio.state())
    studio.do({"do": "leave"})
    assert studio.saved and (tmp_path / studio.saved).exists()


def test_silence_is_not_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "TAKES", str(tmp_path))
    studio = app.Studio()
    studio.do({"do": "jam"})
    feed(studio, 9, loud=0)
    studio.do({"do": "leave"})
    assert studio.saved is None


def test_same_parts_get_the_same_name():
    verse, chorus = [1] * 32 + [4] * 32, [9] * 32 + [4] * 32
    chords = np.array([4] * 32 + verse + chorus + verse + chorus).reshape(-1, 8)
    drums = np.array([False] * 4 + [True] * 32)
    parts = find_parts(chords, np.ones(36), drums, np.ones(36))
    assert [p["name"] for p in parts] == ["Intro", "Part A", "Part B", "Part A", "Part B"]


def test_song_names_become_safe_file_names():
    assert songs.file_for("../../Sex On Fire!").endswith("songs/sex-on-fire")


def test_the_window_can_read_a_song_in_every_state():
    from test_player import make
    studio = app.Studio()
    studio.band, _ = make()
    studio.title = "test"
    for order in ({"do": "guitar", "value": 0.5}, {"do": "tap"}, {"do": "repeat"}, {"do": "next"}, {"do": "tap"}):
        studio.do(order)
        feed(studio, 0.5)
        json.dumps(studio.state())
    assert studio.band.volumes["guitar"] == 0.5


def test_the_audio_interface_wins_from_the_microphone():
    mac, card = "MacBook Pro Microphone", "Scarlett Solo USB"
    assert app.best_input([mac, card], mac) == card
    assert app.best_input([mac, "ZoomAudioDevice", "BlackHole 2ch"], mac) == mac
    assert app.best_input([mac, card, "Other USB"], "Other USB") == "Other USB"


def test_plugging_in_a_new_device_and_choosing(monkeypatch):
    import sys
    import types
    devices = [{"name": "MacBook Pro Microphone", "max_input_channels": 1, "max_output_channels": 0},
               {"name": "MacBook Pro Speakers", "max_input_channels": 0, "max_output_channels": 2}]
    opened = []

    class Stream:
        latency = (0.01, 0.02)

        def __init__(self, **settings):
            opened.append(settings["device"])

        def start(self):
            pass

        close = start
    fake = types.SimpleNamespace(Stream=Stream, _terminate=lambda: None, _initialize=lambda: None,
                                 query_devices=lambda kind=None: {"input": devices[0], "output": devices[1], None: devices}[kind])
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    studio = app.Studio()
    studio.open_sound()
    assert studio.card == "MacBook Pro Microphone" and studio.echo
    devices.append({"name": "Scarlett Solo USB", "max_input_channels": 2, "max_output_channels": 2})
    studio.do({"do": "sound"})
    assert studio.card == "Scarlett Solo USB" and studio.speakers == "MacBook Pro Speakers" and not studio.echo
    assert opened[-1] == (2, 1)
    studio.do({"do": "sound", "guitar": "MacBook Pro Microphone", "speakers": "Scarlett Solo USB"})
    assert opened[-1] == (0, 2) and studio.echo
    json.dumps(studio.state())


def test_the_strings_on_screen_are_the_ones_you_play():
    from rubato.tuner import strings
    pitches = np.zeros(88)
    pitches[np.array([40, 47, 52, 56, 59, 64]) - 21] = 0.9          # an open E chord
    assert strings(pitches) == [0.9] * 6
    assert strings(np.zeros(88)) == [0.0] * 6


def test_come_in_now_reaches_the_band():
    studio = app.Studio()
    studio.do({"do": "jam"})
    studio.do({"do": "come_in"})
    assert studio.band.asked
    studio.do({"do": "leave"})
