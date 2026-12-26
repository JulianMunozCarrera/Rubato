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
