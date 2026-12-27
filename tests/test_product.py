"""Tests for the parts around the music: plan, takes and tuner."""

import io

import numpy as np
import pytest
import soundfile as sf

from rubato import app, plan, takes, tuner

GOOD = {"activated": True, "valid": True, "instance": {"id": "copy-1"}, "meta": {"product_id": 7}}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(plan, "FILE", str(tmp_path / "licence.json"))
    monkeypatch.setattr(plan, "CHECKOUT", "https://example.com/buy")
    monkeypatch.setattr(plan, "PRODUCT", 7)


def test_everything_is_free_until_there_is_a_store():
    assert not plan.Plan().selling and plan.Plan().pro


def test_a_key_unlocks_pro_and_survives_a_restart(store):
    mine = plan.Plan(ask=lambda *a, **k: GOOD)
    assert not mine.pro
    mine.unlock("ABCD-1234-EFGH")
    assert mine.pro and plan.Plan().pro


@pytest.mark.parametrize("answer", [None, {"activated": False, "error": "no"}, {**GOOD, "meta": {"product_id": 8}}])
def test_bad_keys_do_not_unlock(store, answer):
    mine = plan.Plan(ask=lambda *a, **k: answer)
    with pytest.raises(ValueError):
        mine.unlock("ABCD-1234-EFGH")
    assert not mine.pro


def test_cancelling_ends_pro_but_no_internet_does_not(store):
    clock = [0.0]
    answers = [GOOD, None, {"valid": False}]
    mine = plan.Plan(ask=lambda *a, **k: answers.pop(0), now=lambda: clock[0])
    mine.unlock("ABCD-1234-EFGH")
    clock[0] += 5 * 86400
    mine.refresh()
    assert mine.pro
    mine.refresh()
    assert not mine.pro


def test_free_grooves(store):
    studio = app.Studio()
    with pytest.raises(ValueError):
        studio.do({"do": "jam", "style": "funk"})
    studio.do({"do": "jam", "style": "rock"})
    studio.do({"do": "leave"})


def test_takes_can_be_heard_and_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(takes, "FOLDER", str(tmp_path))
    quiet = 0.01 * np.random.default_rng(0).normal(0, 1, (44100, 2))
    sf.write(tmp_path / "2026-12-26 20.00.02 Free jam.wav", quiet, 44100)
    (one,) = takes.all_takes()
    assert (one["title"], one["time"], one["seconds"]) == ("Free jam", "20:00", 1)
    sound, _ = sf.read(io.BytesIO(takes.mix(one["name"])))
    assert sound.std() > 5 * quiet.std() and np.abs(sound).max() <= 1
    takes.delete(one["name"])
    assert not takes.all_takes()


@pytest.mark.parametrize("name", ["../secret.wav", "/etc/passwd", "nothing.wav", "..", ""])
def test_only_takes_can_be_opened(tmp_path, monkeypatch, name):
    monkeypatch.setattr(takes, "FOLDER", str(tmp_path / "takes"))
    (tmp_path / "secret.wav").write_text("x")
    with pytest.raises(ValueError):
        takes.mix(name)


@pytest.mark.parametrize("hz,note", [(82.41, "E"), (110, "A"), (146.83, "D"), (196, "G"), (246.94, "B"), (329.63, "E")])
def test_tunes_every_string(hz, note):
    t = np.arange(8192) / 44100
    string = lambda f: 0.02 * sum(np.sin(2 * np.pi * f * k * t) / k ** a for k, a in ((1, 1.5), (2, 0.3), (3, 1), (4, 1)))
    assert tuner.reading(string(hz)) == {"note": note, "octave": tuner.reading(string(hz))["octave"], "cents": 0}
    assert -22 <= tuner.reading(string(hz * 2 ** (-20 / 1200)))["cents"] <= -18
    assert tuner.reading(np.zeros(8192)) is None
