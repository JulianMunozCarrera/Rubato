"""Tests for playing a split song: exact sound, count-in, speed, repeat."""

import numpy as np

from rubato.config import BLOCK, SAMPLE_RATE
from rubato.player import STEMS, Player

BEAT = 22050                               # 120 BPM


def make(**extra):
    song = {"name": "test", "bpm": 120.0, "bars": 12, "beat_times": [0.5 + i * 0.5 for i in range(49)],
            "parts": [{"start": 0, "end": 4, "name": "Intro"}, {"start": 4, "end": 12, "name": "Part A"}]}
    random = np.random.default_rng(0)
    stems = {n: random.integers(-3000, 3000, (26 * SAMPLE_RATE, 2)).astype(np.int16) for n in STEMS}
    return Player(song, stems, **extra), stems


def run(player, seconds):
    sound, bars = [], []
    for _ in range(int(seconds * SAMPLE_RATE / BLOCK)):
        sound.append(player.process(None))
        bars.append(player.bar)
    return np.concatenate(sound), np.array(bars)


def test_normal_speed_is_the_exact_record_right_after_the_count_in():
    player, stems = make()
    player.volumes = {n: 1.0 for n in STEMS}
    player.smooth = dict(player.volumes)
    player.start(4)
    sound, _ = run(player, 10)
    one = SAMPLE_RATE // 4 + 8 * BEAT                       # the first beat after the count-in
    song = int(player.beats[16])
    mix = 0.8 * sum(stems[n][song + 20000:song + 60000].astype(np.float32) for n in STEMS) / 32768
    assert np.abs(sound[one + 20000:one + 60000] - mix).max() < 0.01


def test_slower_takes_longer():
    player, _ = make(speed=0.5)
    player.start(0)
    _, bars = run(player, 14)
    assert abs(player.bpm - 60) < 1
    assert abs(bars[-1] - (14 - 0.25 - 4) / 4) < 0.1       # 4 clicks of one second first


def test_repeats_a_part_and_skips():
    player, _ = make()
    player.start(0)
    player.toggle_repeat()
    _, bars = run(player, 20)
    assert bars.max() < 4.05
    player.toggle_repeat()
    player.go_to(8)
    _, bars = run(player, 3)
    assert 8 <= bars[-1] < 10.5


def test_ends_by_itself():
    player, _ = make()
    player.start(10)
    sound, _ = run(player, 12)
    assert not player.playing and np.abs(sound[-BLOCK:]).max() < 0.05
