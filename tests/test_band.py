"""Tests for the live band: count-in, chords, solos, steady tempo, clean sound."""

import numpy as np
import pytest

from rubato.band import Band
from rubato.config import SAMPLE_RATE, BLOCK
from rubato.ears import BarClock, FPS
from rubato.grooves import STYLES, FILLS
from rubato.jam import read_chart, press
from rubato.testband import make_band, pluck

G, D, EM, C = (7, "maj"), (2, "maj"), (4, "min"), (0, "maj")
LOOP = [G, D, EM, C]


def play(band, audio):
    blocks = [band.process(audio[i:i + BLOCK]) for i in range(0, len(audio) - BLOCK + 1, BLOCK)]
    return np.concatenate(blocks)


def beats_of(band):
    return np.array([t for t, step, _ in band.log if step % 4 == 0])


def count_in(bpm, silence=2.0):
    """Four muted hits, then room for the song to start on the next beat."""
    beat = 60 / bpm
    audio = np.zeros(int((silence + 4 * beat) * SAMPLE_RATE), dtype=np.float32)
    random = np.random.default_rng(0)
    for i in range(4):
        start = int((silence + i * beat) * SAMPLE_RATE)
        audio[start:start + 2000] = random.normal(0, 0.15, 2000) * np.exp(-np.arange(2000) / 300)
    return audio


def test_grooves_and_fills_are_16_steps():
    for versions in STYLES.values():
        assert len(versions) == 4
        assert all(len(line) == 16 for groove in versions for line in groove.values())
    for group in FILLS.values():
        assert all(len(line) == 16 for _, fill in group for line in fill.values())


def test_silence_and_hum_do_not_start_the_band():
    t = np.arange(10 * SAMPLE_RATE) / SAMPLE_RATE
    hum = (0.003 * np.sin(2 * np.pi * 60 * t) + np.random.default_rng(1).normal(0, 0.001, len(t))).astype(np.float32)
    band = Band()
    out = play(band, hum)
    assert not band.playing and np.abs(out).max() == 0


@pytest.mark.parametrize("bpm", [70, 100, 130])
def test_count_in_sets_the_speed(bpm):
    band = Band()
    audio = count_in(bpm)
    play(band, np.concatenate([audio, np.zeros(SAMPLE_RATE, dtype=np.float32)]))
    assert band.log, "the band never came in"
    assert abs(band.log[0][0] - len(audio) / SAMPLE_RATE) < 0.05
    assert abs(band.start_period - 60 / bpm) < 0.015


def test_joins_in_and_follows_the_chords():
    audio, beats, chords = make_band(LOOP * 6, lambda b: 90)
    band = Band()
    out = play(band, audio)
    assert np.abs(out).max() <= 1.0
    # Look halfway through each beat, once it has had time to learn the loop.
    heard = [(t, c) for t, step, c in band.log if step % 4 == 2 and 25 < t < beats[-1]]
    right = [c == chords[int(np.searchsorted(beats, t - 0.05)) - 1] for t, c in heard]
    assert np.mean(right) > 0.9
    late = [np.min(np.abs(beats_of(band) - b)) for b in beats if 15 < b < beats[-2]]
    assert np.mean(np.array(late) < 0.08) > 0.9


def test_a_solo_does_not_throw_off_the_tempo():
    audio, beats, _ = make_band(LOOP * 6, lambda b: 90)
    cut = int((beats[48] - 0.03) * SAMPLE_RATE)
    audio[cut:] = 0
    for i, note in enumerate([64, 67, 69, 71, 74, 71, 69, 67] * 12):
        start = int((beats[48] + i / 2 * 60 / 90) * SAMPLE_RATE)
        sound = pluck(note, 0.3, 0.3)
        if start < len(audio):
            audio[start:start + len(sound)] += sound[:len(audio) - start]
    band = Band()
    play(band, audio)
    gaps = np.diff([t for t in beats_of(band) if beats[48] < t < beats[-4]])
    # One odd beat is allowed: the band may hop to the right beat once.
    assert np.sum(np.abs(60 / gaps - 90) > 6) <= 1


def test_the_bar_clock_finds_the_tempo():
    clock = BarClock()
    for frame in range(int(12 * FPS)):
        beat = (frame / FPS) % 0.8 < 1 / FPS              # 75 BPM
        one = (frame / FPS) % 3.2 < 1 / FPS
        clock.step(0.8 if beat else 0.05, 0.7 if one else 0.02)
    bpm, _, sure, sure_one = clock.read()
    assert abs(bpm - 75) < 1.5 and sure > 0.9 and sure_one > 0.9


def test_ends_after_you_stop():
    audio, _, _ = make_band(LOOP * 3, lambda b: 100)
    band = Band()
    play(band, np.concatenate([audio, np.zeros(9 * SAMPLE_RATE, dtype=np.float32)]))
    assert band.log and not band.playing


def test_reads_chords_and_keys_work():
    assert read_chart("G D Em C")[::4] == LOOP
    assert read_chart("F#m, Bb")[::4] == [(6, "min"), (10, "maj")]
    with pytest.raises(ValueError):
        read_chart("hello")
    band = Band()
    press(band, "g")
    assert band.drummer.style == "half"
    press(band, "h")
    assert band.hold


def fake_song():
    """E for 4 bars with no drums, then C#m, then A, 8 bars each."""
    chords = [4] * 32 + [13] * 64 + [9] * 64
    groove = {"kick": "X.......X.......", "snare": "....X.......X...", "hat": "X.x.X.x.X.x.X.x."}
    return {"name": "test", "bpm": 150.0, "bars": 20, "chords": chords, "level": [1] * 20,
            "drums": [False] * 4 + [True] * 16, "grooves": [groove] * 20,
            "memory": np.random.default_rng(0).random((160, 72)).astype(np.float32)}


def test_plays_a_learned_song_after_a_count_in():
    band = Band(song=fake_song())
    hits = []
    hit = band.kit.hit
    band.kit.hit = lambda at, drum, power: (hits.append((at / SAMPLE_RATE, drum)), hit(at, drum, power))
    play(band, np.concatenate([count_in(150), np.zeros(8 * SAMPLE_RATE, dtype=np.float32)]))
    bar = 4 * 60 / 150
    start = band.log[0][0]
    names = {step // 16: chord for _, step, chord in band.log}
    assert names[0] == (4, "maj") and names[4] == (1, "min")
    assert not [d for t, d in hits if d in ("kick", "snare") and t < start + 4 * bar - 0.1]
    assert [d for t, d in hits if d == "kick" and t > start + 4 * bar - 0.05]


def test_can_skip_to_the_next_part():
    band = Band(song=fake_song(), from_bar=5)
    play(band, np.concatenate([count_in(150), np.zeros(SAMPLE_RATE, dtype=np.float32)]))
    before = band.song_bar
    press(band, "n")
    play(band, np.zeros(2 * SAMPLE_RATE, dtype=np.float32))
    assert before == 4 and band.song_bar >= 8


def test_a_song_starts_only_after_a_count_in():
    audio, _, _ = make_band(LOOP * 3, lambda b: 150)
    band = Band(song=fake_song())
    play(band, audio)
    assert not band.playing


def loudest(out, start, end):
    return np.abs(out[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]).max()


def test_listens_first_and_comes_in_once_it_knows_the_riff():
    audio, beats, chords = make_band(LOOP * 6, lambda b: 90)
    band = Band()
    out = play(band, audio)
    assert np.abs(out[:int((beats[16] - 0.1) * SAMPLE_RATE)]).max() == 0       # quiet for the whole first round
    assert beats[16] < band.joined_at < beats[40]                             # then in, in the second or third
    first = next(c for t, step, c in band.log if t > band.joined_at)
    assert first == chords[int(np.argmin(np.abs(beats - band.joined_at - 0.05)))]


def test_come_in_now_and_silence_while_listening():
    audio, beats, _ = make_band(LOOP * 6, lambda b: 90)
    band = Band()
    band.come_in()
    play(band, audio[:int(beats[16] * SAMPLE_RATE)])
    assert band.joined and band.bass_in and band.joined_at < beats[14]


def test_after_a_count_in_the_drums_start_and_the_bass_waits():
    audio, _, _ = make_band(LOOP * 6, lambda b: 100)
    band = Band()
    notes = []
    band.bass.note_on = lambda at, note, power: notes.append(at / SAMPLE_RATE)
    start = count_in(100)
    play(band, np.concatenate([start, audio[int(2 * SAMPLE_RATE):]]))
    assert band.joined_at < len(start) / SAMPLE_RATE + 0.1
    assert notes and notes[0] > band.joined_at + 4 * 2.4
