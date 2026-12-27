"""Tests for the band's chord memory: slips and single notes must not move it."""

import numpy as np

from rubato.chord_memory import Harmony

A, E, D, FSM, BM = 9, 4, 2, 18, 23


def heard(chord, full=True, sure=0.8):
    """What the ears report for a full chord, or for just one note of it."""
    votes = np.full(25, np.log((1 - sure) / 24 + 0.003))
    votes[chord] = np.log(sure)
    picture = np.zeros(78, dtype=np.float32)
    root = chord % 12
    for step in (0, 7, 3 if chord > 11 else 4) if full else (0,):
        picture[36 + 12 + (root + step) % 12] = 0.9
        picture[12 + (root + step) % 12] = 0.9
    return votes, picture


def play(harmony, chords, slips=None):
    """Returns what the band chose for each half beat, BEFORE hearing it."""
    chosen = []
    for number, chord in enumerate(chords):
        chosen.append(harmony.choose(number))
        harmony.hear(number, *(slips or {}).get(number, heard(chord)))
    return chosen


def test_changes_with_you_once_it_knows_the_song():
    song = ([A] * 4 + [E] * 4 + [FSM] * 4 + [D] * 4) * 6
    chosen = play(Harmony(), song)
    assert np.mean([a == b for a, b in zip(chosen[48:], song[48:])]) > 0.9


def test_knows_riffs_that_are_not_four_bars_long():
    song = ([E] * 4 + [FSM] * 4 + [A] * 4) * 8            # 6 beats, like Edge of Desire
    chosen = play(Harmony(), song)
    assert np.mean([a == b for a, b in zip(chosen[48:], song[48:])]) > 0.9


def test_wrong_notes_do_not_move_the_band():
    song = ([A] * 8 + [D] * 8) * 5
    slips = {n: heard(n * 5 % 12, full=False) for n in range(33, 80, 5)}
    clean, messy = play(Harmony(), song), play(Harmony(), song, slips)
    assert np.mean([a == b for a, b in zip(clean[32:], messy[32:])]) > 0.95


def test_a_solo_over_the_chords_does_not_move_the_band():
    song = ([A] * 8 + [D] * 8) * 4
    lead = [1, 4, 6, 9, 11, 9, 6, 4]
    slips = {n: heard(lead[n % 8], full=False) for n in range(48, 64)}
    chosen = play(Harmony(), song, slips)
    assert np.mean([a == b for a, b in zip(chosen[48:], song[48:])]) > 0.85


def test_moving_one_finger_is_still_the_same_chord():
    """Creep: over a B you lift a finger and it becomes Bsus4. The bass must not care."""
    G, B, C, CM = 7, 11, 0, 12

    def accent(chord, trick):
        root = chord % 12
        votes, picture = heard(trick)                        # the network is fooled
        picture[36:72] = 0
        picture[36 + root] = 0.9                             # but the low note stays, and its fifth
        picture[48 + (root + 7) % 12] = picture[48 + (root + 5) % 12] = 0.9
        return votes, picture

    song = ([G] * 16 + [B] * 16 + [C] * 16 + [CM] * 16) * 3
    slips = {n: accent(B, 4) for n in range(16, 192) if song[n] == B and n % 8 in (3, 4)}
    chosen = play(Harmony(), song, slips)
    assert all(chosen[n] % 12 == B for n in slips if n > 64)


def test_knows_when_the_song_came_around():
    harmony = Harmony()
    song = ([7] * 16 + [11] * 16 + [0] * 16 + [12] * 16) * 2          # Creep: 8 bars
    when = 0
    for number, chord in enumerate(song):
        harmony.choose(number)
        harmony.hear(number, *heard(chord))
        when = when or (number + 1) * bool(harmony.heard_round())
    assert 64 < when <= 80 and harmony.heard_round() == 64
    assert harmony.so_far()[:3] == [7, 11, 0]


def test_a_restart_keeps_the_memory():
    harmony = Harmony()
    song = ([A] * 4 + [E] * 4 + [FSM] * 4 + [D] * 4) * 4
    play(harmony, song)
    harmony.carry_on(0)
    assert np.mean([a == b for a, b in zip(play(harmony, song), song)]) > 0.9
