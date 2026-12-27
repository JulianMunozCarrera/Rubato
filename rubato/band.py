"""
The band. It decides when to come in, what to play and when to stop.

The rules are the ones a good human rhythm section uses:
  - Listen first. Play along silently in your head, and come in on beat 1
    once you know the tempo AND your guesses about the chords are right.
  - Once playing, hold the groove. Follow the guitarist gently.
  - Remember the chords, so you can change WITH them, not after.
  - Play softer when they play softer, harder when they dig in.
  - Fill at the end of a phrase, crash into the next one.
"""

import threading

import numpy as np

from .band_sounds import RealBass, RealDrums, soft_limit
from .bassist import Bassist
from .config import BLOCK, BLOCK_TIME, SAMPLE_RATE, chord_name
from .ears import NO_CHORD, Ears
from .follower import Follower
from .grooves import STYLES, Drummer
from .chord_memory import Harmony

SOFTEST = 0.006        # guitar quieter than this counts as silence
THINK_EVERY = 6        # blocks, so about 14 times a second
ENTER_SURE = 0.6       # how sure to be before coming in
ENTER_WAIT = 1.8       # and for how long
READY = 0.6            # how often our guesses must be right before you can hear us
HOP = (32, 110)        # how often you must insist before we hop to your beat: silent, and when you can hear us
LISTEN_MOST = (8, 22)   # come in after this many bars or seconds, even if the chords never repeat
SWITCH = (0.7, 4.5)    # same, but for jumping to a new speed in the middle of a song


def as_chord(number):
    return (None, None) if number == NO_CHORD else (int(number) % 12, "min" if number >= 12 else "maj")


def as_number(chord):
    return NO_CHORD if chord[0] is None else chord[0] + (12 if chord[1] == "min" else 0)


class Band:
    def __init__(self, sound_delay=0.0, style="rock", bpm=None, chart=None, follow=True,
                 bass=True, drums=True, drum_volume=1.0, bass_volume=1.0, seed=0, microphone=False, live=False, song=None, from_bar=1, find_part=False, listen=True):
        self.sound_delay = sound_delay
        self.song = song             # a song from songs.py, or None to just jam
        self.from_bar = from_bar
        self.shift = 0               # half beat of the song = half beat of the band + shift
        self.follower = Follower(song["memory"], song["chords"]) if song else None
        self.find_part = find_part   # experimental: jump by itself when you skip to another part
        self.jump = 0                # bars to skip at the next bar line
        self.elsewhere = 0
        if song:
            bpm = bpm or song["bpm"]
        self.bpm_hint, self.chart, self.follow = bpm, chart, follow
        self.play_bass, self.play_drums = bass, drums
        self.drum_volume, self.bass_volume = drum_volume, bass_volume

        self.ears = Ears(bpm)
        self.kit = RealDrums(seed)
        self.bass = RealBass(seed)
        self.drummer = Drummer(style, seed)
        self.bassist = Bassist(seed)
        self.random = np.random.default_rng(seed)

        self.blocks = 0
        self.loud, self.usual, self.quiet_for = 0.0, 0.02, 0.0
        self.microphone, self.presence = microphone, 0.0     # presence: how much of the last second you filled
        self.view = None             # the latest answer from the ears
        self.played_since = None     # when you started playing

        self.changes, self.last_heard = [], -1   # when your chords changed
        self.resting = False         # True when the drums stay out in this part of the song
        self.playing = False
        # From `playing` on we count along and guess the chords. From `joined` on you can hear it.
        self.listen = listen and not chart and not song      # with a song or a chord chart we know enough
        self.joined, self.bass_in, self.joined_at, self.asked = False, False, None, False
        self.started_listening = self.stopped = 0.0
        self.period = self.start_period = 0.0
        self.next_step = 0.0         # when the next 16th note lands
        self.step = 0                # counts 16th notes, 0 = beat 1 of the first bar
        self.level = 1
        self.offset = 0.0            # how early or late you play against us
        self.jumps = 0
        self.feel = 0.0              # the part of that which is just your style
        self.gaps = []               # the offset over the last 5 seconds
        self.came_in = 0.0
        self.led = False             # True when you counted us in
        self.sure_since = self.doubt_since = self.bar_doubt = None
        self.taps, self.strums, self.last_level = [], [], 0.0
        self.dip, self.hit_level = 1.0, 0.0

        self.harmony = Harmony()     # remembers the chords, see chord_memory.py
        self.unheard = []            # half beats we still have to label: (number, start, end)
        self.chord = (None, None)
        self.hold = False
        self.log = []                # (time, step, chord), for testing

        # Live, thinking happens in its own thread so the sound never stutters.
        self.live = live
        self.wake = threading.Event()
        self.snapshot = None
        self.again = None            # ask the ears to start over, with this bpm
        if live:
            threading.Thread(target=self._think_forever, daemon=True).start()

    @property
    def now(self):
        return self.blocks * BLOCK_TIME

    @property
    def bpm(self):
        return 60 / self.period if self.period else 0.0

    # ------------------------------------------------ listening

    def process(self, block):
        block = np.asarray(block, dtype=np.float32)
        self.blocks += 1
        loudness = float(np.sqrt(np.mean(block ** 2)))
        self.loud += 0.015 * (loudness - self.loud)
        # Through a microphone every drum hit leaves a tiny click behind, even after echo
        # cancelling. So don't trust one loud moment, ask how full the last second was.
        self.presence += 0.013 * ((loudness > SOFTEST) - self.presence)
        there = loudness > SOFTEST and (not self.microphone or not self.joined or self.presence > 0.3)
        if there:
            self.quiet_for = 0.0
            self.usual += 0.0006 * (loudness - self.usual)
            if self.played_since is None:
                self.played_since = self.now
        else:
            self.quiet_for += BLOCK_TIME

        self.ears.push(block)
        self._notice_count_in(loudness)
        if self.blocks % THINK_EVERY == 0:
            if self.live:
                self.snapshot = self.ears.snapshot()
                self.wake.set()
            else:
                self._think(self.ears.snapshot())
        if self.view is not None:
            view, self.view = self.view, None
            self._steer(*view)

        if self.playing:
            horizon = self.now + self.sound_delay + 2 * BLOCK_TIME
            while self.playing and self.next_step <= horizon:
                self._play_step()

        out = np.zeros((BLOCK, 2), dtype=np.float32)
        drums, bass = self.kit.render(), self.bass.render()
        if self.play_drums:
            out += 0.62 * self.drum_volume * drums
        if self.play_bass:
            out += 0.62 * self.bass_volume * bass
        return soft_limit(out)

    def _think(self, snapshot):
        if self.again is not None:
            order, self.again = self.again, None
            if order == "fresh":
                self.ears.reset(self.bpm_hint)
            else:
                period, beat_one = order
                place = ((self.ears.heard_until - beat_one) / period) % 4
                self.ears.clock.expect(60 / period, place)
        self.ears.think(snapshot)
        self.view = self.ears.position()

    def close(self):
        """Stop the thinking thread, when this band is done."""
        self.live = False
        self.wake.set()

    def _think_forever(self):
        while self.live:
            self.wake.wait()
            self.wake.clear()
            if not self.live:
                return
            try:
                self._think(self.snapshot)
            except Exception as problem:        # never let one bad moment end the show
                print("\nthe ears tripped:", problem)

    # ------------------------------------------------ starting

    def _notice_count_in(self, loudness):
        """Four even muted hits before the band is in = "one, two, three, four!" """
        if self.playing:
            return
        rising = loudness > 0.01 and loudness > 2.5 * self.last_level
        self.last_level = max(loudness, self.last_level * 0.82)
        self.dip = min(self.dip, loudness)
        if not rising or (self.strums and self.now - self.strums[-1] < 0.18):
            return
        if self.strums and self.now - self.strums[-1] > 1.4:
            self.strums = []
        # A muted hit dies at once. A note of a riff keeps ringing, so that is no count-in.
        if self.strums and self.dip > 0.15 * self.hit_level:
            self.strums = []
        self.dip, self.hit_level = 1.0, loudness
        self.strums = self.strums[-7:] + [self.now - 0.012]
        # Only the first 4 hits after a silence count. Otherwise it is just music.
        if len(self.strums) == 4:
            gaps = np.diff(self.strums)
            if gaps.min() > 0.32 and np.ptp(gaps) < 0.13 * gaps.mean():
                self._lead(float(gaps.mean()), self.strums[-1] + float(gaps.mean()))

    def _song_period(self, period):
        """Half or double speed is fine. Way off is probably a slip, so use the real tempo."""
        right = 60 / self.song["bpm"]
        nearest = min((period * k for k in (0.5, 1, 2)), key=lambda p: abs(np.log(p / right)))
        return nearest if abs(nearest / right - 1) < 0.12 else right

    def tap(self):
        """The tap key: tap 4 times and the band locks to it, any time."""
        if self.taps and self.now - self.taps[-1] > 1.5:
            self.taps = []
        self.taps = self.taps[-3:] + [self.now]
        if len(self.taps) == 4:
            gap = float(np.diff(self.taps).mean())
            self._lead(gap, self.taps[-1] + gap)
            self.taps = []

    def _lead(self, period, beat_one):
        """You told us the tempo, so trust it completely."""
        if self.song:
            period = self._song_period(period)
        if self.song and self.playing:
            # A new speed in the middle of the song: carry on from the next bar.
            kept, self.from_bar = self.from_bar, min(self.song["bars"], self.song_bar + 2)
            self.start(period, beat_one)
            self.from_bar = kept
        else:
            self.start(period, beat_one)
        self.led = True
        self.join(bass=not self.listen or self.bass_in)      # you gave us the beat, but not the chords
        self.again = (self.period, beat_one)

    def start(self, period, beat_one):
        """Come in on the given beat 1, or join the bar at the next beat after it."""
        self.period = self.start_period = float(np.clip(period, 60 / 190, 60 / 48))
        self.step, self.next_step = 0, beat_one
        while self.next_step < self.now + self.sound_delay + 3 * BLOCK_TIME:
            self.next_step += self.period
            self.step += 4
        self.came_in = self.now
        self.led = False
        if not self.playing:
            self.started_listening = self.now
            if self.now - self.stopped > 20:
                self.harmony = Harmony()         # a long break, so probably something new
        self.harmony.carry_on(self.step // 2)
        self.offset, self.feel, self.gaps, self.jumps = 0.0, 0.0, [], 0
        self.unheard = []
        self.doubt_since = self.bar_doubt = None
        self.playing = True
        if not self.listen or self.asked:
            self.join()
        if self.song:
            self.shift = 8 * (self.from_bar - 1)
            self.follower.place(self.shift + self.step // 2)
            self.elsewhere = 0
        self.drummer.crash_next = self.step % 16 == 0
        self._plan_bar()

    def join(self, bass=True):
        """From now on you can hear us. After a count-in the drums start, and the bass joins once it knows the chords."""
        if not self.joined:
            self.joined, self.joined_at = True, self.now
            self.drummer.crash_next = True
        if bass:
            self.bass_in, self.asked = True, False

    def come_in(self):
        """You don't want to wait. Then we come in at the next bar, or as soon as we have a tempo."""
        if not self.bass_in:
            self.asked = True

    @property
    def progress(self):
        """How far we are with learning, 0 to 1. Only for showing."""
        waited = self.now - self.started_listening
        return min(1.0, waited / min(LISTEN_MOST[1], LISTEN_MOST[0] * 4 * self.period))

    def _ready(self):
        """At every bar line: do we know this well enough to come in?"""
        if self.asked:
            return True
        waited = self.now - self.started_listening
        if self.harmony.heard_round() and self.harmony.score > READY:
            return True
        return waited > LISTEN_MOST[0] * 4 * self.period or waited > LISTEN_MOST[1]

    # ------------------------------------------------ following

    def _steer(self, bpm, beat_time, number, sure, sure_one):
        self.guess = (bpm, sure)
        self._notice_change()
        if not self.playing:
            self._maybe_enter(bpm, beat_time, number, sure, sure_one)
            return
        if not self.follow or self.quiet_for > 0.4 or sure < 0.35:
            return
        playing_for = self.now - self.came_in
        # Half or double speed is the same music counted differently. Keep our count.
        their_beat = 60 / bpm
        for ratio in (0.5, 2):
            if abs(np.log2(bpm * ratio / self.bpm)) < 0.09:
                bpm, sure_one = bpm * ratio, 0.0
        period = 60 / bpm

        if abs(np.log2(bpm / self.bpm)) < 0.09:
            if self.doubt_since:
                self.doubt_since[0] -= THINK_EVERY * BLOCK_TIME
                if self.doubt_since[0] <= 0:
                    self.doubt_since = None
            # How far is your beat from ours?
            our_beat = self.next_step - (self.step % 4) * self.period / 4
            gap = min(self.period, their_beat)       # if they count double, any of their beats will do
            error = (beat_time - our_beat + gap / 2) % gap - gap / 2

            if self._follow(error, sure, playing_for) and not self.song:
                self.start(period, beat_time - number * period)    # we were on the wrong beat, so rejoin
                return
            if not self.song:        # in a song, your count-in already told us where beat 1 is
                self._check_bar(beat_time, number, sure, sure_one)
            return

        # You are at a clearly different speed. Collect evidence, then follow.
        # Early on we may simply have guessed wrong, so less proof is needed.
        if self.song:
            return                   # we know how fast this song goes
        # If you counted us in we trust that, unless you really insist.
        need, wait = (0.85, 10.0) if self.led else (0.5, 1.6) if playing_for < 15 else SWITCH
        apart = 9 if self.doubt_since is None else np.log2(bpm / self.doubt_since[1])
        same = abs(apart - np.round(apart)) < 0.07 and abs(apart) < 1.5     # double or half also counts
        step = THINK_EVERY * BLOCK_TIME
        if sure < need:
            if self.doubt_since:
                self.doubt_since[0] -= 0.5 * step
                if self.doubt_since[0] <= 0:
                    self.doubt_since = None
        elif not same:
            self.doubt_since = [step, bpm]
        else:
            self.doubt_since[0] += step
            if self.doubt_since[0] > wait:
                # Already playing? Then keep the same feel, not suddenly double.
                options = [b for b in (bpm / 2, bpm) if 54 < b < 138] or [self._count(bpm)]
                closest = min(options, key=lambda b: abs(np.log2(b / self.bpm)))
                self.start(60 / closest, beat_time - number * 60 / bpm)

    def _follow(self, error, sure, playing_for):
        """
        Stay with you without chasing you.

        Everyone plays a bit ahead or behind the drums. If we "fixed" that, we
        would slow down, you would slow down with us, and so on forever. So:
          - a gap that stays the SAME is just your feel. Leave it alone.
          - a gap that keeps GROWING means your tempo changed. Follow that.
        Returns True if we turn out to be on the wrong beat completely.
        """
        # A sudden jump is not a tempo change. The ears just changed their mind
        # about which hit is the beat. Ignore it, unless they insist.
        if self.song and (self.resting or abs(error - self.feel) > 0.1):
            return False             # in a song we already know the beat, so only listen for small changes
        if self.gaps and abs(error - self.gaps[-1][1]) > 0.09:
            self.jumps += 1
            if self.jumps < (HOP[1] if self.joined else HOP[0]):
                return False
            self.gaps, self.jumps = [], 0
            if abs(error) > 0.12 and sure > 0.75:
                return True
        self.jumps = 0
        self.gaps = [g for g in self.gaps if g[0] > self.now - 5] + [(self.now, error, sure)]
        times, gaps, weight = (np.array(v) for v in zip(*self.gaps))
        times = times - self.now
        recent = times > -1.2
        self.offset = float(np.average(gaps[recent], weights=weight[recent]))

        # 1. Tempo: how fast is the gap growing?
        if len(times) > 20 and times[0] < -2:
            middle = np.average(times, weights=weight)
            spread = np.average((times - middle) ** 2, weights=weight)
            growing = np.average((times - middle) * (gaps - np.average(gaps, weights=weight)), weights=weight) / spread
            growing = np.sign(growing) * max(0.0, abs(growing) - 0.0025)
            change = float(np.clip(0.09 * sure * growing, -0.005, 0.005))
            before = self.period
            room = 1.06 if self.song else 1.3          # songs don't change speed much
            self.period = float(np.clip(before * (1 + change), self.start_period / room, self.start_period * room))
            change = self.period / before - 1
            # Rewrite our memory as if we had always played at the new tempo.
            self.gaps = [(t, g - change * (t - self.now), w) for t, g, w in self.gaps]

        # 2. Place: right after joining, line up fully. Later only fix what you could really hear.
        if playing_for < 4 and not self.led:
            move = 0.12 * sure * self.offset
        else:
            # Slowly learn what is normal for you, and only fix what is left over.
            self.feel = float(np.clip(self.feel + 0.012 * (self.offset - self.feel), -0.1, 0.1))
            left = self.offset - self.feel
            left = np.sign(left) * max(0.0, abs(left) - 0.035)
            move = float(np.clip(0.06 * sure * left, -0.003, 0.003))
        self.next_step += move
        self.gaps = [(t, g - move, w) for t, g, w in self.gaps]
        return False

    def _notice_change(self):
        """Remember when the chord changed, to know how long you usually hold one."""
        now = self.ears.chord_now
        best = int(np.argmax(now[:24]))
        if now[best] > 0.55 and best != self.last_heard:
            self.last_heard = best
            self.changes = self.changes[-8:] + [self.now]

    def _count(self, bpm):
        """
        The same music can be counted at 67 or at 134. Go by the chords:
        most songs hold a chord for 2 or 4 beats, hardly ever for 8.
        """
        if self.drummer.style == "punk":
            return bpm if bpm > 100 else 2 * bpm
        if bpm < 112:
            return bpm
        gaps = [g for g in np.diff(self.changes) if 0.5 < g < 9]
        beats_each = np.median(gaps) * bpm / 60 if len(gaps) >= 2 else 4.0
        return bpm / 2 if bpm > 124 or beats_each > 5.4 else bpm

    def _maybe_enter(self, bpm, beat_time, number, sure, sure_one):
        # Collect evidence. One doubtful moment slows us down, but doesn't reset it.
        step = THINK_EVERY * BLOCK_TIME
        if self.song or self.quiet_for > 2.5 or self.played_since is None:
            self.sure_since = None   # a song always starts with your count-in
            return
        if self.quiet_for > 0.6:
            return                   # a rest in the riff. Wait, but don't forget what we heard.
        apart = 9 if self.sure_since is None else np.log2(bpm / self.sure_since[1])
        if sure < ENTER_SURE - (0.15 if self.bpm_hint else 0):
            if self.sure_since:
                same = abs(apart - np.round(apart)) < 0.06      # not sure, but still the same speed
                self.sure_since[0] += (0.35 if same and sure > 0.4 else -0.4) * step
            return
        if abs(apart - np.round(apart)) > 0.06 or abs(apart) > 1.5:
            # One odd moment should not erase a speed we were getting sure of.
            if self.sure_since and self.sure_since[0] > 0.5:
                self.sure_since[0] -= 1.5 * step
            else:
                self.sure_since = [step, bpm]
            return
        self.sure_since[0] += step
        if self.sure_since[0] > ENTER_WAIT and self.now - self.played_since > 5 and sure_one > 0.6:
            # Very fast usually means we are counting double. Half time fits
            # the same music and leaves the guitar more room.
            period = self._song_period(60 / bpm) if self.song else 60 / self._count(bpm)
            beat_one = beat_time - number * 60 / bpm
            # Wait for the next beat 1, unless it is far away.
            soonest = self.now + self.sound_delay + 3 * BLOCK_TIME
            while beat_one < soonest:
                beat_one += 4 * period
            self.start(period, beat_one)

    def _check_bar(self, beat_time, number, sure, sure_one):
        """Are we counting 1 where you count 1? If not, for long enough, fix it."""
        ours = (self.step // 4 - round((self.next_step - (self.step % 4) * self.period / 4 - beat_time) / self.period)) % 4
        wrong = (number - ours) % 4
        if wrong == 0 or sure < 0.6 or sure_one < 0.85:
            self.bar_doubt = None
        elif self.bar_doubt is None or self.bar_doubt[1] != wrong:
            self.bar_doubt = (self.now, wrong)
        elif self.now - self.bar_doubt[0] > 5 * self.period and self.step % 4 == 0:
            self.step += 4 * wrong
            self.harmony.move(2 * wrong)
            self.unheard = [(k + 2 * wrong, a, b) for k, a, b in self.unheard]
            self.bar_doubt = None
            self._plan_bar()

    # ------------------------------------------------ chords

    def _heard_in(self, start, end):
        """(chord votes, notes) between two moments, or None if that was too short."""
        seen = [(v, p) for t, v, p in self.ears.diary if start + 0.04 <= t < end]
        if len(seen) < 4:
            return None
        votes, notes = zip(*seen)
        return np.mean(votes, axis=0), np.max(notes, axis=0)

    def _look_back(self):
        """Learn from the half beats that are over by now."""
        while self.unheard and self.unheard[0][2] < self.ears.heard_until:
            number, start, end = self.unheard.pop(0)
            if self.song:
                self._follow_song(number, start, end)
                continue
            heard = self._heard_in(start, end)
            if heard:
                self.harmony.hear(number, *heard)

    def _follow_song(self, number, start, end):
        """Check if you went to a different part of the song, and go there too."""
        self.follower.step(self.ears.notes_between(start + 0.04, end + 0.04))
        ours = number + self.shift
        if not 0 <= ours < self.follower.size:
            return
        place, sure = self.follower.alternative(ours)
        if place != ours and sure > 0.75:
            self.elsewhere += 1
        else:
            self.elsewhere = max(0, self.elsewhere - 1)
        if self.find_part and self.elsewhere >= 10:
            self.shift += place - ours
            self.elsewhere = 0
            self.drummer.crash_next = True

    @property
    def song_bar(self):
        """Which bar of the song we are in, starting from 0."""
        return (self.step // 2 + self.shift) // 8

    def _choose_chord(self, place):
        """
        Reacting to a chord is always a little late. If we have been here before
        we change WITH you. If not, we follow as fast as we can be sure.
        """
        half = self.step // 2
        shift = self.offset
        self.unheard.append((half, self.next_step + shift, self.next_step + self.period / 2 + shift))
        if self.chart:
            self.chord = self.chart[(half // 2) % len(self.chart)]
            return
        if self.hold:
            return
        self._look_back()
        if self.song:
            place_in_song = int(np.clip(half + self.shift, 0, len(self.song["chords"]) - 1))
            self.chord = as_chord(self.song["chords"][place_in_song])
            return
        glimpse = self._heard_in(self.unheard[0][1], self.ears.heard_until) if self.unheard else None
        best = self.harmony.choose(half, glimpse)
        if best is not None:
            self.chord = as_chord(best)

    def _coming(self):
        """The chord of the next half beat, if we know it."""
        half = self.step // 2 + 1
        if self.song:
            return as_chord(self.song["chords"][int(np.clip(half + self.shift, 0, len(self.song["chords"]) - 1))])
        if self.chart:
            return self.chart[(half // 2) % len(self.chart)]
        guess, trust = self.harmony.recall(half)
        return as_chord(int(np.argmax(guess))) if trust > 0.5 and guess.max() > 0.5 else None

    # ------------------------------------------------ playing

    @property
    def soloing(self):
        """Only one or two notes ringing, and they are high."""
        p = self.ears.pitches
        ringing = np.where(p > 0.4)[0]
        return 0 < len(ringing) <= 2 and ringing.min() + 21 > 54

    def _plan_song_bar(self):
        """In a song, the recording tells us how to play this bar."""
        bar = int(np.clip(self.song_bar, 0, self.song["bars"] - 1))
        self.level = int(np.clip(self.song["level"][bar], 0, 3))
        self.resting = not self.song["drums"][bar]
        self.drummer.new_bar(bar, self.level, False)
        self.drummer.use_ride = False
        groove = dict(self.song["grooves"][bar])
        line = groove.pop("bass", None)
        if self.level == 3:
            groove["half"] = groove.pop("hat")       # open the hi-hat a little in the big parts
        self.drummer.song_groove = groove
        # Crash into a new part, and when the drums come back in.
        if bar and bar % 8 == 0 and self.level >= 2 or bar and not self.song["drums"][bar - 1] and not self.resting:
            self.drummer.crash_next = True
        ending = bar + 1 < self.song["bars"] and not self.song["drums"][bar + 1]
        if ending:
            self.drummer.fill = None                 # don't fill into silence
        self.bassist.new_bar(bar, "rock", self.level)
        if line:
            self.bassist.line = line             # the rhythm of the real bass player

    def _plan_bar(self):
        if self.song:
            self._plan_song_bar()
            return
        push = self.loud / (self.usual + 1e-6)
        solo = self.soloing
        if solo:
            push = max(1.0, push * 1.35)   # single notes are quieter, that is not you backing off
        wanted = 0 if push < 0.4 else 1 if push < 0.9 else 2 if push < 1.6 else 3
        self.level += int(np.sign(wanted - self.level))      # one step at a time, like people do
        bar = self.step // 16
        self.drummer.new_bar(bar, self.level, solo)
        self.bassist.new_bar(bar, self.drummer.style, self.level)
        if self.harmony.sure < 0.4 and not self.chart:
            self.bassist.line = "R-------R-------"        # not sure of the chord? Then keep it simple.

    def _play_step(self):
        place, when = self.step % 16, self.next_step
        if place == 0:
            if self.jump:
                self.shift += 8 * self.jump
                self.jump = 0
                self.drummer.crash_next = True
            if not self.bass_in and self._ready():
                self.join()
            if self.song and self.song_bar >= self.song["bars"]:
                self._finish(when)
                return
            if self.quiet_for > (9 if self.song else min(5, 5 * self.period)):
                self._finish(when)
                return
            if self.step // 16 % 8 == 0 and self.log and not self.song:
                self.drummer.crash_next = True
            self._plan_bar()
        if place % 2 == 0:
            self._choose_chord(place)

        def at(t):
            return int(round((t - self.sound_delay) * SAMPLE_RATE))

        if not self.joined:
            self._next_step(when)
            return

        # A tiny bit of human wobble. Bass and kick stay tight.
        for drum, power in [] if self.resting else self.drummer.step(place, self.level):
            loose = 0.001 if drum in ("kick", "crash") else 0.003
            self.kit.hit(at(when + self.random.normal(0, loose)), drum, power)

        if self.resting and place % 4 == 0 and self.play_drums:
            self.kit.hit(at(when), "pedal", 0.9 if place == 0 else 0.5)      # a quiet tick, to keep us together

        move = None if self.resting and self.song_bar < 8 else self.bassist.step(place, self.chord, self._coming(), self.level)
        if move:
            if not self.bass_in or move[0] == "play" and self._doubting(place):
                self.bass.note_off(at(when))
                self.bassist.playing = None          # try again as soon as we are sure
            elif move[0] == "play":
                self.bass.note_on(at(when), move[1], move[2])
            elif move[0] == "mute":
                self.bass.mute(at(when), move[1], move[2])
            else:
                self.bass.note_off(at(when))
        self._next_step(when)

    def _doubting(self, place):
        """A wrong bass note hurts more than a missing one. So in doubt, leave it out."""
        if self.song or self.chart or self.hold:
            return False
        return self.harmony.sure < (0.35 if place % 8 == 0 else 0.5)

    def _next_step(self, when):
        self.log.append((when, self.step, self.chord))
        self.step += 1
        self.next_step += self.period / 4

    def _finish(self, when):
        """You stopped, so end the song properly: one last hit together."""
        if not self.joined:
            self.stop()
            return
        at = int(round((when - self.sound_delay) * SAMPLE_RATE))
        self.kit.hit(at, "crash", 0.6)
        self.kit.hit(at, "kick", 0.7)
        if self.chord[0] is not None and self.bass_in:
            self.bass.note_on(at, Bassist.low(self.chord[0]), 0.7)
        self.stop()

    def stop(self):
        self.playing = self.joined = self.bass_in = self.asked = False
        self.stopped = self.now
        self.sure_since, self.strums, self.played_since = None, [], None
        self.again = "fresh"

    # ------------------------------------------------ controls

    def skip(self, direction):
        """Go to the next (1) or previous (-1) 8 bars of the song, at the next bar line."""
        if self.song and self.playing:
            coming = self.song_bar + 1
            goal = (coming // 8 + 1) * 8 if direction > 0 else max(0, (coming - 1) // 8 * 8)
            self.jump = min(goal, self.song["bars"] - 1) - coming

    def go_to(self, bar):
        """Go to a bar of the song (counting from 0). If we wait for a count-in, start there."""
        if not self.song:
            return
        bar = int(np.clip(bar, 0, self.song["bars"] - 1))
        if self.playing:
            self.jump = bar - (self.song_bar + 1)
        else:
            self.from_bar = bar + 1

    def half_or_double(self):
        """The same music can be counted slow or fast. Switch to the other one."""
        if self.playing and not self.song:
            self.harmony = Harmony()             # everything we remember is twice too long or too short
            period = 2 * self.period if self.bpm > 100 else self.period / 2
            bar_line = self.next_step + (-self.step % 16) * self.period / 4
            self.start(period, bar_line)
            self.led = True

    def next_style(self):
        names = list(STYLES)
        self.drummer.style = names[(names.index(self.drummer.style) + 1) % len(names)]

    def status(self):
        if not self.playing:
            if self.quiet_for > 1:
                if self.song:
                    return f"{self.song['name']} at {self.song['bpm']:.0f} BPM | count me in with 4 even muted hits"
                return "waiting for you (count me in with 4 even hits, or just play)"
            if self.song:
                return f"{self.song['name']} | stop for a second, then count me in with 4 even muted hits"
            bpm, sure = getattr(self, "guess", (0, 0))
            return f"listening... maybe {bpm:.0f} BPM, {sure * 100:.0f}% sure"
        if self.song:
            where = f"bar {self.song_bar + 1}/{self.song['bars']}"
            if self.resting:
                wait = next((i for i, on in enumerate(self.song["drums"][self.song_bar:]) if on), 0)
                return f"{self.song['name']} | {where} | {chord_name(*self.chord)} | your part, band in {wait} bar(s)"
            return f"{self.song['name']} | {self.bpm:.0f} BPM | {where} | beat {self.step // 4 % 4 + 1} | {chord_name(*self.chord)}"
        if not self.joined:
            return f"{self.bpm:5.1f} BPM | learning your riff, then I come in | {chord_name(*self.chord)}"
        if not self.bass_in:
            return f"{self.bpm:5.1f} BPM | drums only, the bass is learning your riff | {chord_name(*self.chord)}"
        mood = ("calm", "medium", "strong", "full power")[self.level]
        extra = " | holding chord" if self.hold else " | knows what comes next" if self.harmony.known > 0.5 else ""
        return f"{self.bpm:5.1f} BPM | beat {self.step // 4 % 4 + 1} | {self.drummer.style} | {mood} | {chord_name(*self.chord)}{extra}"
