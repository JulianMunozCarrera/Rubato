# Rubato

An AI bandmate for guitar players. You play, and it plays bass and drums with you, live.

![Rubato playing along to a song](docs/app.png)

**Why "Rubato"?** It is a music word. It means speeding up and slowing down on purpose to add feeling. A normal backing track can't keep up with that. A bandmate can.

I play guitar, so I wanted to build the bandmate who never misses practice.

## Two ways to play

**Freestyle.** Play anything. Rubato finds your tempo and chords, joins in with bass and drums, and follows you.

**Play a song.** Give it a song you own. It splits the recording into drums, bass, vocals and guitar, then plays everything except the guitar. That part is yours. You can:

- see the current chord, the next chord and a map of the whole song
- jump to any part, or repeat one
- slow it down without changing the pitch
- turn the original guitar back up if you get lost

Songs and recordings stay on your computer.

## The hard part

Most music AI makes a song and hands it to you when it is done. This one has to produce sound every 11.6 milliseconds, and it can never ask you to wait.

If you wait to hear a chord before playing it, you are already late. The sound card and the listening add up to about a quarter of a second. So Rubato does what human musicians do. It predicts.

The second problem is that people don't play perfectly. My first version treated every missed string and every solo note as a new chord, so the bass ran all over the place. The fix was to stop believing every note:

1. **How much was played?** A full strum says a lot. A single note says little.
2. **What key are we in?** In A major you expect A, D and E, not D sharp.
3. **Where are we in the bar?** Chords usually change on strong beats.
4. **Have we been here before?** It compares the last few beats with every earlier moment of the jam, and lets the ones that looked the same vote on what comes next.

The last one is the most important. I first tried "the song repeats every 4 bars", but real players stretch, skip and noodle, so that failed. Looking for similar moments still works when the timing changes. It is the same basic idea as attention in language models.

## How it works

```
FREESTYLE
guitar -> hear notes -> find beat and chords -> chord memory -> bass and drums -> speakers

PLAY A SONG
your file -> split into 4 instruments -> write down beats, chords and parts -> play it without the guitar
```

| Part | File | What it does |
|---|---|---|
| App | `rubato/app.py`, `app.html` | The sound engine, and the page you see in the browser |
| Ears | `rubato/ears.py` | Two neural networks: one hears notes, one turns them into beats and chords |
| Memory | `rubato/chord_memory.py` | Decides which chord to believe and what comes next |
| Band | `rubato/band.py` | Decides when to join, what to play and when to stop |
| Tempo | `rubato/follower.py` | Tells a relaxed feel apart from a real change of speed |
| Players | `rubato/bassist.py`, `grooves.py` | The bass lines, drum grooves and fills |
| Splitter | `rubato/stems.py` | Splits a song into drums, bass, vocals and guitar |
| Songs | `rubato/songs.py` | Writes down a song's beats, chords and parts |
| Player | `rubato/player.py` | Plays the split song at any speed, with the pitch unchanged |

The network that hears beats and chords is a GRU trained on 632 songs from POP909. Another 71 songs were kept out of training to check it. The note hearing and the song splitting use open models made by others, see [Credits](#credits).

The first version of Rubato is still here too (`engine.py`, `chords.py`, `bass_brain.py` and friends). It worked on computer made audio but not on a real guitar, which is why I rebuilt it.

## Results

How often the bass is on the right note, old chord logic against the new chord memory, on the same recordings:

| Recording | Before | After |
|---|---|---|
| My jam on This Love | 68% | 78% |
| My jam on Edge of Desire (fast single note riff) | 51% | 52% |
| Free jam | 70% | 72% |
| Longer jam | 53% | 62% |
| Guitar track from Sex on Fire | 65% | 72% |
| Guitar track from All the Small Things | 73% | 75% |
| Medley of songs * | 55% | 61% |
| My jam on Sex on Fire * | 64% | 82% |
| Guitar track from The Reason * | 90% | 90% |

\* Not used while tuning, so these three are the fairest test.

When I add random wrong notes to 15% of the half seconds, the new version loses at most 3 points.

**How to read this:** nobody labelled these recordings by hand. For my jams, "right" means what the same system decides afterwards, when it can hear the whole recording. For the guitar tracks, it means the chords Rubato wrote down from the full song. So this measures how well it decides live compared to with hindsight. It is not a score against a human expert.

**Speed:** each block is 11.6 ms of sound. Processing one takes 0.4 ms typically and 1.3 ms in the slowest 1% of cases, on a 2 core cloud CPU.

## What it still gets wrong

- **Fast single note riffs.** On Edge of Desire the bass is right only about half the time. The chords change faster than it can be sure.
- **It can count at half or double speed.** Press `D` in freestyle to switch. For a song, type the BPM when you add it.
- **4 beats per bar only.** No waltzes.
- **Only major and minor chords.** A G7 is just a G.
- **Built for Mac.** I have not tried it on Windows or Linux with a real guitar.

## Run it

You need Python, a guitar and an audio interface.

```bash
git clone https://github.com/JulianMunozCarrera/rubato
cd rubato
pip install -r requirements.txt
python -m rubato.app
```

It opens in your browser, but everything runs on your own computer. The first time you add a song, it downloads the splitter (about 90 MB).

| Key | Play a song | Freestyle |
|---|---|---|
| `Space` | Start or pause | Tap 4 times to set the speed |
| `R` | Start over | Start over |
| `←` `→` | Previous or next part | |
| `L` | Repeat this part | |
| `H` | | Hold this chord |
| `F` | | Drum fill |
| `D` | | Half or double speed |

Run the tests:

```bash
python -m pytest
```

## Why this is a bit like a brain

I started in neuroscience before moving to computer science. When people tap along to music, they tend to tap slightly before the beat, not after it. The brain predicts the beat instead of reacting to it. This project ended up working the same way, because reacting is too slow for a computer too.

## Credits

- [Basic Pitch](https://github.com/spotify/basic-pitch) by Spotify, for hearing notes (Apache 2.0)
- [KUIELab-MDX-Net](https://github.com/kuielab/mdx-net), for splitting songs
- [POP909](https://github.com/music-x-lab/POP909-Dataset) by Music X Lab, for training (MIT)
- [Virtuosity Drums](https://github.com/sfzinstruments/virtuosity_drums) and [Black and Blue Basses](https://github.com/sfzinstruments/karoryfer.black-and-blue-basses), for the freestyle drum and bass sounds (CC0)
