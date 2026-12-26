# Models

| File | What it does | Where it comes from |
|---|---|---|
| `basic_pitch.onnx` | Hears single notes | [Basic Pitch](https://github.com/spotify/basic-pitch) by Spotify, Apache License 2.0, used unchanged |
| `ears.onnx` | Hears beats, bars and chords, and guesses the next chord | Trained by `scripts/train_ears.py` on songs from [POP909](https://github.com/music-x-lab/POP909-Dataset) (MIT) |
| `kuielab_a_*.onnx` | Split a song into drums, bass and vocals | KUIELab-MDX-Net, from the 2021 Music Demixing Challenge. Not in this repo, `stems.py` downloads them once |
| `chords.onnx`, `bass.onnx` | The first version's chord and bass models | Trained by `train_chords.py` and `train_bass.py` |

Drum and bass recordings in `sounds/` are CC0, see `scripts/build_sounds.py`.
