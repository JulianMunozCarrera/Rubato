"""
The drummer's brain: grooves, fills and how hard to hit.

A bar is cut into 16 steps. Each line below is one drum over one bar:
    X = hard    x = normal    o = soft    . = nothing
"""

import numpy as np

POWER = {"X": 0.97, "x": 0.72, "o": 0.42, "g": 0.3}

# Every style has 4 versions, from calm to full power.
STYLES = {
    "rock": [
        {"hat":  "x.o.x.o.x.o.x.o.", "stick": "....x.......x...", "kick": "x.......x......."},
        {"hat":  "x.o.x.o.x.o.x.o.", "snare": "....x.......x...", "kick": "x.......x.x....."},
        {"hat":  "X.x.X.x.X.x.X.x.", "snare": "....X.......X...", "kick": "X......xX.x.....", "ghost": ".......g.g......"},
        {"half": "X.x.X.x.X.x.X.x.", "rim":   "....X.......X...", "kick": "X..x..x.X.x...x."},
    ],
    "half": [
        {"ride": "x...o...x...o...", "stick": "........x.......", "kick": "x..............."},
        {"hat":  "x.o.x.o.x.o.x.o.", "snare": "........x.......", "kick": "x.....x........."},
        {"hat":  "X.x.X.x.X.x.X.x.", "snare": "........X.......", "kick": "X.....x...x....x", "ghost": "......g......g.."},
        {"half": "X...X...X...X...", "rim":   "........X.......", "kick": "X..x..x...X..x.."},
    ],
    "funk": [
        {"hat":  "x.o.x.o.x.o.x.o.", "stick": "....x.......x...", "kick": "x.....x...x....."},
        {"hat":  "xoxoxoxoxoxoxoxo", "snare": "....x.......x...", "kick": "x..x..x...x.....", "ghost": ".......g.g.....g"},
        {"hat":  "XoxoXoxoXoxoXoxo", "snare": "....X.......X...", "kick": "X..x..x...X..x..", "ghost": ".g.....g.g.....g"},
        {"hat":  "XxXxXxXxXxXxXxX.", "rim":   "....X.......X...", "kick": "X..X..x.x.X..X..", "ghost": ".g.....g.g......", "open": "..............x."},
    ],
    "punk": [
        {"hat":  "x.x.x.x.x.x.x.x.", "snare": "....x.......x...", "kick": "x.......x......."},
        {"hat":  "X.x.X.x.X.x.X.x.", "snare": "....X.......X...", "kick": "x.x.....x.x....."},
        {"half": "X.x.X.x.X.x.X.x.", "snare": "..X...X...X...X.", "kick": "X...X...X...X..."},
        {"half": "X.X.X.X.X.X.X.X.", "rim":   "..X...X...X...X.", "kick": "X..xX...X..xX..."},
    ],
}

# Fills take over the end of a bar. Each one says which step it starts on.
FILLS = {
    "small": [
        (12, {"snare": "............o.xX"}),
        (12, {"snare": "............x.x.", "tom2": ".............x.X"}),
        (14, {"open":  "..............x."}),
        (12, {"kick":  "............x..x", "snare": ".............xX."}),
    ],
    "big": [
        (8, {"snare": "........xoxx....", "tom1": "............xx..", "tom2": "..............XX"}),
        (8, {"snare": "........X..X..X.", "kick": "........xx.xx.xx"}),
        (0, {"snare": "x.xxx.xx........", "tom1": "........x.xx....", "tom2": "............X.XX", "kick": "x...x...x...x..."}),
        (8, {"tom1":  "........X.X.....", "tom2": "............X.X.", "snare": ".........x.x.x.X"}),
        (8, {"snare": "........oooxxxXX", "kick": "........x...x..."}),
    ],
}


class Drummer:
    def __init__(self, style="rock", seed=0):
        self.style = style
        self.random = np.random.default_rng(seed)
        self.fill = None           # the fill planned for this bar
        self.crash_next = True     # start the song with a crash
        self.use_ride = False
        self.fill_asked = False
        self.song_groove = None    # the groove from a learned song, instead of a style

    def new_bar(self, bar, level, soloing):
        """Called at the start of every bar to plan it."""
        self.fill = None
        self.use_ride = soloing or (level >= 2 and (bar // 8) % 2 == 1)
        kind = None
        if self.fill_asked or bar % 8 == 7:
            kind = "big" if level >= 1 else "small"
        elif bar % 4 == 3 or (level >= 2 and self.random.random() < 0.12):
            kind = "small"
        self.fill_asked = False
        if kind:
            options = FILLS[kind]
            self.fill = options[int(self.random.integers(len(options)))]
        return kind

    def step(self, place, level):
        """Which drums to hit on this step. Returns a list of (drum, power)."""
        hits = []
        groove = self.song_groove or STYLES[self.style][level]
        if self.fill and place >= self.fill[0]:
            groove = self.fill[1]
        for drum, line in groove.items():
            mark = line[place]
            if mark == ".":
                continue
            power = POWER[mark]
            if drum in ("hat", "half") and self.use_ride and not (self.fill and place >= self.fill[0]):
                if place % 2:
                    continue  # nobody plays 16ths on the ride
                drum = "bell" if level == 3 and place % 4 == 0 else "ride"
            power += self.random.normal(0, 0.05)
            power *= (0.72, 0.85, 0.95, 1.0)[level]
            hits.append((drum, float(np.clip(power, 0.05, 1.0))))
        if self.use_ride and place in (4, 12):
            hits.append(("pedal", 0.5))
        if place == 0 and self.crash_next:
            self.crash_next = False
            hits = [h for h in hits if h[0] not in ("hat", "half", "ride", "bell")]
            hits.append(("crash", (0.4, 0.6, 0.85, 1.0)[level]))
        return hits
