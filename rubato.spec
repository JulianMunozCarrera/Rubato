# Packs Rubato into one Mac app:  pyinstaller rubato.spec
# The result is dist/Rubato.app
import sys

parts = Analysis(
    ["launch.py"],
    datas=[("rubato/app.html", "rubato"), ("rubato/archivo.woff2", "rubato"), ("sounds/bass.flac", "sounds"), ("sounds/drums.flac", "sounds"),
           ("sounds/index.json", "sounds"), ("models/basic_pitch.onnx", "models"), ("models/ears.onnx", "models")],
    hiddenimports=["rubato.songs", "rubato.stems", "webview"] if sys.platform == "darwin" else ["rubato.songs", "rubato.stems"],
    excludes=["torch", "matplotlib", "tkinter", "scipy", "pytest"],
)
program = EXE(PYZ(parts.pure), parts.scripts, exclude_binaries=True, name="Rubato", console=False)
folder = COLLECT(program, parts.binaries, parts.datas, name="Rubato")
app = BUNDLE(
    folder,
    name="Rubato.app",
    bundle_identifier="com.julianmunoz.rubato",
    info_plist={
        "NSMicrophoneUsageDescription": "Rubato listens to your guitar so the band can play along. Nothing leaves your computer.",
        "NSHighResolutionCapable": True,
        "CFBundleShortVersionString": "0.1.0",
        "LSMinimumSystemVersion": "12.0",
    },
)
