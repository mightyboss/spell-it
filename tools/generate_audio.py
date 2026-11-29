"""Generate letter-name recordings (American English, for TOEFL prep) with Kokoro TTS.

Usage (Python 3.10–3.12):
    pip install "kokoro>=0.9.4" soundfile
    python tools/generate_audio.py            # writes audio/a.mp3 … audio/z.mp3
Requires ffmpeg on PATH (trims silence, normalizes loudness, encodes mp3).
"""
import pathlib, subprocess, tempfile

import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from kokoro import KModel

VOICE = "af_heart"   # Kokoro's highest-rated American English voice
SPEED = 0.9
SR = 24000

# Phonemes given explicitly (misaki US notation: A=eɪ, I=aɪ, O=oʊ), so text-to-phoneme
# guessing can't misread a letter — e.g. plain "A" comes out as the article /ə/.
LETTERS = {
    "a": "ˈA",    "b": "bˈi",   "c": "sˈi",   "d": "dˈi",   "e": "ˈi",    "f": "ˈɛf",
    "g": "ʤˈi",   "h": "ˈAʧ",   "i": "ˈI",    "j": "ʤˈA",   "k": "kˈA",   "l": "ˈɛl",
    "m": "ˈɛm",   "n": "ˈɛn",   "o": "ˈO",    "p": "pˈi",   "q": "kjˈu",  "r": "ˈɑɹ",
    "s": "ˈɛs",   "t": "tˈi",   "u": "jˈu",   "v": "vˈi",   "w": "dˈʌbᵊlju", "x": "ˈɛks",
    "y": "wˈI",   "z": "zˈi",
}

out = pathlib.Path(__file__).resolve().parent.parent / "audio"
out.mkdir(exist_ok=True)
# Kokoro garbles very short vowel-initial input ("A" → "lay", "O" → "no"), so each letter is
# spoken in a carrier phrase "letter… X." and cut out mid-pause using the predicted durations.
CARRIER = "lˈɛtəɹ… "
FRAME = 600  # samples per predicted-duration frame at 24 kHz

# KModel is used directly (not KPipeline): we pass phonemes ourselves, so no G2P or espeak needed.
REPO = "hexgrad/Kokoro-82M"
model = KModel(repo_id=REPO).eval()
pack = torch.load(hf_hub_download(REPO, f"voices/{VOICE}.pt"), weights_only=True)

for letter, ps in LETTERS.items():
    full = CARRIER + ps + "."
    with torch.no_grad():
        o = model(full, pack[len(full) - 1], SPEED, return_output=True)
    dur = o.pred_dur.numpy()
    i = 1 + len(CARRIER)                       # token index of the letter (index 0 is BOS)
    start = FRAME * int(dur[:i - 2].sum() + dur[i - 2:i].sum() // 2)   # middle of the "… " pause
    audio = o.audio.numpy()[start:]
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        sf.write(tmp.name, audio, SR)
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", tmp.name,
            "-af", "silenceremove=start_periods=1:start_threshold=-45dB,"
                   "areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse,"
                   "loudnorm=I=-16:TP=-1.5:LRA=11,apad=pad_dur=0.05",
            "-ar", "44100", "-ac", "1", "-b:a", "96k", str(out / f"{letter}.mp3"),
        ], check=True)
    print(f"{letter}: /{ps}/  {len(audio) / SR:.2f}s")
