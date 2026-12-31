"""Compares how AAC, Opus, MP3 and Vorbis encoders sound, as far as the model of ViSQOL can tell:

    python3 quality.py BENCH FILES DIR [aac] [opus] [mp3] [vorbis] > QUALITY.json

BENCH is the benchmark program, FILES a clone of
github.com/ietf-wg-cellar/flac-test-files, and DIR a place for the clips. It needs
ffmpeg, fdkaac, faac, opusenc, lame, oggenc and pip install visqol-python.
"""
import glob
import json
import math
import os
import random
import struct
import subprocess
import sys
import wave
from concurrent.futures import ProcessPoolExecutor

BENCH, FILES, DIR = sys.argv[1:4]
KINDS = sys.argv[4:] or ["aac", "opus", "mp3", "vorbis"]
CLIPS = {"02": 0, "04": 0, "11": 0, "24": 12, "26": 6, "29": 0, "46": 0, "53": 30, "55": 8, "57": 0}
SPEECH = "The quick brown fox jumps over the lazy dog. She sells sea shells by the sea shore, and the shells she sells are sea shells for sure."
ENCODERS = {"aac": ["audio", "tphakala", "fdkaac", "ffmpeg", "faac"], "opus": ["audio", "tphakala", "opusenc"], "mp3": ["audio", "audio constant", "tphakala", "lame", "lame abr"], "vorbis": ["audio", "gen2brain", "oggenc"]}
RATES = {"aac": [64000, 96000, 128000, 192000], "opus": [32000, 48000, 64000, 96000, 128000], "mp3": [64000, 96000, 128000, 192000], "vorbis": [64000, 96000, 128000, 192000]}

# The other Vorbis encoders choose a quality for a rate, and need less for these clips.
REACHED = {64000: 60000, 96000: 87000, 128000: 113000, 192000: 163000}


def run(*args):
    subprocess.run(args, check=True, stderr=subprocess.DEVNULL)


def clips():
    tail = ["-t", "6", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le"]
    for n, start in CLIPS.items():
        run("ffmpeg", "-y", "-ss", str(start), "-i", glob.glob(f"{FILES}/subset/{n} - *.flac")[0], *tail, f"{DIR}/file {n}.wav")
    run("ffmpeg", "-y", "-f", "lavfi", "-i", f"flite=text='{SPEECH}'", *tail, f"{DIR}/speech.wav")
    # Short sounds like those of castanets.
    random.seed(1)
    n = 48000 * 6
    left, right = [0.0] * n, [0.0] * n
    t = 2000
    while t < n - 6000:
        f, a, p = random.uniform(1500, 4000), random.uniform(0.2, 0.7), random.random()
        for i in range(5000):
            v = a * math.exp(-i / 600) * (0.6 * math.sin(2 * math.pi * f * i / 48000) + 0.4 * random.uniform(-1, 1))
            left[t + i] += v * (1 - p * 0.6)
            right[t + i] += v * (0.4 + p * 0.6)
        t += random.randint(5000, 15000)
    with wave.open(f"{DIR}/clicks.wav", "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(b"".join(struct.pack("<hh", *(max(-32768, min(32767, int(v * 32767))) for v in x)) for x in zip(left, right)))


api = None


def measure(job):
    global api
    if api is None:
        import visqol
        api = visqol.VisqolApi()
        api.create(mode="audio")
    kind, encoder, rate, clip = job
    out = f"{DIR}/{encoder} {rate} {os.path.basename(clip)}.{kind}"
    k = str(rate // 1000)
    if kind == "vorbis" and encoder == "audio":
        rate = REACHED[rate]
    if encoder in ("audio", "audio constant", "tphakala", "gen2brain"):
        run(BENCH, "-encode", encoder, "-rate", str(rate), clip, out)
    elif encoder == "fdkaac":
        run("fdkaac", "-S", "-f", "2", "-b", str(rate), "-o", out, clip)
    elif encoder == "opusenc":
        run("opusenc", "--quiet", "--bitrate", k, clip, out)
    elif encoder == "oggenc":
        run("oggenc", "-Q", "-b", k, "-o", out, clip)
    elif encoder == "lame":
        run("lame", "--quiet", "-b", k, clip, out)
    elif encoder == "lame abr":
        run("lame", "--quiet", "--abr", k, clip, out)
    elif encoder == "ffmpeg":
        run("ffmpeg", "-y", "-i", clip, "-b:a", str(rate), out)
    else:
        run("faac", "-b", k, "-o", out, clip)
    run("ffmpeg", "-y", "-i", out, "-ar", "48000", "-c:a", "pcm_s16le", out + ".wav")
    score = api.measure(clip, out + ".wav").moslqo
    with wave.open(clip) as w:
        seconds = w.getnframes() / w.getframerate()
    size = os.path.getsize(out)
    os.remove(out)
    os.remove(out + ".wav")
    return {"Kind": kind + " quality", "Name": encoder, "File": f"{k} kbit/s", "Clip": os.path.basename(clip)[:-4], "CPUs": 0, "Quality": score, "Rate": size * 8 / seconds}


if __name__ == "__main__":
    os.makedirs(DIR, exist_ok=True)
    clips()
    jobs = [(k, e, r, c) for k in KINDS for e in ENCODERS[k] for r in RATES[k] for c in sorted(glob.glob(f"{DIR}/*.wav"))]
    with ProcessPoolExecutor() as p:
        for r in p.map(measure, jobs):
            print(json.dumps(r))
