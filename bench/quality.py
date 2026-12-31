"""Compares how AAC encoders sound, as far as the model of ViSQOL can tell:

    python3 quality.py BENCH FILES DIR > QUALITY.json

BENCH is the benchmark program, FILES a clone of
github.com/ietf-wg-cellar/flac-test-files, and DIR a place for the clips. It needs
ffmpeg, fdkaac, faac and pip install visqol-python.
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
CLIPS = {"02": 0, "04": 0, "11": 0, "24": 12, "26": 6, "29": 0, "46": 0, "53": 30, "55": 8, "57": 0}
SPEECH = "The quick brown fox jumps over the lazy dog. She sells sea shells by the sea shore, and the shells she sells are sea shells for sure."
ENCODERS = ["audio", "tphakala", "fdkaac", "ffmpeg", "faac"]
RATES = [64000, 96000, 128000, 192000]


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
    encoder, rate, clip = job
    out = f"{DIR}/{encoder} {rate} {os.path.basename(clip)}.aac"
    k = str(rate // 1000)
    if encoder in ("audio", "tphakala"):
        run(BENCH, "-encode", encoder, "-rate", str(rate), clip, out)
    elif encoder == "fdkaac":
        run("fdkaac", "-S", "-f", "2", "-b", str(rate), "-o", out, clip)
    elif encoder == "ffmpeg":
        run("ffmpeg", "-y", "-i", clip, "-b:a", str(rate), out)
    else:
        run("faac", "-b", k, "-o", out, clip)
    run("ffmpeg", "-y", "-i", out, "-c:a", "pcm_s16le", out + ".wav")
    score = api.measure(clip, out + ".wav").moslqo
    with wave.open(clip) as w:
        seconds = w.getnframes() / w.getframerate()
    size = os.path.getsize(out)
    os.remove(out)
    os.remove(out + ".wav")
    return {"Kind": "aac quality", "Name": encoder, "File": f"{k} kbit/s", "Clip": os.path.basename(clip)[:-4], "CPUs": 0, "Quality": score, "Rate": size * 8 / seconds}


if __name__ == "__main__":
    os.makedirs(DIR, exist_ok=True)
    clips()
    jobs = [(e, r, c) for e in ENCODERS for r in RATES for c in sorted(glob.glob(f"{DIR}/*.wav"))]
    with ProcessPoolExecutor() as p:
        for r in p.map(measure, jobs):
            print(json.dumps(r))
