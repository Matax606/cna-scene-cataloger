"""Step 2 of the audio part: which language is spoken in each scene?

For every scene that audio_energy.py says has sound:
  1. cut up to --max-windows windows of 30 s out of the scene's FLAC
     (Whisper looks at 30 s at a time; long scenes are sampled, not fully processed),
  2. let Whisper's voice activity detector (VAD) keep only the speech in each window,
  3. ask Whisper for the probability of each of its ~100 languages,
  4. average those probabilities over the windows (weighted by how much speech each had).

Output: processed/language_id.csv with one row per scene.
Runs entirely on your machine (NDA): the model is downloaded once, the audio never leaves.

Install once:   pip3 install faster-whisper
Quick test:     python3 language_id.py --limit 10
Full run:       python3 language_id.py
"""
import argparse
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_RATE = 16_000
WINDOW_S = 30.0          # Whisper's input length
MIN_SPEECH_S = 1.0       # below this much speech in a window, ignore it


def load_window(flac: Path, start_s: float, dur_s: float) -> np.ndarray:
    """Decode [start_s, start_s + dur_s] of a FLAC into a float32 array in [-1, 1]."""
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}",
           "-i", str(flac), "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def window_starts(scene_dur: float, max_windows: int) -> list[float]:
    """Offsets (s, relative to scene start) of evenly spread 30 s windows."""
    if scene_dur <= WINDOW_S:
        return [0.0]
    n = min(max_windows, math.ceil(scene_dur / WINDOW_S))
    return list(np.linspace(0.0, scene_dur - WINDOW_S, n))


def detect_window(model, audio: np.ndarray) -> tuple[dict, float]:
    """Language probabilities for one window + seconds of speech Whisper found in it."""
    # transcribe() is lazy: it detects the language immediately but only transcribes
    # when you iterate over `segments`, which we never do -> cheap.
    _segments, info = model.transcribe(audio, vad_filter=True, beam_size=1)
    speech_s = getattr(info, "duration_after_vad", None)
    if speech_s is None:
        speech_s = len(audio) / SAMPLE_RATE
    probs = dict(info.all_language_probs or [(info.language, info.language_probability)])
    return probs, float(speech_s)


def process_scene(model, flac: Path, start_s: float, end_s: float, max_windows: int) -> dict:
    scene_dur = end_s - start_s
    total = {}            # language -> speech-weighted sum of probabilities
    speech_total = 0.0
    window_langs = []     # top language of each window with enough speech
    for off in window_starts(scene_dur, max_windows):
        dur = min(WINDOW_S, scene_dur - off)
        audio = load_window(flac, start_s + off, dur)
        if len(audio) < SAMPLE_RATE:      # < 1 s of audio
            continue
        try:
            probs, speech_s = detect_window(model, audio)
        except Exception as e:            # e.g. VAD removed everything
            print(f"   [warn] window at +{off:.0f}s skipped: {e}")
            continue
        if speech_s < MIN_SPEECH_S:
            continue
        speech_total += speech_s
        for lang, p in probs.items():
            total[lang] = total.get(lang, 0.0) + p * speech_s
        top = max(probs, key=probs.get)
        if probs[top] > 0.7:
            window_langs.append(top)

    if speech_total == 0:
        return {"speech_s": 0.0, "lang_pred": "", "lang_prob": np.nan,
                "lang_top3": "", "lang_windows": "", "n_windows": 0}

    avg = {k: v / speech_total for k, v in total.items()}
    ranked = sorted(avg.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "speech_s": round(speech_total, 1),
        "lang_pred": ranked[0][0],
        "lang_prob": round(ranked[0][1], 3),
        "lang_top3": "|".join(f"{l}:{p:.2f}" for l, p in ranked[:3]),
        "lang_windows": "|".join(dict.fromkeys(window_langs)),  # languages seen across windows
        "n_windows": len(window_langs),
    }


def main(args) -> None:
    from faster_whisper import WhisperModel  # imported here so --help works without it

    man = pd.read_csv(args.manifest, encoding="utf-8-sig")
    energy = pd.read_csv(args.energy, encoding="utf-8-sig")[["scene_uid", "has_sound"]]
    df = man.merge(energy, on="scene_uid")
    df = df[df["has_sound"]]

    if args.only_labelled:
        wl = pd.read_csv(args.weak_labels, encoding="utf-8-sig")[["scene_uid", "has_lang_label"]]
        df = df.merge(wl, on="scene_uid")
        df = df[df["has_lang_label"]]

    # resume: skip scenes already in the output file
    done = pd.DataFrame()
    if args.out.exists():
        done = pd.read_csv(args.out, encoding="utf-8-sig")
        df = df[~df["scene_uid"].isin(done["scene_uid"])]
        print(f"[INFO] {len(done)} scenes already done, resuming")
    if args.limit:
        df = df.head(args.limit)

    print(f"[INFO] loading Whisper '{args.model}' (downloaded on first use)...")
    model = WhisperModel(args.model, device="cpu", compute_type="int8")

    rows, t0 = [], time.time()
    for i, (_, s) in enumerate(df.iterrows(), 1):
        flac = args.audio_dir / f"{int(s['fichier']):04d}.flac"
        if not flac.exists():
            continue
        res = process_scene(model, flac, s["start_s"], s["end_s"], args.max_windows)
        rows.append({"scene_uid": s["scene_uid"], "fichier": int(s["fichier"]), **res})
        print(f"[{i}/{len(df)}] {s['scene_uid']}  -> {res['lang_pred'] or '(no speech)'}"
              f"  {res['lang_top3']}  ({time.time() - t0:.0f}s elapsed)")
        if i % 20 == 0:                       # save progress regularly
            pd.concat([done, pd.DataFrame(rows)]).to_csv(args.out, index=False, encoding="utf-8-sig")

    out = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"[OK] {len(out)} scenes -> {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    p.add_argument("--energy", type=Path, default=Path("processed/audio_energy.csv"))
    p.add_argument("--weak-labels", type=Path, default=Path("processed/audio_weak_labels.csv"))
    p.add_argument("--audio-dir", type=Path, default=Path("processed/audio"))
    p.add_argument("--out", type=Path, default=Path("processed/language_id.csv"))
    p.add_argument("--model", default="small", help="tiny / base / small / medium / large-v3")
    p.add_argument("--max-windows", type=int, default=4, help="max 30 s windows per scene")
    p.add_argument("--only-labelled", action="store_true",
                   help="only scenes whose comment names a language (faster, for evaluation)")
    p.add_argument("--limit", type=int, default=None, help="only the first N scenes (testing)")
    main(p.parse_args())
