"""Step 2 of the audio part: which language is spoken in each scene?

For every scene that audio_energy.py says has sound:
  1. cut up to --max-windows windows of 30 s out of the scene's FLAC
     (Whisper looks at 30 s at a time; long scenes are sampled, not fully processed),
  2. let Whisper's voice activity detector (VAD) keep only the speech in each window,
  3. ask Whisper for the probability of each of its ~100 languages,
  4. average those probabilities over the windows (weighted by how much speech each had),
  5. keep only the archive's languages (--allowed-langs) and pick the most likely one.

Step 5 fixes accented speakers (e.g. Italian-accented English heard as Slovenian).
Escape hatch: if Whisper is very sure (>= --other-threshold) of a language outside the
list, that language is kept and the scene is flagged `out_of_set`, so a truly new language
in future videos is not silently forced into the list.

Both answers are saved, so you can report with and without the restriction:
  lang_raw  / lang_raw_prob  : Whisper's unrestricted answer (~100 languages)
  lang_pred / lang_prob      : restricted answer (probabilities renormalised over the list)
  p_en, p_fr, ...            : averaged probability of each allowed language
  allowed_mass               : how much of Whisper's probability fell on the list
                               (low = music/noise or an unexpected language)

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
DEFAULT_LANGS = "en,fr,de,it,he,es"   # agreed with the team: the archive's languages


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


def restrict(probs: dict, allowed: list[str]) -> tuple[str, float, float]:
    """Best allowed language, its renormalised probability, and the mass on the list."""
    mass = sum(probs.get(l, 0.0) for l in allowed)
    if mass <= 0:
        return "", float("nan"), 0.0
    best = max(allowed, key=lambda l: probs.get(l, 0.0))
    return best, probs.get(best, 0.0) / mass, mass


def empty_result(allowed: list[str]) -> dict:
    return {"speech_s": 0.0, "n_windows": 0,
            "lang_pred": "", "lang_prob": np.nan, "out_of_set": False, "allowed_mass": np.nan,
            "lang_raw": "", "lang_raw_prob": np.nan, "lang_top3": "", "lang_windows": "",
            **{f"p_{l}": np.nan for l in allowed}}


def process_scene(model, flac: Path, start_s: float, end_s: float,
                  max_windows: int, allowed: list[str], other_threshold: float) -> dict:
    scene_dur = end_s - start_s
    total = {}            # language -> speech-weighted sum of probabilities
    speech_total = 0.0
    window_langs = []     # restricted top language of each confident window
    n_windows = 0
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
        n_windows += 1
        speech_total += speech_s
        for lang, p in probs.items():
            total[lang] = total.get(lang, 0.0) + p * speech_s
        w_lang, w_prob, _ = restrict(probs, allowed)
        if w_prob > 0.7:
            window_langs.append(w_lang)

    if speech_total == 0:
        return empty_result(allowed)

    avg = {k: v / speech_total for k, v in total.items()}
    ranked = sorted(avg.items(), key=lambda kv: kv[1], reverse=True)
    raw_lang, raw_prob = ranked[0]

    pred, pred_prob, mass = restrict(avg, allowed)
    out_of_set = raw_lang not in allowed and raw_prob >= other_threshold
    if out_of_set:                        # Whisper is very sure of something new: keep it
        pred, pred_prob = raw_lang, raw_prob

    return {
        "speech_s": round(speech_total, 1),
        "n_windows": n_windows,
        "lang_pred": pred,
        "lang_prob": round(pred_prob, 3),
        "out_of_set": out_of_set,
        "allowed_mass": round(mass, 3),
        "lang_raw": raw_lang,
        "lang_raw_prob": round(raw_prob, 3),
        "lang_top3": "|".join(f"{l}:{p:.2f}" for l, p in ranked[:3]),
        "lang_windows": "|".join(dict.fromkeys(window_langs)),  # languages seen across windows
        **{f"p_{l}": round(avg.get(l, 0.0), 4) for l in allowed},
    }


def main(args) -> None:
    allowed = [l.strip() for l in args.allowed_langs.split(",") if l.strip()]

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
        needed = {"lang_raw", "allowed_mass"} | {f"p_{l}" for l in allowed}
        if not needed <= set(done.columns):
            raise SystemExit(
                f"[ERROR] {args.out} was made by an older version of this script or with a "
                f"different language list.\n        Rename it (e.g. to language_id_old.csv) "
                f"and run again.")
        df = df[~df["scene_uid"].isin(done["scene_uid"])]
        print(f"[INFO] {len(done)} scenes already done, resuming")
    if args.limit:
        df = df.head(args.limit)

    print(f"[INFO] allowed languages: {', '.join(allowed)}  "
          f"(escape hatch for others at p >= {args.other_threshold})")
    print(f"[INFO] loading Whisper '{args.model}' (downloaded on first use)...")
    from faster_whisper import WhisperModel  # imported here so --help works without it
    model = WhisperModel(args.model, device="cpu", compute_type="int8")

    rows, t0 = [], time.time()
    for i, (_, s) in enumerate(df.iterrows(), 1):
        flac = args.audio_dir / f"{int(s['fichier']):04d}.flac"
        if not flac.exists():
            continue
        res = process_scene(model, flac, s["start_s"], s["end_s"], args.max_windows,
                            allowed, args.other_threshold)
        rows.append({"scene_uid": s["scene_uid"], "fichier": int(s["fichier"]), **res})
        if res["lang_pred"]:
            changed = f"  (raw: {res['lang_raw']})" if res["lang_raw"] != res["lang_pred"] else ""
            flag = "  [OUT OF SET]" if res["out_of_set"] else ""
            msg = f"{res['lang_pred']} {res['lang_prob']:.2f}{changed}{flag}  | {res['lang_top3']}"
        else:
            msg = "(no speech)"
        print(f"[{i}/{len(df)}] {s['scene_uid']}  -> {msg}  ({time.time() - t0:.0f}s elapsed)")
        if i % 20 == 0:                       # save progress regularly
            pd.concat([done, pd.DataFrame(rows)]).to_csv(args.out, index=False, encoding="utf-8-sig")

    out = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    n_changed = int((out["lang_pred"].fillna("") != out["lang_raw"].fillna("")).sum())
    print(f"[OK] {len(out)} scenes -> {args.out}")
    print(f"     restriction changed the answer for {n_changed} scenes, "
          f"out-of-set escapes: {int(out['out_of_set'].fillna(False).astype(bool).sum())}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    p.add_argument("--energy", type=Path, default=Path("processed/audio_energy.csv"))
    p.add_argument("--weak-labels", type=Path, default=Path("processed/audio_weak_labels.csv"))
    p.add_argument("--audio-dir", type=Path, default=Path("processed/audio"))
    p.add_argument("--out", type=Path, default=Path("processed/language_id.csv"))
    p.add_argument("--model", default="small", help="tiny / base / small / medium / large-v3")
    p.add_argument("--max-windows", type=int, default=4, help="max 30 s windows per scene")
    p.add_argument("--allowed-langs", default=DEFAULT_LANGS,
                   help="comma-separated Whisper codes the prediction may choose from")
    p.add_argument("--other-threshold", type=float, default=0.9,
                   help="keep a language outside the list if Whisper is at least this sure")
    p.add_argument("--only-labelled", action="store_true",
                   help="only scenes whose comment names a language (faster, for evaluation)")
    p.add_argument("--limit", type=int, default=None, help="only the first N scenes (testing)")
    main(p.parse_args())
