"""Step 3 of the audio part: what is being said in each scene?

For every scene where language_id.py found speech:
  1. take the first --max-seconds of the scene (default 120 s: enough to catalogue a
     scene, and keeps the run to a few hours instead of days for ~60 h of speech),
  2. let Whisper transcribe it, *telling* it the language found by language_id.py
     (faster and more accurate than letting it guess again),
  3. drop the typical Whisper "hallucinations" on music/noise (repeated text,
     phantom subtitles like "Thank you for watching"),
  4. save the text per scene + every segment with its timestamp in the ORIGINAL video
     (so it lines up with Anna's frames and any OCR).

Outputs:
  processed/transcripts.csv          one row per scene: language, text, word count...
  processed/transcript_segments.csv  one row per sentence-ish segment with start/end (s)

Runs entirely on your machine (NDA).

Quick test (prints a speed estimate):  python3 transcribe.py --limit 10
Full run (resumable with Ctrl+C):      python3 transcribe.py --device mps

With / without vocabulary comparison (see build_vocabulary.py, evaluate_names.py):
    python3 transcribe.py --device mps --splits val test --tag base
    python3 transcribe.py --device mps --splits val test --tag vocab --vocabulary processed/vocabulary.txt
"""
import argparse
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_RATE = 16_000

# Phrases Whisper is known to invent on silence/music (learned from subtitle data)
HALLUCINATIONS = [
    r"thank(s| you) for watching", r"please subscribe", r"like and subscribe",
    r"sous-titr", r"amara\.org", r"untertitel", r"sottotitoli", r"subtitles by",
    r"merci d'avoir regardé", r"vielen dank für(s| das) zuschauen", r"^\W*$",
]
RE_HALLU = re.compile("|".join(HALLUCINATIONS), re.IGNORECASE)


def load_audio(flac: Path, start_s: float, dur_s: float) -> np.ndarray:
    """Decode [start_s, start_s + dur_s] of a FLAC into a float32 array in [-1, 1]."""
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}",
           "-i", str(flac), "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def keep_segment(seg) -> bool:
    """Filter out segments that are probably not real speech."""
    text = seg.text.strip()
    if RE_HALLU.search(text):
        return False
    if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:   # Whisper itself unsure
        return False
    if seg.compression_ratio > 2.4:                            # "the the the the ..." loops
        return False
    return True


def transcribe_scene(model, flac: Path, start_s: float, dur_s: float, lang: str, beam: int,
                     hotwords: str | None = None):
    audio = load_audio(flac, start_s, dur_s)
    if len(audio) < SAMPLE_RATE:
        return [], 0
    segments, _info = model.transcribe(
        audio,
        language=lang or None,           # from language_id.py
        vad_filter=True,                 # skip music/silence
        beam_size=beam,
        condition_on_previous_text=False,  # avoids repetition loops on noisy archive audio
        hotwords=hotwords,               # vocabulary list, added to every 30 s window
    )
    kept, dropped = [], 0
    for seg in segments:                 # transcription actually happens here
        if keep_segment(seg):
            kept.append({
                "start_s": round(start_s + seg.start, 2),   # time in the ORIGINAL video
                "end_s": round(start_s + seg.end, 2),
                "text": seg.text.strip(),
                "avg_logprob": round(seg.avg_logprob, 3),
            })
        else:
            dropped += 1
    return kept, dropped


def main(args) -> None:
    # one pair of output files per run, e.g. transcripts_base.csv / transcripts_vocab.csv
    suffix = f"_{args.tag}" if args.tag else ""
    args.out = args.out or Path(f"processed/transcripts{suffix}.csv")
    args.out_segments = args.out_segments or Path(f"processed/transcript_segments{suffix}.csv")

    hotwords = None
    if args.vocabulary:
        hotwords = args.vocabulary.read_text(encoding="utf-8").strip()
        print(f"[INFO] vocabulary from {args.vocabulary} ({len(hotwords)} characters)")

    man = pd.read_csv(args.manifest, encoding="utf-8-sig")
    lid = pd.read_csv(args.language, encoding="utf-8-sig")[["scene_uid", "lang_pred"]]
    df = man.merge(lid, on="scene_uid")
    df = df[df["lang_pred"].fillna("") != ""]          # only scenes with speech
    if args.splits:
        df = df[df["split"].isin(args.splits)]

    # resume
    done_t, done_s = pd.DataFrame(), pd.DataFrame()
    if args.out.exists():
        done_t = pd.read_csv(args.out, encoding="utf-8-sig")
        if args.out_segments.exists():
            done_s = pd.read_csv(args.out_segments, encoding="utf-8-sig")
        df = df[~df["scene_uid"].isin(done_t["scene_uid"])]
        print(f"[INFO] {len(done_t)} scenes already done, resuming")
    if args.limit:
        df = df.head(args.limit)

    todo_audio = df["duration_s"].clip(upper=args.max_seconds).sum()
    print(f"[INFO] {len(df)} scenes to transcribe, {todo_audio / 3600:.1f} h of audio "
          f"(first {args.max_seconds:.0f} s of each scene)")

    from faster_whisper import WhisperModel
    compute = "int8" if args.device == "cpu" else "default"
    print(f"[INFO] loading Whisper '{args.model}' on {args.device}...")
    model = WhisperModel(args.model, device=args.device, compute_type=compute)

    rows_t, rows_s = [], []
    t0, audio_done = time.time(), 0.0

    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([done_t, pd.DataFrame(rows_t)], ignore_index=True).to_csv(
            args.out, index=False, encoding="utf-8-sig")
        pd.concat([done_s, pd.DataFrame(rows_s)], ignore_index=True).to_csv(
            args.out_segments, index=False, encoding="utf-8-sig")

    for i, (_, s) in enumerate(df.iterrows(), 1):
        flac = args.audio_dir / f"{int(s['fichier']):04d}.flac"
        if not flac.exists():
            continue
        dur = min(s["duration_s"], args.max_seconds)
        segs, dropped = transcribe_scene(model, flac, s["start_s"], dur, s["lang_pred"],
                                         args.beam_size, hotwords)
        text = " ".join(seg["text"] for seg in segs)
        rows_t.append({
            "scene_uid": s["scene_uid"], "fichier": int(s["fichier"]), "lang": s["lang_pred"],
            "seconds_transcribed": round(dur, 1), "scene_duration_s": round(s["duration_s"], 1),
            "n_segments": len(segs), "n_dropped": dropped, "n_words": len(text.split()),
            "mean_logprob": round(float(np.mean([g["avg_logprob"] for g in segs])), 3) if segs else np.nan,
            "text": text,
        })
        rows_s += [{"scene_uid": s["scene_uid"], **g} for g in segs]

        audio_done += dur
        elapsed = time.time() - t0
        speed = audio_done / elapsed if elapsed else 0          # seconds of audio per second
        eta = (todo_audio - audio_done) / speed / 60 if speed else float("nan")
        preview = (text[:90] + "…") if len(text) > 90 else text
        print(f"[{i}/{len(df)}] {s['scene_uid']} [{s['lang_pred']}] {preview!r}")
        print(f"          {speed:.1f}x real time, ~{eta:.0f} min left")
        if i % 10 == 0:
            save()

    save()
    print(f"[OK] {len(done_t) + len(rows_t)} scenes -> {args.out}")
    print(f"     segments with timestamps -> {args.out_segments}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    p.add_argument("--language", type=Path, default=Path("processed/language_id.csv"))
    p.add_argument("--audio-dir", type=Path, default=Path("processed/audio"))
    p.add_argument("--tag", default=None,
                   help="name of this run, e.g. 'base' or 'vocab' -> processed/transcripts_<tag>.csv")
    p.add_argument("--vocabulary", type=Path, default=None,
                   help="vocabulary list from build_vocabulary.py (e.g. processed/vocabulary.txt)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--out-segments", type=Path, default=None)
    p.add_argument("--model", default="small", help="tiny / base / small / medium / large-v3-turbo")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "auto"])
    p.add_argument("--max-seconds", type=float, default=120.0,
                   help="transcribe at most this many seconds from the start of each scene")
    p.add_argument("--beam-size", type=int, default=1, help="1 = fast; 5 = a bit more accurate")
    p.add_argument("--splits", nargs="*", default=None, choices=["train", "val", "test"],
                   help="only scenes of these splits, e.g. --splits val test")
    p.add_argument("--limit", type=int, default=None, help="only the first N scenes (testing)")
    main(p.parse_args())
