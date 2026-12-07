"""First audio analysis: is there actual sound in each scene?

Computes loudness features per scene from the FLAC files produced by
extract_audio.py, predicts `has_sound`, and checks the prediction against
the 'sans son' weak labels from weak_labels.py.

Only needs numpy + pandas + ffmpeg (no ML libraries yet).

Usage:
    python audio_energy.py
    python audio_energy.py --silence-db -50 --active-ratio 0.05
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_RATE = 16_000
FRAME_S = 0.05                       # 50 ms analysis frames
FRAME_LEN = int(SAMPLE_RATE * FRAME_S)
CHUNK_FRAMES = 1200                  # read 60 s of audio at a time (keeps RAM low on 4 h tapes)


def frame_db(flac_path: Path) -> np.ndarray:
    """Stream a FLAC through ffmpeg and return the RMS level (dBFS) of every 50 ms frame."""
    cmd = ["ffmpeg", "-loglevel", "error", "-i", str(flac_path),
           "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    out, leftover = [], b""
    chunk_bytes = CHUNK_FRAMES * FRAME_LEN * 2
    while True:
        buf = proc.stdout.read(chunk_bytes)
        if not buf:
            break
        buf = leftover + buf
        n_frames = len(buf) // (FRAME_LEN * 2)
        leftover = buf[n_frames * FRAME_LEN * 2:]
        x = np.frombuffer(buf[: n_frames * FRAME_LEN * 2], dtype=np.int16)
        x = x.astype(np.float32).reshape(n_frames, FRAME_LEN) / 32768.0
        rms = np.sqrt(np.mean(x ** 2, axis=1))
        out.append(20 * np.log10(rms + 1e-10))
    proc.wait()
    return np.concatenate(out) if out else np.array([])


def scene_features(db: np.ndarray, start_s: float, end_s: float, silence_db: float) -> dict:
    a, b = int(start_s / FRAME_S), int(end_s / FRAME_S)
    seg = db[a:b]
    if len(seg) == 0:
        return {"rms_db_mean": np.nan, "rms_db_p95": np.nan, "rms_db_p10": np.nan,
                "dynamic_range_db": np.nan, "active_ratio": np.nan, "audio_covered": False}
    p95, p10 = np.percentile(seg, 95), np.percentile(seg, 10)
    return {
        "rms_db_mean": float(seg.mean()),
        "rms_db_p95": float(p95),          # how loud the loud parts are
        "rms_db_p10": float(p10),          # noise floor
        "dynamic_range_db": float(p95 - p10),  # speech/music varies a lot, hum/hiss doesn't
        "active_ratio": float((seg > silence_db).mean()),
        "audio_covered": (b - a) == len(seg),  # False if the scene runs past the end of the audio
    }


def main(args) -> None:
    manifest = pd.read_csv(args.manifest, encoding="utf-8-sig")
    rows = []
    for fid, scenes in manifest.groupby("fichier"):
        flac = args.audio_dir / f"{int(fid):04d}.flac"
        if not flac.exists():
            continue
        print(f"[INFO] video {int(fid):04d}: {len(scenes)} scenes")
        db = frame_db(flac)
        for _, s in scenes.iterrows():
            f = scene_features(db, s["start_s"], s["end_s"], args.silence_db)
            rows.append({"scene_uid": s["scene_uid"], "fichier": int(fid), **f})

    if not rows:
        print(f"[WARN] No FLAC files found in {args.audio_dir}. Run extract_audio.py first.")
        return

    feats = pd.DataFrame(rows)
    feats["has_sound"] = (
        (feats["active_ratio"] > args.active_ratio)
        & (feats["dynamic_range_db"] > args.min_dynamic_range)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    feats.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"[OK] {len(feats)} scenes -> {args.out}")

    # ---- sanity check against the archivists' 'sans son' labels ----
    if args.weak_labels.exists():
        wl = pd.read_csv(args.weak_labels, encoding="utf-8-sig")[["scene_uid", "is_silent"]]
        ev = feats.merge(wl, on="scene_uid")
        truth = ~ev["is_silent"]   # True = archivist says there is sound
        pred = ev["has_sound"]
        print("\nhas_sound vs. comments (silent = 'sans son' in commentaire_fr):")
        print(pd.crosstab(truth.map({True: "label: sound", False: "label: silent"}),
                          pred.map({True: "pred: sound", False: "pred: silent"})))
        print("\nFeature medians by label (use these to tune the thresholds):")
        print(ev.groupby("is_silent")[["rms_db_p95", "rms_db_p10", "dynamic_range_db", "active_ratio"]]
                .median().rename(index={False: "sound", True: "silent"}).round(2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    p.add_argument("--audio-dir", type=Path, default=Path("processed/audio"))
    p.add_argument("--weak-labels", type=Path, default=Path("processed/audio_weak_labels.csv"))
    p.add_argument("--out", type=Path, default=Path("processed/audio_energy.csv"))
    p.add_argument("--silence-db", type=float, default=-45.0, help="frame counts as active above this dBFS")
    p.add_argument("--active-ratio", type=float, default=0.10, help="min fraction of active frames")
    p.add_argument("--min-dynamic-range", type=float, default=10.0, help="min p95-p10 spread in dB")
    args = p.parse_args()
    main(args)
