"""Extract the audio of every video once, as mono 16 kHz FLAC.

16 kHz mono is what Whisper, VAD models, SpeechBrain, pyannote, etc. expect,
so every later step reads these files instead of the (huge) videos.
Scenes are cut later in numpy from start_s / end_s (sample-exact,
unlike `ffmpeg -c copy` which cuts on keyframes).

Usage:
    python extract_audio.py --video-dir "D:/Downloads/Claude_Nicollier_dataset"
    python extract_audio.py --video-dir ... --limit 3        # quick test on 3 videos
"""
import argparse
import subprocess
from pathlib import Path

import pandas as pd

from prepare_scene import index_video_files

SAMPLE_RATE = 16_000


def extract_one(video_path: Path, out_path: Path) -> None:
    tmp = out_path.with_suffix(".tmp.flac")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video_path),
        "-map", "0:a:0",          # first audio stream
        "-vn",                    # drop video
        "-ac", "1",               # mono
        "-ar", str(SAMPLE_RATE),  # 16 kHz
        "-c:a", "flac",
        str(tmp),
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(out_path)  # only "finished" files get the final name


def main(manifest_path: Path, video_dir: Path, out_dir: Path, limit: int | None) -> None:
    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
    # Resolve paths on *this* machine (the manifest holds a teammate's Windows paths)
    video_map = index_video_files(video_dir)

    ids = sorted(manifest["fichier"].unique())
    if limit:
        ids = ids[:limit]

    out_dir.mkdir(parents=True, exist_ok=True)
    done, skipped, missing, failed = 0, 0, [], []
    for i, fid in enumerate(ids, 1):
        vpath = video_map.get(int(fid))
        if vpath is None:
            missing.append(int(fid))
            continue
        out_path = out_dir / f"{int(fid):04d}.flac"
        if out_path.exists():
            skipped += 1
            continue
        print(f"[{i}/{len(ids)}] {vpath.name} -> {out_path.name}")
        try:
            extract_one(vpath, out_path)
            done += 1
        except subprocess.CalledProcessError:
            failed.append(int(fid))

    print(f"[OK] extracted {done}, already there {skipped}, missing video {len(missing)}, failed {len(failed)}")
    if missing:
        print(f"     missing ids: {missing[:20]}")
    if failed:
        print(f"     failed ids (no audio stream?): {failed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    p.add_argument("--video-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("processed/audio"))
    p.add_argument("--limit", type=int, default=None, help="only the first N videos (for testing)")
    args = p.parse_args()
    main(args.manifest, args.video_dir, args.out_dir, args.limit)
