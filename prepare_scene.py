import argparse
import hashlib
import json
import re
import subprocess
import unicodedata
from pathlib import Path

import pandas as pd

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".mxf", ".m4v", ".mpg", ".mpeg"}


def slugify(text: str) -> str:
    """Convert French category names into coherent slugs."""
    norm = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-zA-Z0-9]+", "_", norm).strip("_").lower()


def index_video_files(video_dir: Path) -> dict[int, Path]:
    """ Map integer files IDs to actual video files in video_dir. """
    mapping: dict[int, Path] = {}
    for path in sorted(video_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTS:
            continue
        stem = path.stem
        if stem.isdigit():
            fid = int(stem)
        else:
            m = re.search(r"(\d+)$", stem)
            if not m:
                continue
            fid = int(m.group(1))
        if fid not in mapping:
            mapping[fid] = path
    return mapping


def probe_video(video_path: Path) -> dict:
    """Read exact FPS, duration, resolution, and audio presence via ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    meta = json.loads(res.stdout)

    v_stream = next((s for s in meta.get("streams", []) if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in meta.get("streams", []) if s.get("codec_type") == "audio"), None)

    r_fps = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "25/1"
    num, den = map(float, r_fps.split("/"))
    fps = num / den if den else 25.0

    return {
        "fps": round(fps, 4),
        "video_duration_s": float(meta.get("format", {}).get("duration", 0.0)),
        "width": int(v_stream.get("width", 0)),
        "height": int(v_stream.get("height", 0)),
        "has_audio": a_stream is not None,
    }


def smpte_to_seconds(tc_str: str, fps: float) -> float:
    """ Convert SMPTE timecode to seconds. """
    s = str(tc_str).strip()
    is_drop_frame = ";" in s
    h, m, sec, frames = map(int, re.split(r"[:;.]", s))

    if is_drop_frame and abs(fps - 29.97) < 0.05:
        total_min = 60 * h + m
        dropped = 2 * (total_min - total_min // 10)
        total_frames = 30 * (3600 * h + 60 * m + sec) + frames - dropped
        return total_frames / (30000.0 / 1001.0)

    return h * 3600.0 + m * 60.0 + sec + (frames / fps)


def assign_video_split(file_id: int) -> str:
    """Deterministic video-level 70/15/15 train/val/test split (no scene leakage)."""
    bucket = int(hashlib.md5(f"cna_{file_id}".encode()).hexdigest(), 16) % 100
    if bucket < 70:
        return "train"
    elif bucket < 85:
        return "val"
    return "test"


def build_manifest(csv_path: Path, video_dir: Path, out_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    video_map = index_video_files(video_dir)

    probe_cache: dict[int, dict] = {}
    missing_ids = []
    for fid in sorted(df["fichier"].unique()):
        vpath = video_map.get(int(fid))
        if vpath is None:
            missing_ids.append(int(fid))
            probe_cache[int(fid)] = {
                "video_path": "",
                "fps": 29.97 if df.loc[df["fichier"] == fid, "tc in"].str.contains(";").any() else 25.0,
                "video_duration_s": None,
                "width": None,
                "height": None,
                "has_audio": None,
            }
        else:
            info = probe_video(vpath)
            info["video_path"] = str(vpath)
            probe_cache[int(fid)] = info

    if missing_ids:
        print(f"[WARN] Could not find video files for {len(missing_ids)} fichier IDs: {missing_ids[:10]}...")

    records = []
    for row_idx, row in df.iterrows():
        fid = int(row["fichier"])
        info = probe_cache[fid]
        fps = info["fps"]

        start_s = smpte_to_seconds(row["tc in"], fps)
        end_s = smpte_to_seconds(row["tc out"], fps)
        cat_raw = str(row["intitulé event"]).strip()
        cat_slug = slugify(cat_raw)

        scene_uid = f"vid{fid:04d}_ord{int(row['ordre']):03d}_r{row_idx:04d}"

        records.append({
            "scene_uid": scene_uid,
            "fichier": fid,
            "ordre": int(row["ordre"]),
            "video_path": info["video_path"],
            "fps": fps,
            "tc_in": row["tc in"],
            "tc_out": row["tc out"],
            "start_s": round(start_s, 3),
            "end_s": round(end_s, 3),
            "duration_s": round(end_s - start_s, 3),
            "category": cat_raw,
            "category_slug": cat_slug,
            "commentaire_fr": row["commentaire fr"],
            "commentaire_en": row["commentaire en"],
            "has_audio": info["has_audio"],
            "split": assign_video_split(fid),
        })

    manifest = pd.DataFrame(records)

    manifest = manifest.sort_values(["fichier", "start_s", "end_s"]).reset_index(drop=True)
    prev_end = manifest.groupby("fichier")["end_s"].shift(1)
    manifest["overlaps_prev"] = (manifest["start_s"] < prev_end - 0.05).fillna(False)

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_csv = out_dir / "scenes_manifest.csv"
    manifest.to_csv(manifest_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved {len(manifest)} scenes across {manifest['fichier'].nunique()} videos -> {manifest_csv}")
    print(f"     Overlapping rows flagged: {int(manifest['overlaps_prev'].sum())}")
    return manifest


def trim_scenes(
    manifest: pd.DataFrame,
    clips_dir: Path,
    categories: list[str] | None = None,
    limit: int | None = None,
    reencode: bool = False,
) -> None:
    """Trim selected scenes into clips/<category_slug>/<scene_uid>_<category_slug>.mp4."""
    subset = manifest[manifest["video_path"] != ""].copy()
    if categories:
        allowed = {slugify(c) for c in categories}
        subset = subset[subset["category_slug"].isin(allowed)]
    if limit:
        subset = subset.head(limit)

    print(f"[INFO] Trimming {len(subset)} scenes ({'re-encode' if reencode else 'lossless -c copy'})...")
    for _, row in subset.iterrows():
        cat_dir = clips_dir / row["category_slug"]
        cat_dir.mkdir(parents=True, exist_ok=True)
        out_file = cat_dir / f"{row['scene_uid']}_{row['category_slug']}.mp4"
        if out_file.exists():
            continue

        duration = row["duration_s"]
        if duration <= 0:
            print(f"[SKIP] Non-positive duration for {row['scene_uid']}")
            continue

        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{row['start_s']:.3f}",
            "-i", row["video_path"],
            "-t", f"{duration:.3f}",
        ]
        if reencode:
            cmd += ["-c:v", "libx264", "-crf", "23", "-preset", "fast", "-c:a", "aac"]
        else:
            cmd += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
        cmd.append(str(out_file))

        subprocess.run(cmd, check=True)

    print(f"[OK] Clips written to {clips_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("processed"))
    parser.add_argument("--trim", action="store_true", help="Physically trim clips with ffmpeg")
    parser.add_argument("--categories", nargs="*", default=None, help="Filter categories to trim")
    parser.add_argument("--limit", type=int, default=None, help="Max number of clips to trim")
    parser.add_argument("--reencode", action="store_true", help="Frame-exact cuts")
    args = parser.parse_args()

    manifest_df = build_manifest(args.csv, args.video_dir, args.out_dir)
    if args.trim:
        trim_scenes(
            manifest_df,
            clips_dir=args.out_dir / "clips",
            categories=args.categories,
            limit=args.limit,
            reencode=args.reencode,
        )