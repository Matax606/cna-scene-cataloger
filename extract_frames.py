"""
Extraction de N images par scène, réparties uniformément sur toute la scène.

Pour chaque ligne du manifest (scenes_manifest.csv), on découpe [start_s, end_s]
en N intervalles égaux et on prend l'image au centre de chacun.
Exemple N=10, scène de 0 à 60 s -> images à 3, 9, 15, ..., 57 s.

Sorties :
  <out-dir>/<scene_uid>/00.jpg, 01.jpg, ...
  <out-dir>/frames_index.csv   (scene_uid, frame_idx, t_s, frame_path)

Exemples :
  python extract_frames.py --manifest processed/scenes_manifest.csv
  python extract_frames.py --manifest processed/scenes_manifest.csv --n-frames 10 --out-dir processed/frames_10
  python extract_frames.py --manifest processed/scenes_manifest.csv --video-dir data/videos   # si les chemins du manifest ne sont pas les tiens
"""
import argparse
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".mxf", ".m4v", ".mpg", ".mpeg"}


def index_video_files(video_dir: Path) -> dict[int, Path]:
    """Associe chaque numéro de fichier (colonne `fichier`) à une vidéo du dossier (même logique que prepare_scenes.py)."""
    mapping: dict[int, Path] = {}
    for path in sorted(video_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTS:
            continue
        m = re.search(r"(\d+)$", path.stem)
        if m and int(m.group(1)) not in mapping:
            mapping[int(m.group(1))] = path
    return mapping


def resolve_paths(df: pd.DataFrame, video_dir: Path | None) -> pd.DataFrame:
    """Garde video_path s'il existe sur ta machine, sinon le reconstruit depuis --video-dir + fichier.
    Ne retire aucune scène : ajoute la colonne has_video (True si la vidéo est sur cette machine)."""
    df = df.copy()
    df["video_path"] = df["video_path"].fillna("").astype(str)
    exists = df["video_path"].map(lambda p: bool(p) and Path(p).is_file())
    if video_dir is not None and not exists.all():
        mapping = index_video_files(video_dir)
        rebuilt = df["fichier"].map(lambda f: str(mapping.get(int(f), "")))
        df.loc[~exists, "video_path"] = rebuilt[~exists]
        exists = df["video_path"].map(lambda p: bool(p) and Path(p).is_file())
    df["has_video"] = exists.to_numpy()
    return df


def frame_times(start: float, end: float, n: int) -> list[float]:
    """Centres de N intervalles égaux entre start et end."""
    step = (end - start) / n
    return [start + (i + 0.5) * step for i in range(n)]


def extract_one(video_path: str, t: float, out_file: Path, width: int) -> None:
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{t:.3f}",            # -ss avant -i : recherche rapide (et précise, car on réencode l'image)
        "-i", video_path,
        "-frames:v", "1",
        "-vf", f"scale={width}:-2",   # réduit la taille : suffisant pour les features, beaucoup moins lourd
        "-q:v", "3",
        str(out_file),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("processed/frames"))
    ap.add_argument("--n-frames", type=int, default=10, help="Images par scène")
    ap.add_argument("--video-dir", type=Path, default=None, help="Ton dossier de vidéos, si les chemins du manifest ne sont pas les tiens")
    ap.add_argument("--width", type=int, default=384, help="Largeur des images extraites (px)")
    ap.add_argument("--min-duration", type=float, default=0.5, help="Ignore les scènes plus courtes (s)")
    ap.add_argument("--skip-overlaps", action="store_true", help="Ignore les scènes overlaps_prev = True")
    ap.add_argument("--limit", type=int, default=None, help="Ne traite que les N premières scènes (pour tester)")
    ap.add_argument("--workers", type=int, default=4, help="Nombre d'appels ffmpeg en parallèle")
    args = ap.parse_args()

    df = pd.read_csv(args.manifest, encoding="utf-8-sig")
    df = resolve_paths(df, args.video_dir)

    # Une scène dont toutes les images sont déjà extraites reste dans l'index même si sa vidéo n'est pas
    # sur cette machine (sinon frames_index.csv serait réécrit avec seulement les scènes dont on a la vidéo).
    done = df["scene_uid"].map(lambda u: all((args.out_dir / str(u) / f"{i:02d}.jpg").exists()
                                             for i in range(args.n_frames)))
    keep = df["has_video"] | done
    n_old = int((~df["has_video"] & done).sum())
    n_drop = int((~keep).sum())
    print(f"[INFO] {int(df['has_video'].sum())} scènes avec vidéo sur cette machine, {n_old} sans vidéo mais "
          f"images déjà extraites (gardées dans l'index), {n_drop} ignorées (ni vidéo ni images).")
    df = df[keep]

    n_before = len(df)
    df = df[df["duration_s"] >= args.min_duration]
    if args.skip_overlaps and "overlaps_prev" in df:
        df = df[~df["overlaps_prev"].astype(bool)]
    if len(df) < n_before:
        print(f"[INFO] {n_before - len(df)} scènes trop courtes ou en chevauchement ignorées.")
    if args.limit:
        df = df.head(args.limit)

    # Liste de toutes les images à extraire
    jobs, rows = [], []
    for _, r in df.iterrows():
        scene_dir = args.out_dir / r["scene_uid"]
        scene_dir.mkdir(parents=True, exist_ok=True)
        # On évite la toute dernière image de la scène (elle peut déjà appartenir à la suivante)
        end = r["end_s"] - 1.0 / float(r.get("fps", 25) or 25)
        for i, t in enumerate(frame_times(r["start_s"], max(end, r["start_s"] + 0.01), args.n_frames)):
            out_file = scene_dir / f"{i:02d}.jpg"
            # Chemin relatif au dossier de sortie, avec des « / » : le dossier marche sur Windows, Mac et Linux
            rows.append({"scene_uid": r["scene_uid"], "frame_idx": i, "t_s": round(t, 3),
                         "frame_path": out_file.relative_to(args.out_dir).as_posix()})
            if not out_file.exists() and r["has_video"]:
                jobs.append((r["video_path"], t, out_file))

    print(f"[INFO] {len(df)} scènes x {args.n_frames} images = {len(rows)} images ({len(jobs)} à extraire, le reste existe déjà).")

    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(extract_one, vp, t, f, args.width) for vp, t, f in jobs]
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except subprocess.CalledProcessError:
                errors += 1
            if k % 200 == 0 or k == len(futures):
                print(f"  {k}/{len(futures)} images")

    # Index final : seulement les images réellement présentes
    index = pd.DataFrame(rows)
    index = index[index["frame_path"].map(lambda p: (args.out_dir / p).is_file())]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    index.to_csv(args.out_dir / "frames_index.csv", index=False)
    print(f"[OK] {len(index)} images, {index['scene_uid'].nunique()} scènes -> {args.out_dir / 'frames_index.csv'}"
          + (f"  ({errors} erreurs ffmpeg)" if errors else ""))


if __name__ == "__main__":
    main()
