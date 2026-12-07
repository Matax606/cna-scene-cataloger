"""Shared helpers for the boundary-detection scripts: manifest loading, ground truth, metrics."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

SEG_DIR = Path("processed/seg")
EDGE_S = 1.0
MERGE_S = 0.5
GAP_MIN_S = 1.0
MASK_MARGIN_S = 2.0
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".mxf", ".m4v", ".mpg", ".mpeg"}


def index_video_files(video_dir: Path) -> dict[int, Path]:
    mapping: dict[int, Path] = {}
    for path in sorted(video_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTS:
            continue
        m = re.search(r"(\d+)$", path.stem)
        if m and int(m.group(1)) not in mapping:
            mapping[int(m.group(1))] = path
    return mapping


def resolve_paths(df: pd.DataFrame, video_dir: Path | None) -> pd.DataFrame:
    df = df.copy()
    df["video_path"] = df["video_path"].fillna("").astype(str)
    exists = df["video_path"].map(lambda p: bool(p) and Path(p).is_file())
    if video_dir is not None and not exists.all():
        mapping = index_video_files(video_dir)
        rebuilt = df["fichier"].map(lambda f: str(mapping.get(int(f), "")))
        df.loc[~exists, "video_path"] = rebuilt[~exists]
        exists = df["video_path"].map(lambda p: bool(p) and Path(p).is_file())
    n_missing = int((~exists).sum())
    if n_missing:
        print(f"[INFO] {n_missing} scenes skipped (video not found), {int(exists.sum())} kept "
              f"across {df.loc[exists, 'fichier'].nunique()} videos. Check --video-dir if unexpected.")
    return df[exists]


def load_manifest(manifest_path: Path, video_dir: Path | None = None, splits_csv: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(manifest_path, encoding="utf-8-sig")
    df = resolve_paths(df, video_dir)
    if splits_csv is not None:
        sp = pd.read_csv(splits_csv)[["fichier", "split"]].drop_duplicates("fichier")
        df = df.drop(columns=["split"]).merge(sp, on="fichier", how="inner")
    return df


def video_table(manifest: pd.DataFrame) -> pd.DataFrame:
    return (manifest.groupby("fichier")
            .agg(video_path=("video_path", "first"), fps=("fps", "first"), split=("split", "first"))
            .reset_index().sort_values("fichier").reset_index(drop=True))


def probe_duration(video_path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", video_path],
                         capture_output=True, text=True, check=True).stdout
    return float(json.loads(out)["format"]["duration"])


def get_video_info(vtable: pd.DataFrame, seg_dir: Path = SEG_DIR) -> pd.DataFrame:
    seg_dir.mkdir(parents=True, exist_ok=True)
    f = seg_dir / "video_info.csv"
    cache = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["fichier", "duration_s"])
    known = dict(zip(cache["fichier"], cache["duration_s"]))
    for r in vtable.itertuples():
        if r.fichier not in known:
            known[r.fichier] = probe_duration(r.video_path)
    info = pd.DataFrame({"fichier": list(known), "duration_s": list(known.values())})
    info.to_csv(f, index=False)
    return vtable.merge(info, on="fichier", how="left")


def gt_for_video(scenes: pd.DataFrame, duration: float, tol_mask: float = MASK_MARGIN_S):
    """Returns (boundary times, masked intervals). Masked = unindexed parts, ignored in evaluation."""
    sc = scenes.sort_values(["start_s", "end_s"])
    starts, ends = sc["start_s"].to_numpy(float), sc["end_s"].to_numpy(float)
    pts = np.sort(np.concatenate([starts, ends]))
    pts = pts[(pts > EDGE_S) & (pts < duration - EDGE_S)]
    merged: list[float] = []
    for p in pts:
        if merged and p - merged[-1] < MERGE_S:
            continue
        merged.append(float(p))

    masks: list[tuple[float, float]] = []
    cover_end = starts[0]
    if starts[0] > GAP_MIN_S:
        masks.append((0.0, starts[0] - tol_mask))
    for s, e in zip(starts, ends):
        if s - cover_end > GAP_MIN_S:
            masks.append((cover_end + tol_mask, s - tol_mask))
        cover_end = max(cover_end, e)
    if duration - cover_end > GAP_MIN_S:
        masks.append((cover_end + tol_mask, duration))
    masks = [(a, b) for a, b in masks if b > a]
    return np.array(merged, dtype=float), masks


def build_gt(manifest: pd.DataFrame, vinfo: pd.DataFrame):
    dur = dict(zip(vinfo["fichier"], vinfo["duration_s"]))
    gt, masks = {}, {}
    for fid, g in manifest.groupby("fichier"):
        gt[fid], masks[fid] = gt_for_video(g, dur[fid])
    return gt, masks


def in_mask(times: np.ndarray, masks: list[tuple[float, float]]) -> np.ndarray:
    out = np.zeros(len(times), dtype=bool)
    for a, b in masks:
        out |= (times >= a) & (times <= b)
    return out


def n_matches(pred: np.ndarray, gt: np.ndarray, tol: float) -> int:
    """One-to-one matches between predictions and ground truth within ±tol seconds."""
    if len(pred) == 0 or len(gt) == 0:
        return 0
    pred = np.sort(pred)
    idx = np.searchsorted(gt, pred)
    left = np.abs(pred - gt[np.clip(idx - 1, 0, len(gt) - 1)])
    right = np.abs(pred - gt[np.clip(idx, 0, len(gt) - 1)])
    pred = pred[np.minimum(left, right) <= tol]
    if len(pred) == 0:
        return 0
    cost = np.abs(pred[:, None] - gt[None, :])
    cost = np.where(cost <= tol, cost, 1e6)
    r, c = linear_sum_assignment(cost)
    return int((cost[r, c] <= tol).sum())


def evaluate(pred: dict, gt: dict, masks: dict, tols=(0.5, 1.0, 2.0), fichiers=None) -> dict:
    """Micro-averaged boundary precision / recall / F1 per tolerance."""
    fichiers = list(gt) if fichiers is None else list(fichiers)
    out = {}
    for tol in tols:
        tp = n_pred = n_gt = 0
        for f in fichiers:
            p = np.asarray(pred.get(f, []), dtype=float)
            p = p[~in_mask(p, masks.get(f, []))] if len(p) else p
            tp += n_matches(p, gt[f], tol)
            n_pred += len(p)
            n_gt += len(gt[f])
        prec = tp / n_pred if n_pred else 0.0
        rec = tp / n_gt if n_gt else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[tol] = {"precision": prec, "recall": rec, "f1": f1, "n_pred": n_pred, "n_gt": n_gt, "tp": tp}
    return out


def nms_1d(times: np.ndarray, scores: np.ndarray, min_sep: float) -> np.ndarray:
    order = np.argsort(-scores)
    kept: list[int] = []
    kept_t = np.empty(0)
    for i in order:
        if len(kept_t) == 0 or np.min(np.abs(kept_t - times[i])) >= min_sep:
            kept.append(int(i))
            kept_t = np.append(kept_t, times[i])
    return np.array(sorted(kept), dtype=int)


def fmt_eval(res: dict) -> str:
    return " | ".join(f"±{t}s P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f}" for t, v in res.items())