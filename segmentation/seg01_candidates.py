"""
Step 1: candidate cuts (high recall) with TransNetV2 and/or PySceneDetect.

  python seg01_candidates.py --video-dir path/to/video/dir --method transnet
  python seg01_candidates.py --method pysd --workers 4

TransNetV2 needs third_party/transnetv2/transnetv2_pytorch.py (official repo, inference-pytorch)
and transnetv2-pytorch-weights.pth (https://huggingface.co/Sn4kehead/TransNetV2).
"""
import argparse
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from seg_common import SEG_DIR, get_video_info, load_manifest, video_table

TN_W, TN_H = 48, 27
WIN, STRIDE = 100, 50
FRAME_BYTES = TN_W * TN_H * 3


def iter_frames_small(video_path: str, chunk: int = 2000):
    cmd = ["ffmpeg", "-loglevel", "error", "-i", video_path, "-an", "-sn",
           "-vf", f"scale={TN_W}:{TN_H}:flags=bilinear", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    try:
        while True:
            buf = proc.stdout.read(FRAME_BYTES * chunk)
            n = len(buf) // FRAME_BYTES
            if n == 0:
                break
            yield np.frombuffer(buf[: n * FRAME_BYTES], dtype=np.uint8).reshape(n, TN_H, TN_W, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def read_frames_small(video_path: str) -> np.ndarray:
    blocks = list(iter_frames_small(video_path))
    return np.concatenate(blocks) if blocks else np.zeros((0, TN_H, TN_W, 3), np.uint8)


def load_transnet(transnet_dir: Path, device: str):
    import torch
    sys.path.insert(0, str(transnet_dir))
    try:
        from transnetv2_pytorch import TransNetV2
    except ImportError as e:
        raise SystemExit(f"[ERROR] transnetv2_pytorch.py not found in {transnet_dir} ({e}).")
    model = TransNetV2()
    model.load_state_dict(torch.load(transnet_dir / "transnetv2-pytorch-weights.pth", map_location="cpu", weights_only=True))
    return model.eval().to(device)


def _run_windows(model, windows: list, device: str) -> np.ndarray:
    import torch
    x = torch.from_numpy(np.stack(windows)).to(device)
    with torch.no_grad():
        res = model(x)
    logits = res[0] if isinstance(res, (tuple, list)) else res
    if isinstance(logits, dict):
        logits = logits["many_hot"]
    p = logits if (float(logits.min()) >= 0 and float(logits.max()) <= 1) else torch.sigmoid(logits)
    c0 = WIN // 2 - STRIDE // 2
    return p.reshape(p.shape[0], WIN)[:, c0:c0 + STRIDE].float().cpu().numpy().reshape(-1)


def transnet_probs_stream(model, frame_blocks, device: str, batch: int = 8, log_every_s: float = 20.0, fps: float = 25.0):
    """Per-frame cut probability, streamed. Same windowing as the official repo (pad 25, windows of 100, keep middle 50)."""
    pad_start = WIN // 2 - STRIDE // 2
    buf, pending, out = None, [], []
    n, last = 0, None
    t0 = t_log = time.time()

    def flush():
        if pending:
            out.append(_run_windows(model, pending, device))
            pending.clear()

    for block in frame_blocks:
        if buf is None:
            buf = np.repeat(block[:1], pad_start, axis=0)
        buf = np.concatenate([buf, block])
        n += len(block)
        last = block[-1:]
        while len(buf) >= WIN:
            pending.append(buf[:WIN])
            buf = buf[STRIDE:]
            if len(pending) >= batch:
                flush()
        if time.time() - t_log > log_every_s:
            t_log = time.time()
            print(f"      ... {n} frames read ({n / fps / 60:.1f} min of video), "
                  f"{n / (t_log - t0):.0f} frames/s", flush=True)
    if buf is None:
        return np.zeros(0, dtype=np.float32)
    r = n % STRIDE or STRIDE
    buf = np.concatenate([buf, np.repeat(last, pad_start + STRIDE - r, axis=0)])
    while len(buf) >= WIN:
        pending.append(buf[:WIN])
        buf = buf[STRIDE:]
    flush()
    return np.concatenate(out)[:n].astype(np.float32)


def transnet_probs(model, frames: np.ndarray, device: str, batch: int = 8) -> np.ndarray:
    return transnet_probs_stream(model, [frames] if len(frames) else [], device, batch, log_every_s=1e9)


def peaks(probs: np.ndarray, thr: float, radius: int = 2) -> np.ndarray:
    if len(probs) == 0:
        return np.zeros(0, dtype=int)
    pad = np.pad(probs, radius, constant_values=0)
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * radius + 1)
    return np.where((probs >= thr) & (probs >= win.max(axis=1)))[0]


def run_transnet(vt: pd.DataFrame, out_dir: Path, args) -> None:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        raise SystemExit(
            "[ERROR] PyTorch cannot see your NVIDIA GPU (torch.cuda.is_available() == False).\n"
            "  You probably have the CPU build of torch. Run `python check_setup.py` for details.\n"
            "  (To force CPU anyway, very slow: --allow-cpu)")
    print(f"[INFO] TransNetV2 on {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""), flush=True)
    model = load_transnet(args.transnet_dir, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, r in enumerate(vt.itertuples(), 1):
        f_out = out_dir / f"{r.fichier:04d}.csv"
        if f_out.exists():
            print(f"  [{k}/{len(vt)}] video {r.fichier}: already done", flush=True)
            continue
        print(f"  [{k}/{len(vt)}] video {r.fichier}: {Path(r.video_path).name} ...", flush=True)
        t0 = time.time()
        probs = transnet_probs_stream(model, iter_frames_small(r.video_path), device, fps=r.fps)
        idx = peaks(probs, args.cand_thr)
        tmp = f_out.with_suffix(".tmp")
        # a cut between frame i and i+1 means the new scene starts at frame i+1
        pd.DataFrame({"time_s": (idx + 1) / r.fps, "score": probs[idx]}).to_csv(tmp, index=False)
        np.save(out_dir / f"{r.fichier:04d}_probs.npy", probs.astype(np.float16))
        tmp.replace(f_out)
        dt = time.time() - t0
        print(f"      OK: {len(probs)} frames in {dt:.0f} s ({len(probs) / max(dt, 1e-6):.0f} frames/s), "
              f"{len(idx)} candidates, {(probs[idx] >= 0.5).sum()} with p >= 0.5", flush=True)


def _pysd_one(job):
    fichier, video_path, thr, out_dir = job
    f_out = Path(out_dir) / f"{fichier:04d}.csv"
    if f_out.exists():
        return fichier, "skip"
    from scenedetect import ContentDetector, SceneManager, open_video
    from scenedetect.stats_manager import StatsManager
    print(f"      PySceneDetect starting video {fichier}", flush=True)
    video = open_video(video_path)
    stats = StatsManager()
    sm = SceneManager(stats)
    sm.add_detector(ContentDetector(threshold=thr, min_scene_len=2))
    sm.detect_scenes(video, show_progress=False)
    rows = []
    for start, _ in sm.get_scene_list()[1:]:
        frame, score = start.get_frames(), np.nan
        for fr in (frame, frame - 1, frame + 1, frame + 2, frame - 2):  # frame numbering differs across versions
            try:
                v = stats.get_metrics(fr, ["content_val"])[0]
            except Exception:
                v = None
            if v is not None:
                score = v if np.isnan(score) else max(score, v)
        rows.append({"time_s": start.get_seconds(), "score": thr if np.isnan(score) else score})
    pd.DataFrame(rows, columns=["time_s", "score"]).to_csv(f_out, index=False)
    return fichier, len(rows)


def run_pysd(vt: pd.DataFrame, out_dir: Path, args) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(int(r.fichier), r.video_path, args.pysd_thr, str(out_dir)) for r in vt.itertuples()]
    print(f"[INFO] PySceneDetect ContentDetector(threshold={args.pysd_thr}) on {len(jobs)} videos, {args.workers} workers "
          f"(one message per finished video; a 1 h video can take several minutes)", flush=True)
    with Pool(args.workers) as pool:
        for k, (fid, n) in enumerate(pool.imap_unordered(_pysd_one, jobs), 1):
            print(f"  [{k}/{len(jobs)}] video {fid}: {n} cuts" if n != "skip" else f"  [{k}/{len(jobs)}] video {fid}: already done")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    ap.add_argument("--video-dir", type=Path, default=None)
    ap.add_argument("--splits-csv", type=Path, default=None, help="Optional CSV (fichier, split) overriding the manifest split")
    ap.add_argument("--seg-dir", type=Path, default=SEG_DIR)
    ap.add_argument("--method", choices=["transnet", "pysd", "both"], default="transnet")
    ap.add_argument("--transnet-dir", type=Path, default=Path("third_party/transnetv2"))
    ap.add_argument("--cand-thr", type=float, default=0.05, help="TransNetV2 low threshold, to keep many candidates")
    ap.add_argument("--pysd-thr", type=float, default=10.0, help="PySceneDetect low threshold (library default: 27)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel processes for PySceneDetect")
    ap.add_argument("--limit-videos", type=int, default=None, help="Only process the first N videos (testing)")
    ap.add_argument("--shortest-first", action="store_true", help="Process the shortest videos first")
    ap.add_argument("--allow-cpu", action="store_true", help="Allow TransNetV2 on CPU (very slow)")
    args = ap.parse_args()

    manifest = load_manifest(args.manifest, args.video_dir, args.splits_csv)
    vt = video_table(manifest)
    if args.shortest_first:
        vt = get_video_info(vt, args.seg_dir).sort_values("duration_s").drop(columns="duration_s")
    if args.limit_videos:
        vt = vt.head(args.limit_videos)
    get_video_info(vt, args.seg_dir)
    if args.method in ("transnet", "both"):
        run_transnet(vt, args.seg_dir / "candidates" / "transnet", args)
    if args.method in ("pysd", "both"):
        run_pysd(vt, args.seg_dir / "candidates" / "pysd", args)
    print("[OK] Candidates in", args.seg_dir / "candidates")


if __name__ == "__main__":
    main()