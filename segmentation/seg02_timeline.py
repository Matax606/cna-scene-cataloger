"""
Step 2: per-video timeline at 1 frame/s (CLIP embedding + low-level features), cached as .npz.

  python seg02_timeline.py --video-dir path/to/video/dir

After the first run has downloaded the CLIP weights, set HF_HUB_OFFLINE=1.
"""
import argparse
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from seg_common import SEG_DIR, get_video_info, load_manifest, video_table

SIZE = 224
CHUNK = 128
LOW_NAMES = ([f"h{i}" for i in range(8)] + [f"s{i}" for i in range(4)] + [f"v{i}" for i in range(4)] +
             ["brightness", "contrast", "black_ratio", "white_ratio", "sat_mean", "gray_ratio",
              "edge_density", "sharpness", "colorfulness"])


def low_level(img_rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    feats = []
    for ch, bins, rng in ((0, 8, 180), (1, 4, 256), (2, 4, 256)):
        h = cv2.calcHist([hsv], [ch], None, [bins], [0, rng]).ravel()
        feats.extend(h / (h.sum() + 1e-8))
    r, g, b = [c.astype(np.float32) for c in cv2.split(img_rgb)]
    rg, yb = r - g, 0.5 * (r + g) - b
    colorful = (np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)) / 255
    small = cv2.resize(gray, (112, 112))
    feats += [gray.mean() / 255, gray.std() / 255, (gray < 24).mean(), (gray > 231).mean(),
              hsv[..., 1].mean() / 255, (hsv[..., 1] < 25).mean(),
              (cv2.Canny(small, 100, 200) > 0).mean(), np.log1p(cv2.Laplacian(gray, cv2.CV_64F).var()), colorful]
    return np.asarray(feats, dtype=np.float32)


def read_frames_1fps(video_path: str):
    cmd = ["ffmpeg", "-loglevel", "error", "-i", video_path, "-an", "-sn",
           "-vf", f"fps=1,scale={SIZE}:{SIZE}", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n_bytes = SIZE * SIZE * 3
    try:
        while True:
            buf = proc.stdout.read(n_bytes * CHUNK)
            if not buf:
                break
            n = len(buf) // n_bytes
            if n:
                yield np.frombuffer(buf[: n * n_bytes], dtype=np.uint8).reshape(n, SIZE, SIZE, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def load_clip(model_name: str, pretrained: str, device: str):
    import open_clip
    import torch
    model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    model = model.eval().to(device)
    if device == "cuda":
        model = model.half()
    mean = torch.tensor(open_clip.OPENAI_DATASET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(open_clip.OPENAI_DATASET_STD, device=device).view(1, 3, 1, 1)
    return model, mean, std


def embed(model, mean, std, frames: np.ndarray, device: str) -> np.ndarray:
    import torch
    x = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 255.0
    x = (x - mean) / std
    if device == "cuda":
        x = x.half()
    with torch.no_grad():
        e = model.encode_image(x).float()
        e = e / e.norm(dim=-1, keepdim=True)
    return e.cpu().numpy().astype(np.float16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    ap.add_argument("--video-dir", type=Path, default=None)
    ap.add_argument("--splits-csv", type=Path, default=None)
    ap.add_argument("--seg-dir", type=Path, default=SEG_DIR)
    ap.add_argument("--clip-model", default="ViT-B-32")
    ap.add_argument("--clip-pretrained", default="laion2b_s34b_b79k")
    ap.add_argument("--limit-videos", type=int, default=None, help="Only process the first N videos (testing)")
    ap.add_argument("--shortest-first", action="store_true", help="Process the shortest videos first")
    args = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] CLIP {args.clip_model} ({args.clip_pretrained}) on {device}")
    model, mean, std = load_clip(args.clip_model, args.clip_pretrained, device)

    vt = video_table(load_manifest(args.manifest, args.video_dir, args.splits_csv))
    if args.shortest_first:
        vt = get_video_info(vt, args.seg_dir).sort_values("duration_s").drop(columns="duration_s")
    if args.limit_videos:
        vt = vt.head(args.limit_videos)
    out_dir = args.seg_dir / "timeline"
    out_dir.mkdir(parents=True, exist_ok=True)

    for k, r in enumerate(vt.itertuples(), 1):
        f_out = out_dir / f"{r.fichier:04d}.npz"
        if f_out.exists():
            print(f"  [{k}/{len(vt)}] video {r.fichier}: already done", flush=True)
            continue
        print(f"  [{k}/{len(vt)}] video {r.fichier}: {Path(r.video_path).name} ...", flush=True)
        t0 = time.time()
        embs, lows = [], []
        for block in read_frames_1fps(r.video_path):
            embs.append(embed(model, mean, std, block, device))
            lows.append(np.stack([low_level(im) for im in block]))
            done = sum(len(e) for e in embs)
            if done % (CHUNK * 10) < CHUNK:
                print(f"      ... {done / 60:.1f} min of video processed", flush=True)
        if not embs:
            print(f"  [WARN] video {r.fichier}: no frames read")
            continue
        np.savez_compressed(f_out, emb=np.concatenate(embs), low=np.concatenate(lows), low_names=np.array(LOW_NAMES))
        n = sum(len(e) for e in embs)
        print(f"      OK: {n} s of video in {time.time() - t0:.0f} s", flush=True)
    print("[OK] Timelines in", out_dir)


if __name__ == "__main__":
    main()