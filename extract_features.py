"""
Extraction des features visuelles des images de scènes (sortie de extract_frames.py).

Trois familles de features, une par fichier .npz (par défaut on calcule les trois) :
  clip    encodeur d'images d'un modèle image-texte (open_clip). Les vecteurs sont dans le même
          espace que les textes : on pourra comparer une scène directement à une étiquette écrite
          (« a TV studio set »...). Normalisés (norme 1).
  resnet  ResNet-50 entraîné sur ImageNet (torchvision), vecteur de 2048 avant la dernière couche.
  basic   features « faites main », sans réseau de neurones (75 valeurs, noms dans meta) :
            couleur    histogrammes teinte / saturation / luminosité, moyennes RGB, colorfulness,
                       part de pixels gris, sombres, très clairs
            texture    force et densité des contours, orientation des contours, netteté,
                       contraste, entropie
            disposition  luminosité et densité de contours sur une grille 3x3
            cadre      part de lignes / colonnes noires (bandes noires, letterbox)
          Faciles à interpréter : un générique = fond sombre + contours horizontaux au centre, etc.

Modèles open_clip conseillés (--clip-model / --clip-pretrained) :
  ViT-B-16 / laion2b_s34b_b88k              défaut : 512 dims, rapide, bon compromis
  ViT-L-14 / laion2b_s32b_b82k              768 dims, meilleur, ~4x plus lent
  xlm-roberta-base-ViT-B-32 / laion5b_s13b_b90k   multilingue : étiquettes écrites en français

Sorties : <out-dir>/clip_<modèle>.npz, resnet_resnet50.npz, basic.npz
(lire avec load_features())
  scene_uids  (S,)       identifiant de chaque scène
  frames      (S, F, D)  un vecteur par image (float16) ; F = images par scène (10)
  mask        (S, F)     True si l'image existe et a pu être lue
  t_s         (S, F)     instant de l'image dans la vidéo (s)
  scene_mean  (S, D)     moyenne des images valides de la scène (float32) : entrée directe
                         d'un classifieur simple (régression logistique...)
  meta        JSON       backbone, modèle, poids, dimension, normalisation, noms des features (basic)

ResNet et basic ne sont PAS normalisés : passer par un StandardScaler avant un classifieur.

Exemples :
  python extract_features.py --limit 20                      # test rapide de tout sur 20 scènes
  python extract_features.py --frames-dir preprocessed/frames
  python extract_features.py --backbone basic resnet         # seulement deux des trois
  python extract_features.py --backbone clip --clip-model ViT-L-14 --clip-pretrained laion2b_s32b_b82k
  python extract_features.py --pad-square                    # CLIP / ResNet : garde toute l'image

Installation : pip install -U torch torchvision open_clip_torch pandas pillow
(basic n'a besoin que de numpy, pillow et torch)
"""
import argparse
import contextlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

BACKBONES = ["clip", "resnet", "basic"]


# --- Features « basic » (sans réseau) ------------------------------------------------
BASIC_SIZE = (160, 120)   # toutes les images ramenées à la même taille : features comparables
GRID = 3


def _basic_names() -> list[str]:
    names = [f"hue_{i:02d}" for i in range(16)]                     # teinte, pondérée par la saturation
    names += [f"sat_{i}" for i in range(8)] + [f"val_{i}" for i in range(8)]
    names += ["r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std",
              "colorfulness", "grey_frac", "dark_frac", "bright_frac"]
    names += ["edge_mean", "edge_density"] + [f"edge_orient_{i}" for i in range(8)]
    names += ["sharpness", "contrast", "entropy"]
    names += [f"grid_lum_{r}{c}" for r in range(GRID) for c in range(GRID)]
    names += [f"grid_edge_{r}{c}" for r in range(GRID) for c in range(GRID)]
    names += ["black_rows", "black_cols"]
    return names


BASIC_NAMES = _basic_names()


def basic_features(img: Image.Image) -> torch.Tensor:
    """75 features de couleur, texture, disposition et cadre (ordre : BASIC_NAMES)."""
    img = img.resize(BASIC_SIZE, Image.BILINEAR)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    n = gray.size
    out = []

    # Couleur
    hue = np.histogram(h, bins=16, range=(0, 1), weights=s)[0]     # les pixels gris ne comptent pas
    out += list(hue / (hue.sum() + 1e-6))
    out += list(np.histogram(s, bins=8, range=(0, 1))[0] / n)
    out += list(np.histogram(v, bins=8, range=(0, 1))[0] / n)
    out += [r.mean(), g.mean(), b.mean(), r.std(), g.std(), b.std()]
    rg, yb = r - g, 0.5 * (r + g) - b                                # Hasler & Süsstrunk (2003)
    out.append(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
    out += [(s < 0.1).mean(), (v < 0.1).mean(), (v > 0.9).mean()]

    # Texture : gradients par différences centrées
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.hypot(gx, gy)
    edges = mag > 0.1
    out += [mag.mean(), edges.mean()]
    angle = np.mod(np.arctan2(gy, gx), np.pi)                         # orientation sans le sens
    orient = np.histogram(angle, bins=8, range=(0, np.pi), weights=mag)[0]
    out += list(orient / (orient.sum() + 1e-6))
    lap = 4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
    p = np.histogram(gray, bins=32, range=(0, 1))[0] / n
    out += [lap.var(), gray.std(), -(p[p > 0] * np.log2(p[p > 0])).sum()]

    # Disposition : grille 3x3
    H, W = gray.shape
    cells = [(slice(i * H // GRID, (i + 1) * H // GRID), slice(j * W // GRID, (j + 1) * W // GRID))
             for i in range(GRID) for j in range(GRID)]
    out += [gray[c].mean() for c in cells]
    out += [edges[c].mean() for c in cells]

    # Cadre : lignes / colonnes entièrement noires
    out += [(gray.max(axis=1) < 0.08).mean(), (gray.max(axis=0) < 0.08).mean()]

    return torch.tensor(np.asarray(out, dtype=np.float32))


# --- Images ------------------------------------------------------------------------
def pad_to_square(img: Image.Image) -> Image.Image:
    """Ajoute des bandes noires pour rendre l'image carrée.
    Le prétraitement de CLIP et ResNet recadre au centre : sur une image 4:3, il coupe 12,5 % de chaque
    côté (une personne au bord du cadre peut disparaître). Avec le carré, toute l'image est gardée."""
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


class FrameDataset(Dataset):
    def __init__(self, paths: list[Path], preprocess, pad_square: bool):
        self.paths = paths
        self.preprocess = preprocess
        self.pad_square = pad_square
        self._blank = None   # tenseur de remplacement pour une image illisible

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
            if self.pad_square:
                img = pad_to_square(img)
            return self.preprocess(img), i, True
        except Exception:
            if self._blank is None:
                self._blank = torch.zeros_like(self.preprocess(Image.new("RGB", (224, 224))))
            return self._blank, i, False


# --- Modèles -----------------------------------------------------------------------
def _identity(x):
    return x


def build_model(backbone: str, args, device: torch.device):
    """Renvoie (fonction d'encodage, prétraitement, normaliser ?, métadonnées)."""
    if backbone == "clip":
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms(args.clip_model, pretrained=args.clip_pretrained)
        model.eval().to(device)
        meta = {"backbone": "clip", "model": args.clip_model, "pretrained": args.clip_pretrained,
                "l2_normalized": True}
        return model.encode_image, preprocess, True, meta

    if backbone == "resnet":
        from torchvision.models import ResNet50_Weights, resnet50
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        model.fc = torch.nn.Identity()       # on garde le vecteur de 2048 avant la classification
        model.eval().to(device)
        meta = {"backbone": "resnet", "model": "resnet50", "pretrained": "IMAGENET1K_V2", "l2_normalized": False}
        return model, weights.transforms(), False, meta

    meta = {"backbone": "basic", "model": "handcrafted", "pretrained": None, "l2_normalized": False,
            "image_size": list(BASIC_SIZE), "feature_names": BASIC_NAMES}
    return _identity, basic_features, False, meta


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Pas de GPU Apple (MPS) par défaut : selon les versions de macOS et de PyTorch, certaines opérations
    # (couches linéaires sur des tenseurs non contigus, utilisées par CLIP) font planter Python
    # sans message Python (« NSInvalidArgumentException ... arrayViewWithShape:strides: »).
    # Pour l'essayer quand même : --device mps
    return torch.device("cpu")


def out_path(backbone: str, args) -> Path:
    if backbone == "clip":
        return args.out_dir / f"clip_{re.sub(r'[^A-Za-z0-9._-]', '_', args.clip_model)}.npz"
    if backbone == "resnet":
        return args.out_dir / "resnet_resnet50.npz"
    return args.out_dir / "basic.npz"


# --- Chargement (pour les scripts suivants) -------------------------------------
def load_features(path: Path) -> dict:
    """Charge un .npz écrit par ce script. Renvoie un dict avec les tableaux et meta (dict)."""
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    out["meta"] = json.loads(str(out["meta"]))
    return out


# --- Extraction ---------------------------------------------------------------------
def extract(backbone: str, args, index: pd.DataFrame, scenes: np.ndarray, n_frames: int) -> None:
    out = out_path(backbone, args)
    if out.exists() and not args.overwrite:
        print(f"[{backbone}] {out} existe déjà (--overwrite pour recalculer).")
        return

    # basic tourne sur le processeur (numpy) : pas besoin de GPU
    device = pick_device(args.device) if backbone != "basic" else torch.device("cpu")
    encode, preprocess, normalize, meta = build_model(backbone, args, device)
    print(f"[{backbone}] {meta['model']} ({meta['pretrained']}) sur {device}")

    paths = [args.frames_dir / p for p in index["frame_path"]]
    pad = args.pad_square and backbone != "basic"   # des bandes noires fausseraient les features basic
    loader = DataLoader(FrameDataset(paths, preprocess, pad), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    # Demi-précision sur GPU NVIDIA : ~2x plus rapide, sans effet notable sur les vecteurs
    amp = torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else contextlib.nullcontext()

    feats, valid = None, np.zeros(len(index), dtype=bool)
    done = 0
    with torch.inference_mode():
        for x, idx, ok in loader:
            with amp:
                f = encode(x.to(device, non_blocking=True))
            f = f.float()
            if normalize:
                f = F.normalize(f, dim=-1)
            if feats is None:
                feats = np.zeros((len(index), f.shape[1]), dtype=np.float32)
            feats[idx.numpy()] = f.cpu().numpy()
            valid[idx.numpy()] = ok.numpy()
            done += len(idx)
            if done % (args.batch_size * 20) < args.batch_size or done == len(index):
                print(f"  {done}/{len(index)} images")

    del encode
    if device.type == "cuda":
        torch.cuda.empty_cache()

    n_bad = int((~valid).sum())
    if n_bad:
        print(f"[ATTENTION] {n_bad} images illisibles ou absentes, marquées False dans mask.")

    # Mise en forme par scène : (S, F, D)
    dim = feats.shape[1]
    s_of = {uid: s for s, uid in enumerate(scenes)}
    s_idx = index["scene_uid"].map(s_of).to_numpy()
    f_idx = index["frame_idx"].to_numpy()
    frames = np.zeros((len(scenes), n_frames, dim), dtype=np.float32)
    mask = np.zeros((len(scenes), n_frames), dtype=bool)
    t_s = np.full((len(scenes), n_frames), np.nan, dtype=np.float32)
    frames[s_idx, f_idx] = feats
    mask[s_idx, f_idx] = valid
    t_s[s_idx, f_idx] = index["t_s"].to_numpy()

    # On retire les scènes sans aucune image valide
    keep = mask.any(axis=1)
    if not keep.all():
        print(f"[ATTENTION] {int((~keep).sum())} scènes sans image valide, retirées.")
    kept, frames, mask, t_s = scenes[keep], frames[keep], mask[keep], t_s[keep]

    # Moyenne des images valides de chaque scène
    w = mask[..., None].astype(np.float32)
    scene_mean = (frames * w).sum(axis=1) / w.sum(axis=1)
    if normalize:
        scene_mean /= np.linalg.norm(scene_mean, axis=1, keepdims=True)

    meta.update({"dim": dim, "n_frames": n_frames, "pad_square": pad, "frames_dir": str(args.frames_dir)})
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, scene_uids=np.array(kept, dtype=str), frames=frames.astype(np.float16),
             mask=mask, t_s=t_s, scene_mean=scene_mean.astype(np.float32), meta=np.array(json.dumps(meta)))
    print(f"[{backbone}] OK : {len(kept)} scènes x {n_frames} images, dimension {dim} -> {out}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", type=Path, default=Path("processed/frames"),
                    help="Dossier écrit par extract_frames.py (contient frames_index.csv)")
    ap.add_argument("--out-dir", type=Path, default=Path("processed/features"))
    ap.add_argument("--backbone", nargs="+", choices=BACKBONES, default=BACKBONES,
                    help="Features à calculer (défaut : toutes ; celles déjà calculées sont sautées)")
    ap.add_argument("--clip-model", default="ViT-B-16", help="Nom du modèle open_clip")
    ap.add_argument("--clip-pretrained", default="laion2b_s34b_b88k", help="Poids open_clip")
    ap.add_argument("--pad-square", action="store_true",
                    help="CLIP / ResNet : bandes noires pour garder toute l'image au lieu de recadrer au centre")
    ap.add_argument("--batch-size", type=int, default=64)
    # Sur Mac, des processus de lecture en parallèle + le GPU Apple (MPS) font planter Python
    # (« NSException », « leaked semaphore objects ») : 0 par défaut, les images sont lues dans le processus principal.
    ap.add_argument("--workers", type=int, default=0 if sys.platform in ("darwin", "win32") else 4,
                    help="Processus de lecture des images (0 par défaut sur Mac et Windows)")
    ap.add_argument("--device", default="auto", help="auto (GPU NVIDIA sinon CPU), cuda, mps ou cpu")
    ap.add_argument("--limit", type=int, default=None, help="Ne traite que les N premières scènes (pour tester)")
    ap.add_argument("--overwrite", action="store_true", help="Recalcule même si le fichier de sortie existe")
    args = ap.parse_args()

    # Index des images : une ligne par image (scene_uid, frame_idx, t_s, frame_path relatif à frames-dir)
    index = pd.read_csv(args.frames_dir / "frames_index.csv")
    scenes = pd.unique(index["scene_uid"])
    if args.limit:
        scenes = scenes[: args.limit]
        index = index[index["scene_uid"].isin(scenes)]
    index = index.reset_index(drop=True)
    n_frames = int(index["frame_idx"].max()) + 1
    print(f"[INFO] {len(index)} images, {len(scenes)} scènes, {n_frames} images max par scène.\n")

    for backbone in dict.fromkeys(args.backbone):     # dans l'ordre demandé, sans doublon
        extract(backbone, args, index, np.asarray(scenes), n_frames)


if __name__ == "__main__":
    main()
