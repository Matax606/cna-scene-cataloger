"""
Effet du nombre d'images par scène sur la qualité du meilleur modèle.

Pour k = 1 à 10, chaque scène est représentée par la moyenne de k de ses 10 images (au lieu des 10),
puis on refait exactement la même validation croisée que train_classifiers.py (plis groupés par
vidéo, doubles regroupés, mêmes plis pour tous les k). Métrique : mAP (la « précision » d'un
problème multi-étiquettes), aussi séparée en étiquettes visibles / non visibles.

Deux façons de choisir les k images :
  régulières  k images réparties sur toute la scène (comme si extract_frames.py avait été lancé
              avec --n-frames k) : k=1 -> l'image du milieu, k=3 -> images 1, 5, 8...
  au hasard   --repeats tirages de k positions au hasard parmi les 10 (points gris sur la figure) :
              montre combien le résultat dépend des images choisies.

Le modèle par défaut est le meilleur de results/metrics_summary.csv (hors prior).

--visible-only : seulement les étiquettes visibles à l'image (comme train_classifiers.py
--visible-only) ; le meilleur modèle est alors lu dans results_visible/metrics_summary.csv.

Sorties (--out-dir, défaut results/, ou results_visible/ avec --visible-only) :
  frames_vs_map.png          la figure
  frames_vs_map.csv          tous les chiffres
  frames_vs_map_caption.txt  la légende à mettre sous la figure dans le rapport

Exemples :
  python frames_vs_accuracy.py
  python frames_vs_accuracy.py --visible-only
  python frames_vs_accuracy.py --features clip_ViT-B-16 --classifier logreg --repeats 10
  python frames_vs_accuracy.py --repeats 0          # seulement les images régulières (plus rapide)

À mettre dans le même dossier que train_classifiers.py, tags.py et clean_descriptions.py.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # pas de fenêtre : évite les plantages de l'interface graphique sur Mac
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from train_classifiers import (CLASSIFIERS, evaluate, fit_predict, load_labels, load_npz,
                               merge_synonym_labels, video_groups, visible_tags)

# Couleurs : série principale saturée, sous-ensembles plus clairs ; visible / non visible se
# distinguent aussi par le style de trait (lisible en noir et blanc et pour les daltoniens)
C_ALL, C_VIS, C_NONVIS, C_GREY = "#1b4f8a", "#6f9fd4", "#c98a3e", "#8c8c8c"


def regular_indices(k: int, n: int) -> np.ndarray:
    """k positions réparties sur n images (centres de k intervalles égaux)."""
    return np.floor((np.arange(k) + 0.5) * n / k).astype(int)


def scene_vectors(frames: np.ndarray, mask: np.ndarray, idx: np.ndarray, l2: bool) -> np.ndarray:
    """Moyenne des images idx de chaque scène (seulement les images valides ; si aucune des images
    choisies n'est valide, on prend toutes les images valides de la scène)."""
    m = np.zeros_like(mask)
    m[:, idx] = mask[:, idx]
    empty = ~m.any(axis=1)
    m[empty] = mask[empty]
    w = m[..., None].astype(np.float32)
    X = (frames.astype(np.float32) * w).sum(axis=1) / w.sum(axis=1)
    if l2:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X.astype(np.float64)


def cross_val(clf, X, Y, folds, tags, seed) -> dict:
    P = np.zeros(Y.shape)
    for tr, te in folds:
        P[te] = fit_predict(clf, X[tr], Y[tr], X[te], seed)
    return evaluate(Y, P, tags)[0]


def spread_labels(ys: list[float], min_gap: float) -> list[float]:
    """Écarte verticalement des étiquettes trop proches (ordre conservé), centrées sur leurs courbes."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    out += np.mean(ys) - out.mean()
    return list(out)


def plateau_start(reg: pd.Series, tol: float) -> int:
    """Plus petit k à partir duquel le score reste à moins de `tol` du score avec toutes les images
    (pour ce k et tous les suivants). Vaut le dernier k s'il n'y a pas de plateau avant."""
    final = reg.iloc[-1]
    for k in reg.index:
        if (reg.loc[k:] >= final - tol).all():
            return int(k)
    return int(reg.index[-1])


def plot(df: pd.DataFrame, prior: float, title: str, path: Path, width: float, visible_only: bool = False,
         kp: int | None = None) -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400,
        "savefig.bbox": "tight", "pdf.fonttype": 42,
    })
    # Les étiquettes à droite des courbes ajoutent ~0,8 pouce : le fichier final fait environ `width` de large
    fig, ax = plt.subplots(figsize=(width - 0.8, (width - 0.8) * 0.78))
    reg = df[df["sampling"] == "regular"].sort_values("k")
    rnd = df[df["sampling"] == "random"]

    # Tirages au hasard : points gris, légèrement décalés en x pour ne pas se superposer
    if len(rnd):
        jit = np.random.default_rng(0).uniform(-0.12, 0.12, len(rnd))
        ax.scatter(rnd["k"] + jit, rnd["mAP"], s=6, color=C_GREY, alpha=0.45, lw=0, zorder=2)

    series = [("mAP_non_visibles", "non-visible labels", C_NONVIS, "--", 1.2),
              ("mAP_visibles", "visible labels", C_VIS, "-", 1.2),
              ("mAP", "all labels", C_ALL, "-", 2.0)]
    if visible_only:   # une seule courbe : toutes les étiquettes sont visibles
        series = [("mAP", "visible labels", C_ALL, "-", 2.0)]
    for col, _, color, ls, lw in series:
        ax.plot(reg["k"], reg[col], ls=ls, lw=lw, color=color, marker="o", ms=3 if lw < 2 else 4, zorder=3)
    ax.axhline(prior, color=C_GREY, lw=0.8, ls=":", zorder=1)

    # Étiquettes directes à droite de chaque courbe (plutôt qu'une légende)
    cols = [c for c, *_ in series]
    ymin = min(prior, reg[cols].min().min(), rnd["mAP"].min() if len(rnd) else np.inf)
    ymax = max(reg[cols].max().max(), rnd["mAP"].max() if len(rnd) else -np.inf)
    span = ymax - ymin
    last = reg.iloc[-1]
    ys = spread_labels([last[c] for c, *_ in series], min_gap=0.075 * span)
    for (col, name, color, *_), y in zip(series, ys):
        ax.text(last["k"] + 0.35, y, name, color=color, va="center", fontsize=8)
    ax.text(last["k"] + 0.35, prior, "label frequency\n(no image)", color=C_GREY, va="center", fontsize=7,
            linespacing=0.95)
    kmax = int(reg["k"].max())
    if kp is not None and kp < kmax:
        # Plateau : bande grise à partir de kp, ligne verticale, gain avant / après en annotation
        m = reg.set_index("k")["mAP"]
        ax.axvspan(kp, kmax + 0.4, color="#ececec", zorder=0, lw=0)
        ax.axvline(kp, color=C_GREY, lw=0.8, ls="--", zorder=1)
        ax.text(kp + 0.15, prior + 0.06 * span,
                f"plateau: {m.loc[kmax] - m.loc[kp]:+.3f}\nfrom {kp} to {kmax} frames",
                ha="left", va="bottom", fontsize=7, color="#555555", linespacing=1.0)
        ax.text(kp - 0.15, prior + 0.06 * span, f"rise: {m.loc[kp] - m.loc[1]:+.3f}\nfrom 1 to {kp}",
                ha="right", va="bottom", fontsize=7, color="#555555", linespacing=1.0)
    if len(rnd):
        # en haut à gauche du cadre si les courbes partent bas, sinon en bas à gauche : zones vides
        ax.text(0.02, 0.98, "grey dots: random frame choices", transform=ax.transAxes, ha="left", va="top",
                fontsize=7, color=C_GREY) if reg["mAP"].iloc[0] < ymin + 0.6 * span else \
            ax.text(0.02, 0.30, "grey dots: random frame choices", transform=ax.transAxes, ha="left",
                    va="bottom", fontsize=7, color=C_GREY)

    ax.set_xticks(range(1, int(reg["k"].max()) + 1))
    ax.set_xlim(0.6, reg["k"].max() + 0.4)
    ax.set_ylim(ymin - 0.06 * span, ymax + 0.06 * span)
    ax.set_xlabel("Frames averaged per scene")
    ax.set_ylabel("Mean average precision (mAP)")
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", type=Path, default=Path("processed/features"))
    ap.add_argument("--features", default=None, help="Nom du fichier de features sans .npz (défaut : le meilleur)")
    ap.add_argument("--classifier", choices=CLASSIFIERS, default=None, help="Défaut : le meilleur")
    ap.add_argument("--summary", type=Path, default=None,
                    help="Défaut : results/metrics_summary.csv (results_visible/ avec --visible-only)")
    ap.add_argument("--visible-only", action="store_true",
                    help="Seulement les étiquettes visibles à l'image (retire NOT_VISIBLE)")
    ap.add_argument("--merge-threshold", type=float, default=0.7,
                    help="Fusion des étiquettes synonymes par Jaccard, comme train_classifiers.py")
    ap.add_argument("--min-scenes", type=int, default=15, help="Nombre minimum de scènes par étiquette")
    ap.add_argument("--labels", type=Path, default=Path("processed/scene_labels.csv"))
    ap.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    ap.add_argument("--min-videos", type=int, default=4)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5, help="Tirages au hasard par k (0 : aucun)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=float, default=3.5, help="Largeur de la figure en pouces (3.5 = une colonne)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Défaut : results/, ou results_visible/ avec --visible-only")
    args = ap.parse_args()
    base = Path("results_visible" if args.visible_only else "results")
    args.summary = args.summary or base / "metrics_summary.csv"
    args.out_dir = args.out_dir or base

    # Meilleur modèle d'après train_classifiers.py
    if args.features is None or args.classifier is None:
        if not args.summary.exists():
            sys.exit(f"[ERREUR] {args.summary} absent : lancer train_classifiers.py ou passer --features et --classifier.")
        s = pd.read_csv(args.summary)
        s = s[s["classifier"] != "prior"]
        if args.features:
            s = s[s["features"] == args.features]
        if args.classifier:
            s = s[s["classifier"] == args.classifier]
        best = s.sort_values("mAP", ascending=False).iloc[0]
        args.features = args.features or best["features"]
        args.classifier = args.classifier or best["classifier"]
    print(f"[INFO] Modèle : {args.features} + {args.classifier}")

    labels, tags = load_labels(args)
    if args.visible_only:
        tags = visible_tags(tags)
    labels, tags = merge_synonym_labels(labels, tags, args.merge_threshold)
    if "fichier" not in labels:
        man = pd.read_csv(args.manifest, encoding="utf-8-sig", usecols=["scene_uid", "fichier"])
        labels = labels.merge(man, on="scene_uid", how="left")
    labels = labels.drop_duplicates("scene_uid").set_index("scene_uid")

    F = load_npz(args.features_dir / f"{args.features}.npz")
    inside = np.isin(F["scene_uids"], labels.index)
    uids, frames, mask = F["scene_uids"][inside], F["frames"][inside], F["mask"][inside]
    l2 = bool(F["meta"].get("l2_normalized", False))
    n = frames.shape[1]
    Y = labels.loc[uids, tags].to_numpy().astype(int)
    groups = video_groups(labels.loc[uids, "fichier"])
    folds = list(GroupKFold(n_splits=args.folds).split(frames, Y, groups))   # mêmes plis pour tous les k
    n_groups = len(np.unique(groups))
    print(f"[INFO] {len(uids)} scènes, {n_groups} groupes de vidéos, {args.folds} plis, {n} images par scène")

    rows = []
    rng = np.random.default_rng(args.seed)
    for k in range(1, n + 1):
        idx = regular_indices(k, n)
        m = cross_val(args.classifier, scene_vectors(frames, mask, idx, l2), Y, folds, tags, args.seed)
        rows.append({"k": k, "sampling": "regular", "draw": 0, "frames": " ".join(map(str, idx)), **m})
        print(f"  k={k:>2}  régulières {idx.tolist()}  mAP {m['mAP']:.3f}")
        if k < n:   # avec k = n, il n'y a qu'un choix possible
            for r in range(args.repeats):
                idx = np.sort(rng.choice(n, size=k, replace=False))
                m = cross_val(args.classifier, scene_vectors(frames, mask, idx, l2), Y, folds, tags, args.seed)
                rows.append({"k": k, "sampling": "random", "draw": r + 1, "frames": " ".join(map(str, idx)), **m})
    df = pd.DataFrame(rows)

    prior = cross_val("prior", scene_vectors(frames, mask, np.arange(n), l2), Y, folds, tags, args.seed)["mAP"]

    reg = df[df["sampling"] == "regular"].set_index("k")["mAP"]
    first, final = reg.iloc[0], reg.iloc[-1]
    title = f"mAP: {first:.2f} with 1 frame, {final:.2f} with {n}"
    gain = final - first
    k95 = int(reg.index[(reg - first) >= 0.95 * gain][0]) if gain > 0 else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(args.out_dir / "frames_vs_map.csv", index=False)
    plot(df, prior, title, args.out_dir / "frames_vs_map.png", args.width, args.visible_only)

    which = ("visible labels only (labels that depend on sound, format or identity removed)"
             if args.visible_only else "labels")
    split = ("" if args.visible_only else
             " Visible / non-visible labels: see NOT_VISIBLE in train_classifiers.py.")
    caption = (
        f"Mean average precision of {args.features} features + {args.classifier} as a function of the number of "
        f"frames averaged per scene. Lines: frames spread evenly over the scene; grey dots: "
        f"{args.repeats} random draws of frame positions per k. Each point is one {args.folds}-fold cross-validation "
        f"grouped by video (duplicate tapes kept together; {len(uids)} scenes, {n_groups} video groups, "
        f"{len(tags)} {which}; same folds for every k). Dotted line: predicting each label's frequency, without "
        f"looking at the image (mAP {prior:.2f}).{split}"
        + (f" 95 % of the gain from 1 to {n} frames is reached with {k95} frames." if k95 else "")
    )
    (args.out_dir / "frames_vs_map_caption.txt").write_text(caption + "\n", encoding="utf-8")
    print(f"\n{caption}\n\n[OK] -> {args.out_dir / 'frames_vs_map.png'}, frames_vs_map.csv, frames_vs_map_caption.txt")


if __name__ == "__main__":
    main()
