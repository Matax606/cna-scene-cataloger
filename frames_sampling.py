"""
Comment choisir les k images d'une scène ? Comparaison de plusieurs façons de les prendre.

Même protocole que frames_vs_accuracy.py (même modèle, mêmes plis groupés par vidéo, mAP), mais pour
chaque k = 1 à 10 on compare des façons différentes de choisir les k images parmi les 10 extraites :

  regular   réparties régulièrement sur toute la scène (centres de k intervalles égaux)
  random    k images au hasard, tirées indépendamment pour chaque scène (moyenne de --repeats tirages ;
            chaque tirage est un point gris)
  start     les k premières images : comme si on ne regardait que le début de la scène
  middle    k images consécutives au milieu de la scène
  diverse   les k images les plus différentes entre elles, choisies d'après leurs features : on part
            de l'image la plus proche de la moyenne de la scène, puis on ajoute à chaque fois l'image
            la plus éloignée de celles déjà prises (« farthest point sampling »). S'adapte à chaque
            scène : si une scène contient deux plans, il prend des images des deux.

Ce que la figure permet de dire :
  - start / middle (images consécutives, très semblables) contre regular : est-ce la couverture de la
    scène qui compte, plus que le nombre d'images ?
  - diverse contre regular : choisir les images selon leur contenu aide-t-il quand on en garde peu ?
  - à k = 10 toutes les méthodes prennent les mêmes images : les courbes se rejoignent.

Sorties (--out-dir, défaut results/, ou results_visible/ avec --visible-only) :
  frames_sampling.png / .csv / _caption.txt

Exemples :
  python frames_sampling.py
  python frames_sampling.py --strategies regular start diverse --repeats 0
  python frames_sampling.py --visible-only

À mettre dans le même dossier que train_classifiers.py et frames_vs_accuracy.py.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # pas de fenêtre (évite les plantages sur Mac)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from frames_vs_accuracy import cross_val, regular_indices
from train_classifiers import (CLASSIFIERS, load_labels, load_npz, merge_synonym_labels, video_groups,
                               visible_tags)

STRATEGIES = ["regular", "random", "start", "middle", "diverse"]
# Palette Okabe-Ito (sûre pour les daltoniens), + style de trait différent pour chaque méthode
STYLE = {
    "regular": ("evenly spread", "#0072B2", "-", 2.0),
    "random": ("random (dots: single draws)", "#7f7f7f", "-", 1.2),
    "start": ("first k", "#E69F00", "--", 1.2),
    "middle": ("consecutive, middle", "#009E73", "-.", 1.2),
    "diverse": ("most different", "#CC79A7", ":", 1.6),
}


# --- Choix des images : renvoie un masque (scènes, images) des images retenues ---------
def select(strategy: str, k: int, frames: np.ndarray, mask: np.ndarray, rng) -> np.ndarray:
    S, n = mask.shape
    sel = np.zeros((S, n), dtype=bool)
    if strategy == "regular":
        sel[:, regular_indices(k, n)] = True
    elif strategy == "start":
        sel[:, :k] = True
    elif strategy == "middle":
        a = (n - k) // 2
        sel[:, a:a + k] = True
    elif strategy == "random":
        for s in range(S):
            valid = np.flatnonzero(mask[s])
            sel[s, rng.choice(valid, size=min(k, len(valid)), replace=False)] = True
        return sel
    elif strategy == "diverse":
        for s in range(S):
            valid = np.flatnonzero(mask[s])
            V = frames[s, valid].astype(np.float32)
            chosen = [int(np.argmin(((V - V.mean(axis=0)) ** 2).sum(axis=1)))]   # la plus « typique »
            dist = ((V - V[chosen[0]]) ** 2).sum(axis=1)
            while len(chosen) < min(k, len(valid)):
                nxt = int(np.argmax(dist))                                       # la plus éloignée
                chosen.append(nxt)
                dist = np.minimum(dist, ((V - V[nxt]) ** 2).sum(axis=1))
            sel[s, valid[chosen]] = True
        return sel
    else:
        raise ValueError(strategy)
    sel &= mask
    empty = ~sel.any(axis=1)
    sel[empty] = mask[empty]      # aucune image valide parmi celles choisies : toutes les valides
    return sel


def vectors(frames: np.ndarray, sel: np.ndarray, l2: bool) -> np.ndarray:
    w = sel[..., None].astype(np.float32)
    X = (frames.astype(np.float32) * w).sum(axis=1) / w.sum(axis=1)
    if l2:
        X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X.astype(np.float64)


# --- Figure ---------------------------------------------------------------------------
def plot(curves: pd.DataFrame, draws: pd.DataFrame, prior: float, title: str, path: Path, width: float) -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(width, width * 0.75))
    if len(draws):
        jit = np.random.default_rng(0).uniform(-0.12, 0.12, len(draws))
        ax.scatter(draws["k"] + jit, draws["mAP"], s=5, color=STYLE["random"][1], alpha=0.35, lw=0, zorder=2)
    names = list(dict.fromkeys(curves["strategy"]))
    for st in names:
        c = curves[curves["strategy"] == st].sort_values("k")
        label, color, ls, lw = STYLE[st]
        ax.plot(c["k"], c["mAP"], color=color, ls=ls, lw=lw, marker="o", ms=3 if lw < 2 else 3.5,
                zorder=4 if st == "regular" else 3, label=label)
    ax.axhline(prior, color="#8c8c8c", lw=0.8, ls=":", zorder=1, label="label frequency (no image)")

    kmax = int(curves["k"].max())
    ymin = min(prior, curves["mAP"].min(), draws["mAP"].min() if len(draws) else np.inf)
    ymax = max(curves["mAP"].max(), draws["mAP"].max() if len(draws) else -np.inf)
    span = ymax - ymin
    # Les courbes se rejoignent à k = kmax : une légende (coin vide en bas à droite) plutôt que des
    # étiquettes en bout de courbe, qui se superposeraient
    ax.legend(loc="lower right", frameon=False, fontsize=7, handlelength=2.4, borderaxespad=0.2,
              labelspacing=0.3, bbox_to_anchor=(1.0, 0.06))
    ax.set_xticks(range(1, kmax + 1))
    ax.set_xlim(0.6, kmax + 0.4)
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
    ap.add_argument("--summary", type=Path, default=None)
    ap.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=STRATEGIES)
    ap.add_argument("--labels", type=Path, default=Path("processed/scene_labels.csv"))
    ap.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    ap.add_argument("--min-videos", type=int, default=4)
    ap.add_argument("--visible-only", action="store_true")
    ap.add_argument("--merge-threshold", type=float, default=0.7)
    ap.add_argument("--min-scenes", type=int, default=15, help="Nombre minimum de scènes par étiquette")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5, help="Tirages pour random (0 : random non calculé)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=float, default=3.5)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    base = Path("results_visible" if args.visible_only else "results")
    args.summary = args.summary or base / "metrics_summary.csv"
    args.out_dir = args.out_dir or base
    strategies = [s for s in args.strategies if not (s == "random" and args.repeats == 0)]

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
    folds = list(GroupKFold(n_splits=args.folds).split(frames, Y, groups))
    n_groups = len(np.unique(groups))
    print(f"[INFO] {len(uids)} scènes, {n_groups} groupes de vidéos, {n} images par scène, "
          f"méthodes : {', '.join(strategies)}")

    rng = np.random.default_rng(args.seed)
    rows = []
    for k in range(1, n + 1):
        line = []
        for st in strategies:
            reps = args.repeats if (st == "random" and k < n) else 1
            for r in range(reps):
                m = cross_val(args.classifier, vectors(frames, select(st, k, frames, mask, rng), l2),
                              Y, folds, tags, args.seed)
                rows.append({"k": k, "strategy": st, "draw": r, "mAP": m["mAP"],
                             "mAP_visibles": m["mAP_visibles"]})
            line.append(f"{st} {np.mean([x['mAP'] for x in rows if x['k'] == k and x['strategy'] == st]):.3f}")
        print(f"  k={k:>2}  " + "  ".join(line))
    df = pd.DataFrame(rows)
    curves = df.groupby(["strategy", "k"], sort=False, as_index=False)[["mAP", "mAP_visibles"]].mean()
    draws = df[(df["strategy"] == "random") & (df["k"] < n)]
    prior = cross_val("prior", vectors(frames, mask, l2), Y, folds, tags, args.seed)["mAP"]

    kt = min(3, n - 1) if n > 1 else 1
    at = curves[curves["k"] == kt].set_index("strategy")["mAP"]
    title = f"Best with {kt} frames: {STYLE[at.idxmax()][0]} ({at.max():.2f})"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(args.out_dir / "frames_sampling.csv", index=False)
    plot(curves, draws, prior, title, args.out_dir / "frames_sampling.png", args.width)
    caption = (
        f"Mean average precision of {args.features} features + {args.classifier} for different ways of choosing k "
        f"of the {n} frames extracted per scene: evenly spread over the scene; first k; k consecutive frames in "
        f"the middle; the k most different frames in feature space (farthest-point sampling from the most typical "
        f"frame)"
        + (f"; k random frames per scene (line: mean of {args.repeats} draws, grey dots: each draw)" if "random" in strategies else "")
        + f". The chosen frames are averaged into one vector per scene. Each point is one {args.folds}-fold "
        f"cross-validation grouped by video (duplicate tapes kept together; {len(uids)} scenes, {n_groups} video "
        f"groups, {len(tags)} {'visible ' if args.visible_only else ''}labels; same folds for every point). "
        f"At k = {n} all methods use the same frames. Dotted line: predicting each label's frequency without "
        f"looking at the image (mAP {prior:.2f})."
    )
    (args.out_dir / "frames_sampling_caption.txt").write_text(caption + "\n", encoding="utf-8")
    print(f"\n{caption}\n\n[OK] -> {args.out_dir / 'frames_sampling.png'}, frames_sampling.csv, frames_sampling_caption.txt")


if __name__ == "__main__":
    main()
