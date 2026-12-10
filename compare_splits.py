"""
Comparaison de deux façons de séparer les scènes en entraînement / test.

  video         (comme train_classifiers.py) toutes les scènes d'une vidéo vont du même côté,
                et les vidéos en double (DUPLICATE_GROUPS) sont regroupées.
  scene_dedup   l'unité est la scène : les scènes d'une même vidéo peuvent aller de chaque côté.
                Seules les vidéos en double restent entières et ensemble (une copie d'une cassette
                ne doit jamais être en test quand l'original est en entraînement) : toutes les scènes
                de 24 et 139, de 96, 142 et 143, etc. forment un seul bloc.
  emission      les scènes d'une même émission restent ensemble : même titre (entre guillemets dans le
                commentaire), ou mêmes métadonnées sans titre, ou scènes consécutives de même description,
                ou vidéos en double. Le reste d'une vidéo (compilation) peut aller de chaque côté.
  kfold         K-fold classique : chaque scène est répartie seule, au hasard, sans aucun regroupement
                (les copies d'une même cassette peuvent être de chaque côté).

Dans les deux cas, les 10 images d'une scène restent ensemble (une scène = une ligne, moyenne de ses
images). Même modèle, mêmes étiquettes, mêmes métriques que train_classifiers.py.

Chaque découpage est répété --repeats fois (répartition au hasard des blocs dans les plis, graine
différente à chaque fois) : on obtient une moyenne ± écart-type, donc une barre d'erreur.
Les plis sont équilibrés en nombre de scènes (on place les plus gros blocs d'abord, chacun dans le pli
le moins rempli). Les chiffres diffèrent donc un peu de train_classifiers.py, qui utilise GroupKFold.

Lecture :
  écart scene_dedup - video petit (de l'ordre de l'écart-type) : les scènes d'une même vidéo ne se
      ressemblent pas assez pour fausser le score ; le découpage par scène est acceptable.
  écart nettement plus grand : le modèle profite de la ressemblance entre scènes d'une même vidéo
      (même cassette, même plateau...) ; le découpage par vidéo mesure mieux le cas réel
      (cataloguer une vidéo jamais vue).

Sorties (--out-dir, défaut results_split/) :
  split_runs.csv       une ligne par (features, classifieur, découpage, répétition)
  split_summary.csv    moyenne et écart-type par (features, classifieur, découpage)
  split_per_label.csv  AP moyenne de chaque étiquette pour chaque découpage (meilleur modèle)

Exemples :
  python compare_splits.py                                   # logreg sur CLIP, ResNet-50 et basic, 3 répétitions
  python compare_splits.py --features clip_ViT-B-16 --classifiers logreg mlp --repeats 5

À mettre dans le même dossier que train_classifiers.py.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from train_classifiers import (CLASSIFIERS, DEFAULT_FEATURES, DUPLICATE_GROUPS, emission_blocks, evaluate, fit_predict, load_labels,
                               load_npz, merge_synonym_labels, video_groups, visible_tags)

SPLITS = ["video", "emission", "scene_dedup", "kfold"]
SHOWN = ["mAP", "mAP_visibles", "mAP_non_visibles", "micro_AP", "F1_macro"]


def block_ids(split: str, uids: np.ndarray, fichiers: pd.Series, manifest: Path) -> np.ndarray:
    """Identifiant du bloc de chaque scène : tout ce qui a le même identifiant va du même côté."""
    if split == "emission":
        return emission_blocks(uids, manifest, verbose=False)
    if split == "kfold":                              # K-fold classique : chaque scène est son propre bloc
        return np.array([f"s{u}" for u in uids])
    vg = video_groups(fichiers)                       # vidéo, ou plus petit numéro de son groupe de doubles
    if split == "video":
        return np.array([f"v{g}" for g in vg])
    dup = {f for g in DUPLICATE_GROUPS for f in g}
    return np.array([f"v{g}" if int(f) in dup else f"s{u}"            # doubles : bloc commun ; sinon la scène seule
                     for u, f, g in zip(uids, fichiers.astype(int), vg)])


def balanced_folds(blocks: np.ndarray, k: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Répartit les blocs dans k plis équilibrés en nombre de scènes, dans un ordre tiré au hasard."""
    rng = np.random.default_rng(seed)
    names, sizes = np.unique(blocks, return_counts=True)
    order = rng.permutation(len(names))                       # hasard pour départager les blocs de même taille
    order = order[np.argsort(-sizes[order], kind="stable")]   # puis les plus gros d'abord
    fold_of, load = {}, np.zeros(k)
    for i in order:
        f = int(np.argmin(load))
        fold_of[names[i]] = f
        load[f] += sizes[i]
    fold = np.array([fold_of[b] for b in blocks])
    return [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(k)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", type=Path, default=Path("processed/features"))
    ap.add_argument("--features", nargs="+", default=None, help="Noms sans .npz (défaut : clip_ViT-B-16 resnet_resnet50 basic)")
    ap.add_argument("--classifiers", nargs="+", choices=CLASSIFIERS, default=["logreg"])
    ap.add_argument("--labels", type=Path, default=Path("processed/scene_labels.csv"))
    ap.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    ap.add_argument("--min-videos", type=int, default=4)
    ap.add_argument("--visible-only", action="store_true")
    ap.add_argument("--merge-threshold", type=float, default=0.7)
    ap.add_argument("--min-scenes", type=int, default=15, help="Nombre minimum de scènes par étiquette")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3, help="Répétitions de chaque découpage (graines 0, 1, ...)")
    ap.add_argument("--out-dir", type=Path, default=Path("results_split"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    labels, tags = load_labels(args)
    if args.visible_only:
        tags = visible_tags(tags)
    labels, tags = merge_synonym_labels(labels, tags, args.merge_threshold)
    if "fichier" not in labels:
        man = pd.read_csv(args.manifest, encoding="utf-8-sig", usecols=["scene_uid", "fichier"])
        labels = labels.merge(man, on="scene_uid", how="left")
    labels = labels.drop_duplicates("scene_uid").set_index("scene_uid")

    feat_files = [args.features_dir / f"{n}.npz" for n in (args.features or DEFAULT_FEATURES)]
    feat_files = [f for f in feat_files if f.exists()]
    if not feat_files:
        sys.exit(f"[ERREUR] Aucun .npz dans {args.features_dir}.")

    rows, per_label = [], {}
    for path in feat_files:
        feat = path.stem
        F = load_npz(path)
        inside = np.isin(F["scene_uids"], labels.index)
        uids, X = F["scene_uids"][inside], F["scene_mean"][inside].astype(np.float64)
        Y = labels.loc[uids, tags].to_numpy().astype(int)
        fich = labels.loc[uids, "fichier"]
        print(f"\n=== {feat} : {len(uids)} scènes ===")
        for split in SPLITS:
            blocks = block_ids(split, uids, fich, args.manifest)
            print(f"  [{split}] {len(np.unique(blocks))} blocs indépendants")
            for clf in args.classifiers:
                t0 = time.time()
                for seed in range(args.repeats):
                    P = np.zeros(Y.shape)
                    for tr, te in balanced_folds(blocks, args.folds, seed):
                        P[te] = fit_predict(clf, X[tr], Y[tr], X[te], seed)
                    m, ap_tags = evaluate(Y, P, tags)
                    rows.append({"features": feat, "classifier": clf, "split": split, "seed": seed, **m})
                    per_label.setdefault((feat, clf, split), []).append(ap_tags)
                runs = [r["mAP"] for r in rows if (r["features"], r["classifier"], r["split"]) == (feat, clf, split)]
                print(f"    {clf:<7} mAP {np.mean(runs):.3f} ± {np.std(runs):.3f}  "
                      f"({args.repeats} répétitions, {time.time() - t0:.0f} s)")

    # Résumés
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows)
    runs.round(4).to_csv(args.out_dir / "split_runs.csv", index=False)
    g = runs.groupby(["features", "classifier", "split"])[SHOWN]
    summary = g.mean().round(4).join(g.std(ddof=0).round(4), rsuffix="_sd").reset_index()
    summary.to_csv(args.out_dir / "split_summary.csv", index=False)

    print("\n=== Écart entre découpages (mAP moyenne sur les répétitions) ===")
    piv = runs.groupby(["features", "classifier", "split"])["mAP"].agg(["mean", "std"]).unstack("split")
    for (feat, clf), r in piv.iterrows():
        print(f"  {feat:<22} {clf:<7} " + "  ".join(f"{s} {r[('mean', s)]:.3f}" for s in SPLITS))
        for s in SPLITS[1:]:
            gap = r[("mean", s)] - r[("mean", "video")]
            noise = max(r[("std", s)], r[("std", "video")])
            verdict = ("proche du bruit : ne gonfle pas vraiment le score" if abs(gap) <= max(2 * noise, 0.02) else
                       "nettement plus haut : le modèle profite de scènes proches de celles vues en entraînement"
                       if gap > 0 else "nettement plus bas (inattendu : à regarder)")
            print(f"      {s:<12} - video : {gap:+.3f} (bruit ~{noise:.3f}) -> {verdict}")

    # AP par étiquette pour le meilleur modèle (découpage par vidéo)
    best = summary[summary["split"] == "video"].sort_values("mAP", ascending=False).iloc[0]
    key = (best["features"], best["classifier"])
    with warnings.catch_warnings():   # étiquette sans aucune scène positive : AP non définie (NaN)
        warnings.simplefilter("ignore", RuntimeWarning)
        table = pd.DataFrame({split: np.nanmean(per_label[(*key, split)], axis=0) for split in SPLITS}, index=tags)
    table["ecart"] = table["scene_dedup"] - table["video"]
    table.index.name = f"etiquette ({key[0]} + {key[1]})"
    table.round(4).sort_values("ecart", ascending=False).to_csv(args.out_dir / "split_per_label.csv", encoding="utf-8-sig")
    print(f"\nÉtiquettes qui gagnent le plus avec le découpage par scène ({key[0]} + {key[1]}) :")
    for t, r in table.sort_values("ecart", ascending=False).head(5).iterrows():
        print(f"    {r['ecart']:+.3f}  {t}")
    print(f"\n[OK] -> {args.out_dir}/ : split_runs.csv, split_summary.csv, split_per_label.csv")


if __name__ == "__main__":
    main()
