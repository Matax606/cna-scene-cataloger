"""
Étape 1 : modèle classique avec des features simples (sans deep learning).

1. Features par image : histogrammes de couleurs HSV, luminosité, contraste, couleur vs noir et blanc,
   densité de contours, netteté. Moyenne par scène + variation visuelle entre les images d'une scène,
   + durée et présence d'audio.
2. Clustering non supervisé (k-means) comparé aux catégories des profs (ARI, NMI), courbe de silhouette,
   projection 2D.
3. Classification dans les catégories fixes (régression logistique, random forest), hyperparamètres
   choisis par validation croisée groupée par vidéo (GroupKFold), test évalué une seule fois.
4. Description par gabarit : « Scène de type <catégorie prédite> ».

Entrées : le manifest + frames_index.csv (créé par extract_frames.py)
Sorties : <out-dir>/ (features, métriques, figures, prédictions)

Exemple :
  python step1_simple_features.py --manifest processed/scenes_manifest.csv --frames-index processed/frames/frames_index.csv
"""
import argparse
import json
import warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (accuracy_score, adjusted_rand_score, classification_report, confusion_matrix,
                             f1_score, normalized_mutual_info_score, silhouette_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

H_BINS, S_BINS, V_BINS = 12, 4, 8
WORK_WIDTH = 160  # on réduit chaque image avant calcul : plus rapide, suffisant pour ces features


# ---------------------------------------------------------------------------
# 1. Features
# ---------------------------------------------------------------------------
def frame_features(img: np.ndarray) -> dict:
    """Features simples d'une image (BGR, comme lue par OpenCV)."""
    h, w = img.shape[:2]
    img = cv2.resize(img, (WORK_WIDTH, max(1, int(h * WORK_WIDTH / w))))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = {}

    # Histogrammes de teinte, saturation, valeur (normalisés : somme = 1)
    for name, ch, bins, rng in (("h", 0, H_BINS, 180), ("s", 1, S_BINS, 256), ("v", 2, V_BINS, 256)):
        hist = cv2.calcHist([hsv], [ch], None, [bins], [0, rng]).ravel()
        hist /= hist.sum() + 1e-8
        for i, val in enumerate(hist):
            f[f"hist_{name}{i:02d}"] = float(val)

    f["brightness"] = float(gray.mean() / 255)                  # luminosité
    f["contrast"] = float(gray.std() / 255)                     # contraste
    f["gray_ratio"] = float((hsv[..., 1] < 25).mean())          # part de pixels sans couleur (noir et blanc)
    b, g, r = [c.astype(float) for c in cv2.split(img)]
    rg, yb = r - g, 0.5 * (r + g) - b                           # « colorfulness » de Hasler & Süsstrunk
    f["colorfulness"] = float((np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)) / 255)
    f["edge_density"] = float((cv2.Canny(gray, 100, 200) > 0).mean())          # quantité de contours / détails
    f["sharpness"] = float(np.log1p(cv2.Laplacian(gray, cv2.CV_64F).var()))    # netteté (flou = faible)
    f["dark_ratio"] = float((gray < 30).mean())                 # part d'image très sombre (espace, fondus)
    return f


def scene_features(paths: list[str]) -> dict | None:
    imgs = [cv2.imread(p) for p in paths]
    imgs = [im for im in imgs if im is not None]
    if not imgs:
        return None
    per_frame = pd.DataFrame([frame_features(im) for im in imgs])
    feats = per_frame.mean().to_dict()  # moyenne sur les images de la scène

    # Variabilité dans la scène (une scène avec plusieurs plans varie beaucoup)
    for col in ("brightness", "colorfulness", "edge_density"):
        feats[f"{col}_std"] = float(per_frame[col].std(ddof=0))
    small = [cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 48)).astype(float) for im in imgs]
    diffs = [np.abs(a - b).mean() / 255 for a, b in zip(small[:-1], small[1:])]
    feats["visual_change"] = float(np.mean(diffs)) if diffs else 0.0      # changement moyen entre images successives
    feats["visual_change_max"] = float(np.max(diffs)) if diffs else 0.0   # plus gros saut (coupe probable)
    return feats


def build_features(manifest: pd.DataFrame, frames_index: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = frames_index.sort_values(["scene_uid", "frame_idx"]).groupby("scene_uid")["frame_path"]
    for k, (uid, paths) in enumerate(groups, 1):
        f = scene_features(list(paths))
        if f is not None:
            f["scene_uid"] = uid
            rows.append(f)
        if k % 200 == 0:
            print(f"  {k}/{groups.ngroups} scènes")
    feats = pd.DataFrame(rows)

    meta = manifest[["scene_uid", "duration_s", "has_audio"]].copy()
    meta["log_duration"] = np.log1p(meta["duration_s"].clip(lower=0))
    meta["has_audio"] = meta["has_audio"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).fillna(0.0)
    return feats.merge(meta[["scene_uid", "log_duration", "has_audio"]], on="scene_uid", how="left")


# ---------------------------------------------------------------------------
# 2. Clustering
# ---------------------------------------------------------------------------
def run_clustering(X: np.ndarray, labels: pd.Series, out_dir: Path, k: int | None, seed: int) -> dict:
    n = len(X)
    k = k or labels.nunique()
    k = max(2, min(k, n - 1))

    # Standardisation + PCA (garde 95 % de la variance) : k-means marche mieux sur moins de dimensions
    Z = StandardScaler().fit_transform(X)
    Z = PCA(n_components=0.95, random_state=seed).fit_transform(Z) if n > 3 else Z

    # Courbe de silhouette pour aider à choisir k
    ks = list(range(2, min(20, n - 1) + 1))
    sil = [silhouette_score(Z, KMeans(kk, n_init=10, random_state=seed).fit_predict(Z)) for kk in ks]
    plt.figure(figsize=(6, 3.5))
    plt.plot(ks, sil, marker="o")
    plt.axvline(k, ls="--", c="gray", label=f"k utilisé = {k}")
    plt.xlabel("k (nombre de clusters)"); plt.ylabel("score de silhouette"); plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / "silhouette.png", dpi=150); plt.close()

    clusters = KMeans(k, n_init=10, random_state=seed).fit_predict(Z)
    metrics = {
        "k": int(k),
        "n_scenes": int(n),
        "n_categories": int(labels.nunique()),
        "ARI": float(adjusted_rand_score(labels, clusters)),
        "NMI": float(normalized_mutual_info_score(labels, clusters)),
        "silhouette": float(silhouette_score(Z, clusters)),
        "best_k_silhouette": int(ks[int(np.argmax(sil))]),
    }

    # Composition de chaque cluster : quelles catégories des profs s'y trouvent ?
    pd.crosstab(pd.Series(clusters, name="cluster"), labels.rename("category")).to_csv(out_dir / "cluster_composition.csv")

    # Projection 2D (t-SNE si assez de scènes, sinon PCA)
    if n > 30:
        P = TSNE(2, perplexity=min(30, n // 4), random_state=seed, init="pca").fit_transform(Z)
        method = "t-SNE"
    else:
        P = PCA(2, random_state=seed).fit_transform(Z)
        method = "PCA"
    cats = labels.astype("category")
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for code, name in enumerate(cats.cat.categories):
        m = (cats.cat.codes == code).to_numpy()
        ax[0].scatter(P[m, 0], P[m, 1], s=12, label=name, color=plt.cm.tab20(code % 20))
    ax[0].set_title(f"{method} — catégories des profs")
    ax[0].legend(fontsize=7, markerscale=1.5, loc="best", ncol=1 if len(cats.cat.categories) < 12 else 2)
    ax[1].scatter(P[:, 0], P[:, 1], s=12, c=clusters, cmap="tab20")
    ax[1].set_title(f"{method} — clusters k-means (k={k})")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.savefig(out_dir / "clusters_2d.png", dpi=150); plt.close()
    return metrics


# ---------------------------------------------------------------------------
# 3. Classification
# ---------------------------------------------------------------------------
def run_classification(X: np.ndarray, data: pd.DataFrame, out_dir: Path, seed: int) -> tuple[dict, pd.DataFrame]:
    trainval = (data["split"] != "test").to_numpy()
    test = ~trainval
    n_groups = data.loc[trainval, "fichier"].nunique()
    if n_groups < 2:
        print("[WARN] Moins de 2 vidéos hors test : impossible de faire une validation croisée groupée. Classification ignorée.")
        return {}, pd.DataFrame()

    y = data["category"].to_numpy()
    groups = data["fichier"].to_numpy()
    cv = GroupKFold(n_splits=min(5, n_groups))

    models = {
        "logreg": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")),
                   {"logisticregression__C": [0.01, 0.1, 1, 10]}),
        "random_forest": (RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=-1),
                          {"n_estimators": [200, 500], "max_depth": [None, 10, 20], "min_samples_leaf": [1, 3]}),
    }

    results, preds = {}, pd.DataFrame({"scene_uid": data["scene_uid"], "split": data["split"], "category": y})
    for name, (model, grid) in models.items():
        search = GridSearchCV(model, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        search.fit(X[trainval], y[trainval], groups=groups[trainval])
        res = {"best_params": search.best_params_,
               "cv_f1_macro_mean": float(search.best_score_),
               "cv_f1_macro_std": float(search.cv_results_["std_test_score"][search.best_index_])}

        # Prédictions « hors pli » sur train+val (chaque scène prédite par un modèle qui n'a pas vu sa vidéo)
        oof = cross_val_predict(search.best_estimator_, X[trainval], y[trainval], groups=groups[trainval], cv=cv)
        res["cv_accuracy"] = float(accuracy_score(y[trainval], oof))
        preds.loc[trainval, f"pred_{name}"] = oof

        # Test : une seule évaluation, avec le modèle réentraîné sur train+val
        if test.any():
            y_hat = search.best_estimator_.fit(X[trainval], y[trainval]).predict(X[test])
            preds.loc[test, f"pred_{name}"] = y_hat
            res["test_accuracy"] = float(accuracy_score(y[test], y_hat))
            res["test_f1_macro"] = float(f1_score(y[test], y_hat, average="macro", zero_division=0))
            res["test_report"] = classification_report(y[test], y_hat, zero_division=0, output_dict=True)
            plot_confusion(y[test], y_hat, out_dir / f"confusion_{name}_test.png", f"{name} — test")
        else:
            plot_confusion(y[trainval], oof, out_dir / f"confusion_{name}_cv.png", f"{name} — validation croisée")
        results[name] = res
        print(f"  {name}: F1 macro CV = {res['cv_f1_macro_mean']:.3f} ± {res['cv_f1_macro_std']:.3f}"
              + (f" | test F1 = {res['test_f1_macro']:.3f}, accuracy = {res['test_accuracy']:.3f}" if test.any() else ""))

    # 4. Description par gabarit, à partir du meilleur modèle en CV
    best = max(results, key=lambda m: results[m]["cv_f1_macro_mean"])
    preds["description_gabarit"] = "Scène de type " + preds[f"pred_{best}"].astype(str)
    results["best_model"] = best
    return results, preds


def plot_confusion(y_true, y_pred, path: Path, title: str) -> None:
    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    size = max(5, 0.45 * len(labels))
    plt.figure(figsize=(size + 2, size))
    plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    plt.xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    plt.yticks(range(len(labels)), labels, fontsize=7)
    plt.xlabel("prédit"); plt.ylabel("vrai"); plt.title(title); plt.colorbar(fraction=0.046)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    ap.add_argument("--frames-index", type=Path, default=Path("processed/frames/frames_index.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("processed/step1"))
    ap.add_argument("--k", type=int, default=None, help="Nombre de clusters (défaut : nombre de catégories)")
    ap.add_argument("--recompute", action="store_true", help="Recalcule les features même si le fichier existe")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(args.manifest, encoding="utf-8-sig")
    frames_index = pd.read_csv(args.frames_index)

    feat_file = args.out_dir / "features_simple.csv"
    if feat_file.exists() and not args.recompute:
        print(f"[INFO] Features déjà calculées, relues depuis {feat_file} (--recompute pour refaire)")
        feats = pd.read_csv(feat_file)
    else:
        print("[INFO] Calcul des features...")
        feats = build_features(manifest, frames_index)
        feats.to_csv(feat_file, index=False)

    data = feats.merge(manifest[["scene_uid", "fichier", "category", "split"]], on="scene_uid", how="inner")
    feature_cols = [c for c in feats.columns if c != "scene_uid"]
    X = data[feature_cols].fillna(0).to_numpy()
    print(f"[INFO] {len(data)} scènes, {data['fichier'].nunique()} vidéos, {data['category'].nunique()} catégories, "
          f"{len(feature_cols)} features | split : {data['split'].value_counts().to_dict()}")

    print("[INFO] Clustering...")
    clu = run_clustering(X, data["category"], args.out_dir, args.k, args.seed)
    print(f"  k={clu['k']} | ARI = {clu['ARI']:.3f} | NMI = {clu['NMI']:.3f} | "
          f"silhouette = {clu['silhouette']:.3f} (meilleur k selon silhouette : {clu['best_k_silhouette']})")

    print("[INFO] Classification...")
    cls, preds = run_classification(X, data, args.out_dir, args.seed)
    if not preds.empty:
        preds.to_csv(args.out_dir / "predictions.csv", index=False, encoding="utf-8-sig")

    with open(args.out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump({"clustering": clu, "classification": cls}, f, indent=2, ensure_ascii=False)
    print(f"[OK] Résultats dans {args.out_dir}/ (results.json, figures .png, predictions.csv)")


if __name__ == "__main__":
    main()
