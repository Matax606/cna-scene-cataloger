"""
VERSION K-FOLD PAR SCÈNE de train_classifiers.py : tout est identique (features, étiquettes, fusion des
synonymes, classifieurs, métriques, sorties), sauf la séparation entraînement / test.

  train_classifiers.py : plis groupés par VIDÉO (toutes les scènes d'une vidéo du même côté).
  ici : les vidéos sont des compilations, donc les scènes d'une même vidéo peuvent aller de chaque côté,
        SAUF les scènes d'une même émission, qui restent ensemble. Deux scènes sont dans le même bloc si :
          - elles ont le même titre d'émission (texte entre guillemets dans commentaire_fr) ;
          - sans titre, elles ont les mêmes métadonnées (production, date) ;
          - elles se suivent dans la même vidéo avec la même description (séquence coupée en plusieurs scènes) ;
          - elles viennent de vidéos en double (DUPLICATE_GROUPS : copies d'une même cassette).
        Les blocs sont répartis dans les K plis avec GroupKFold.
  (Un K-fold classique, scènes une par une au hasard, gonflait la mAP de 0,46 à 0,76 : des scènes quasi
  identiques se retrouvaient de chaque côté.)

Le nombre de blocs, la taille du plus gros et le nombre de fusions de chaque type sont affichés.
Résultats dans results_kfold_emission/ : comparer metrics_summary.csv avec ceux de results/ et results_kfold/.

Entraînement et évaluation de trois classifieurs multi-étiquettes sur les features visuelles.

Pour chaque fichier de features (sortie de extract_features.py : clip, resnet, basic) et chaque
classifieur, on prédit les étiquettes de tags.py (type / lieu / contenu) à partir de scene_mean
(moyenne des vecteurs des 10 images de la scène). Une scène peut avoir plusieurs étiquettes.

Classifieurs :
  logreg  régression logistique, une par étiquette. Linéaire ; class_weight="balanced" pour
          ne pas ignorer les étiquettes rares.
  rf      forêt aléatoire multi-sorties. Non linéaire, pas besoin de mise à l'échelle.
  mlp     petit réseau de neurones (1 couche cachée de 256), une sortie sigmoïde par étiquette.
+ prior   référence bête : prédit pour chaque étiquette sa fréquence dans le train.
          Un modèle utile doit faire nettement mieux.

Évaluation : validation croisée en K plis GROUPÉS PAR VIDÉO. Toutes les scènes d'une vidéo sont du
même côté, et les vidéos en double (copies d'une même cassette, bandes d'un même événement) sont
regroupées (DUPLICATE_GROUPS) : sinon le modèle reverrait au test des images quasi identiques à
celles du train. Les prédictions des K plis (chaque scène prédite par un modèle qui ne l'a jamais
vue) sont mises ensemble, puis on calcule :
  mAP          moyenne sur les étiquettes de l'average precision : qualité du classement des
               scènes par probabilité, sans choisir de seuil. Métrique principale.
               Pour le prior, l'AP d'une étiquette vaut à peu près sa fréquence.
  micro_AP     même chose toutes étiquettes confondues (dominée par les étiquettes fréquentes)
  F1_macro / F1_micro   avec un seuil de 0,5 sur les probabilités
  mAP_visibles / mAP_non_visibles   séparément pour les étiquettes visibles à l'image et celles
               qui dépendent du son, du format ou de l'identité des personnes (NOT_VISIBLE)

Réglage (désactivable avec --no-tune) : dans CHAQUE pli, à l'intérieur des scènes d'entraînement seulement,
une validation croisée interne (--inner-folds, groupée comme les plis externes) choisit :
  - C de la régression logistique parmi --c-grid (meilleure mAP interne) ;
  - un seuil par étiquette (celui qui maximise le F1 interne), au lieu de 0,5 pour toutes.
Le pli de test ne sert jamais à ces choix. F1_macro / F1_micro utilisent ces seuils ; F1_macro_0.5 garde le seuil
fixe pour comparer ; la colonne C donne les valeurs choisies dans les plis. La mAP ne dépend pas des seuils.

Étiquettes : lues dans scene_labels.csv (build_labels.py) si le fichier existe ; sinon recalculées
depuis le manifest avec clean_descriptions.py + tags.py (sans le secours par `category`).

Étiquettes synonymes (fusion par Jaccard) : certaines étiquettes de tags.py se déclenchent presque
toujours sur les mêmes scènes (ex. « plateau TV » et « émission TV / plateau », qui partagent leur
motif). Pour chaque paire, indice de Jaccard entre leurs ensembles de scènes :
    J(A, B) = |scènes avec A et B| / |scènes avec A ou B|
Si J >= --merge-threshold (défaut 0,7), elles sont fusionnées en une seule étiquette « A = B » (une
scène l'a si elle a A ou B) : sinon la même chose est comptée deux fois dans les moyennes.
Les paires les plus proches sont affichées et label_jaccard.csv les liste toutes : à vérifier.
--merge-threshold 1.01 : aucune fusion. Une étiquette fusionnée est visible si toutes ses parties le sont.

--visible-only : on n'entraîne et n'évalue que sur les étiquettes visibles à l'image (on retire
NOT_VISIBLE). Pour logreg (une régression par étiquette, indépendantes), l'AP de chaque étiquette
visible ne change pas : seules les moyennes changent. Pour mlp et rf, qui partagent une couche
cachée / des arbres entre étiquettes, retirer les étiquettes non visibles modifie l'apprentissage.

Sorties (--out-dir, défaut results/, ou results_visible/ avec --visible-only) :
  label_jaccard.csv     indice de Jaccard de chaque paire d'étiquettes, et fusions faites
  metrics_summary.csv   une ligne par (features, classifieur)
  per_label_ap.csv      AP de chaque étiquette pour chaque combinaison, + nb de scènes / vidéos
  oof_predictions.npz   probabilités hors-pli de chaque combinaison (pour l'analyse d'erreurs)

Exemples :
  python train_classifiers_kfold.py
  python train_classifiers_kfold.py --merge-threshold 0.8
  python train_classifiers_kfold.py --visible-only --classifiers logreg mlp
  python train_classifiers_kfold.py --features clip_ViT-B-16 basic --classifiers logreg mlp
  python train_classifiers_kfold.py --folds 10
"""
import argparse
from collections import Counter
import json
import re
import sys
import unicodedata
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import GroupKFold, KFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSIFIERS = ["logreg", "rf", "mlp"]
# Features utilisées par défaut (fichiers <nom>.npz de processed/features ; les autres sont ignorés sauf --features)
DEFAULT_FEATURES = ["clip_ViT-B-16", "resnet_resnet50", "basic"]

# Vidéos en double (voir etiquettes_ground_truth.md) : chaque groupe reste entier, en train OU en test
DUPLICATE_GROUPS = [
    (24, 139), (34, 232, 233), (39, 137), (41, 138), (60, 61), (78, 83), (88, 125),
    (96, 142, 143), (136, 145), (140, 152), (231, 236), (235, 259), (250, 255, 258),
]

# Étiquettes qui ne se voient pas à l'image (format, son, identité des personnes)
NOT_VISIBLE = {
    "duplex / direct", "rapport / résumé de mission", "reportage / documentaire",
    "explication / démonstration", "prises de vue d'activité", "émission TV / plateau",
    "astronautes", "scientifiques / techniciens", "armée suisse", "famille / public", "astronomie",
}

# Colonnes de scene_labels.csv / du manifest qui ne sont pas des étiquettes
META_COLS = {"scene_uid", "fichier", "video_path", "start_s", "end_s", "duration_s", "fps",
             "overlaps_prev", "split", "n_tags", "category"}

LOGREG_C = 0.1   # régularisation : plus petit = plus régularisé (utile avec 2048 dims et ~1000 scènes)


# --- Données ---------------------------------------------------------------------------
def load_npz(path: Path) -> dict:
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    out["meta"] = json.loads(str(out["meta"]))
    return out


MIN_SCENES = 15   # une étiquette est gardée si elle a au moins MIN_SCENES scènes ET --min-videos vidéos
# Étiquettes retirées à la main : satellite / sonde a une AP égale au hasard (0,03 contre 0,02), même après la règle
# « mentionné mais pas montré » : les descriptions parlent de satellites (TSS, Eureca) sur des images qui montrent autre chose.
EXCLUDED_LABELS = {"satellite / sonde"}


def drop_rare(df: pd.DataFrame, tags: list[str], args) -> list[str]:
    """Retire les étiquettes trop rares pour être apprises et évaluées de façon fiable."""
    min_scenes = getattr(args, "min_scenes", MIN_SCENES)
    min_videos = getattr(args, "min_videos", 4)
    n_sc = {t: int(df[t].sum()) for t in tags}
    n_vid = {t: df.loc[df[t] == 1, "fichier"].nunique() for t in tags}
    removed = [t for t in tags if n_sc[t] < min_scenes or n_vid[t] < min_videos]
    excluded = [t for t in tags if t in EXCLUDED_LABELS and t not in removed]
    print(f"  {len(tags) - len(removed) - len(excluded)} étiquettes gardées, {len(removed)} retirées (moins de "
          f"{min_scenes} scènes ou de {min_videos} vidéos)"
          + (" : " + ", ".join(f"{t} ({n_sc[t]} sc., {n_vid[t]} vid.)" for t in removed) if removed else "")
          + (f" ; retirée(s) à la main (EXCLUDED_LABELS) : {', '.join(excluded)}" if excluded else "") + ".")
    return [t for t in tags if t not in removed and t not in excluded]


def report_rules(desc: pd.Series, args) -> None:
    """Effet des deux règles de tags.py (temporelle, « mentionné mais pas montré ») : nombre de scènes modifiées,
    étiquettes retirées, exemples à relire, et label_rules.csv avec tous les cas (dans le dossier de résultats)."""
    try:
        from tags import tags_for, temporal_spans
        base = desc.map(lambda d: set(tags_for(d, mentioned_rule=False, temporal_rule=False)))
        temp = desc.map(lambda d: set(tags_for(d, mentioned_rule=False)))
        full = desc.map(lambda d: set(tags_for(d)))
    except (TypeError, ImportError):
        print("  [ATTENTION] tags.py sans les règles temporelle / « mentionné mais pas montré » (ancienne version).")
        return
    r_temp = [b - t for b, t in zip(base, temp)]
    r_ment = [t - f for t, f in zip(temp, full)]
    for name, removed in [("temporelle (avant / après...)", r_temp),
                          ("« mentionné mais pas montré » (interviews / conférences)", r_ment)]:
        cnt = Counter(t for s in removed for t in s)
        n_sc = sum(1 for s in removed if s)
        print(f"  Règle {name} : {n_sc} scènes modifiées"
              + (" ; retirées : " + ", ".join(f"{t} x{n}" for t, n in cnt.most_common()) if cnt else "") + ".")
    ex = pd.DataFrame({"description": desc.to_numpy(), "temp": r_temp, "ment": r_ment})
    ex = ex[(ex["temp"].map(len) > 0) | (ex["ment"].map(len) > 0)]
    if ex.empty:
        return
    g = ex.groupby("description", sort=False).agg(n_scenes=("temp", "size"), temp=("temp", "first"),
                                                     ment=("ment", "first")).reset_index()
    g["passage_ignore"] = g["description"].map(lambda d: " | ".join(temporal_spans(d)))
    g["retirees_temporel"] = g["temp"].map(lambda s: ", ".join(sorted(s)))
    g["retirees_mentionne"] = g["ment"].map(lambda s: ", ".join(sorted(s)))
    print("  Exemples de la règle temporelle (passage ignoré -> étiquettes retirées) :")
    for _, r in g[g["temp"].map(len) > 0].head(10).iterrows():
        print(f"    « {r['passage_ignore']} »  -> {r['retirees_temporel']}\n        dans : {r['description'][:100]}")
    out = getattr(args, "out_dir", None)
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        g[["description", "n_scenes", "passage_ignore", "retirees_temporel", "retirees_mentionne"]].to_csv(
            Path(out) / "label_rules.csv", index=False, encoding="utf-8-sig")
        print(f"  Tous les cas : {Path(out) / 'label_rules.csv'} (à relire)")


def load_labels(args) -> tuple[pd.DataFrame, list[str]]:
    """Renvoie (DataFrame avec scene_uid, fichier si dispo et une colonne 0/1 par étiquette, étiquettes)."""
    if args.labels.exists():
        df = pd.read_csv(args.labels, encoding="utf-8-sig")
        if "scene_uid" not in df:
            sys.exit(f"[ERREUR] {args.labels} n'a pas de colonne scene_uid. Colonnes : {list(df.columns)}")
        try:
            from tags import all_tags
            known = set(all_tags())
        except ImportError:
            known = set()
        tags = [c for c in df.columns if c in known]
        if not tags:   # noms inconnus : on prend les colonnes numériques qui ne contiennent que 0 et 1
            tags = [c for c in df.columns if c not in META_COLS and pd.api.types.is_numeric_dtype(df[c])
                    and df[c].dropna().isin([0, 1]).all()]
        if not tags:
            sys.exit(f"[ERREUR] Aucune colonne d'étiquette 0/1 trouvée dans {args.labels}.")
        print(f"[INFO] Étiquettes lues dans {args.labels} : {len(tags)} étiquettes "
              "(la règle « mentionné mais pas montré » de tags.py ne s'applique pas à ce fichier).")
        keep = ["scene_uid"] + (["fichier"] if "fichier" in df else []) + tags
        tags = drop_rare(df, tags, args) if "fichier" in df else tags
        return df[keep], tags

    # Pas de scene_labels.csv : on recalcule avec les mêmes règles
    from clean_descriptions import add_clean_columns
    from tags import all_tags, tags_for
    df = pd.read_csv(args.manifest, encoding="utf-8-sig")
    if "commentaire_fr" not in df and "commentaire fr" in df:
        df = df.rename(columns={"commentaire fr": "commentaire_fr"})
    df = add_clean_columns(df)
    tag_lists = df["description_fr"].map(tags_for)
    tags = all_tags()
    for t in tags:
        df[t] = tag_lists.map(lambda ts, t=t: int(t in ts))
    print(f"[INFO] {args.labels} absent : étiquettes recalculées depuis {args.manifest} avec tags.py.")
    report_rules(df["description_fr"], args)
    return df[["scene_uid", "fichier"] + tags], drop_rare(df, tags, args)


SYN_SEP = " = "   # séparateur des noms d'étiquettes fusionnées

# Réunir interview et conférence en une seule étiquette « prise de parole » ? À décider avec label_confusions.py :
# si la plupart des scènes de conférence sont prédites « interview », mettre True (ou --merge-talking).
MERGE_TALKING = False
TALKING_LABELS = ["interview", "conférence / prise de parole"]


def is_visible(tag: str) -> bool:
    """Visible si aucune de ses parties (étiquette fusionnée « A = B ») n'est dans NOT_VISIBLE."""
    return all(t not in NOT_VISIBLE for t in tag.split(SYN_SEP))


def visible_tags(tags: list[str]) -> list[str]:
    """Retire les étiquettes non visibles à l'image (NOT_VISIBLE)."""
    kept = [t for t in tags if is_visible(t)]
    print(f"[INFO] Étiquettes visibles seulement : {len(kept)} gardées, {len(tags) - len(kept)} retirées "
          f"({', '.join(t for t in tags if not is_visible(t))}).")
    return kept


def merge_synonym_labels(labels: pd.DataFrame, tags: list[str], threshold: float,
                         out_dir: Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Fusionne les étiquettes dont les ensembles de scènes ont un indice de Jaccard >= threshold.
    Renvoie le DataFrame avec les colonnes fusionnées (union des scènes) et la nouvelle liste d'étiquettes.
    Si MERGE_TALKING est vrai, interview et conférence / prise de parole sont d'abord réunies (« prise de parole »)."""
    if MERGE_TALKING:
        group = [t for t in tags if t in TALKING_LABELS]
        if len(group) > 1:
            labels = labels.copy()
            name = SYN_SEP.join(group)
            labels[name] = labels[group].max(axis=1)
            tags = [name if t == group[0] else t for t in tags if t not in group[1:]]
            print(f"[INFO] Réunion manuelle (MERGE_TALKING) : {name}")
    Y = labels[tags].to_numpy().astype(bool)
    inter = Y.T.astype(int) @ Y.astype(int)
    count = Y.sum(axis=0)
    union = count[:, None] + count[None, :] - inter
    J = np.divide(inter, union, out=np.zeros(inter.shape), where=union > 0)

    pairs = [(tags[i], tags[j], J[i, j], int(inter[i, j]), int(count[i]), int(count[j]))
             for i in range(len(tags)) for j in range(i + 1, len(tags)) if J[i, j] > 0]
    pairs.sort(key=lambda p: -p[2])

    parent = list(range(len(tags)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            if J[i, j] >= threshold:
                parent[find(i)] = find(j)

    groups: dict[int, list[int]] = {}
    for i in range(len(tags)):
        groups.setdefault(find(i), []).append(i)
    new_tags = []
    labels = labels.copy()
    for members in sorted(groups.values(), key=min):     # ordre d'origine conservé
        if len(members) == 1:
            new_tags.append(tags[members[0]])
            continue
        name = SYN_SEP.join(tags[i] for i in members)
        labels[name] = Y[:, members].any(axis=1).astype(int)
        new_tags.append(name)

    print(f"[INFO] Synonymes (Jaccard >= {threshold}) : {len(tags)} étiquettes -> {len(new_tags)}.")
    for name in new_tags:
        if SYN_SEP in name:
            print(f"    fusion : {name}")
    print("  Paires les plus proches (J, scènes en commun / scènes de A / scènes de B) :")
    for a, b, j, n_ab, n_a, n_b in pairs[:8]:
        flag = "  <- fusionnées" if j >= threshold else ""
        print(f"    {j:.2f}  {a}  |  {b}   ({n_ab}/{n_a}/{n_b}){flag}")
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(pairs, columns=["etiquette_A", "etiquette_B", "jaccard", "scenes_A_et_B", "scenes_A", "scenes_B"]
                     ).assign(fusionnees=lambda d: d["jaccard"] >= threshold).round(3).to_csv(
            out_dir / "label_jaccard.csv", index=False, encoding="utf-8-sig")
    return labels, new_tags


def video_groups(fichiers: pd.Series) -> np.ndarray:
    """Numéro de groupe pour la validation croisée : la vidéo, ou le plus petit numéro de son groupe de doubles."""
    alias = {f: min(g) for g in DUPLICATE_GROUPS for f in g}
    return fichiers.astype(int).map(lambda f: alias.get(f, f)).to_numpy()


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def emission_blocks(uids: np.ndarray, manifest: Path, verbose: bool = True) -> np.ndarray:
    """Bloc de chaque scène pour un découpage « par émission » : deux scènes sont dans le même bloc si
      - elles ont le même titre d'émission (texte entre guillemets dans commentaire_fr), ou
      - sans titre, les mêmes métadonnées (production, date : ce que clean_descriptions retire), ou
      - elles se suivent dans la même vidéo avec la même description (séquence coupée en plusieurs scènes), ou
      - elles viennent de vidéos en double (DUPLICATE_GROUPS).
    Les autres scènes d'une même vidéo (compilation) peuvent aller de chaque côté."""
    from clean_descriptions import split_description
    man = pd.read_csv(manifest, encoding="utf-8-sig")
    if "commentaire_fr" not in man and "commentaire fr" in man:
        man = man.rename(columns={"commentaire fr": "commentaire_fr"})
    man = man.drop_duplicates("scene_uid").set_index("scene_uid").loc[uids]
    text = man["commentaire_fr"].fillna("").astype(str).str.replace("\\n", " ").str.replace("’", "'")
    parts = text.map(split_description)
    desc, meta = parts.str[0].map(_norm), parts.str[1]

    parent = {u: u for u in uids}

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def union_by(keys: pd.Series) -> int:
        first, n = {}, 0
        for u, k in keys.items():
            if not k:
                continue
            if k in first:
                if find(u) != find(first[k]):
                    parent[find(u)] = find(first[k])
                    n += 1
            else:
                first[k] = u
        return n

    title = text.map(lambda t: (m := re.search(r'["«“]\s*([^"»”]{2,}?)\s*["»”]', t)) and _norm(m.group(1)) or "")
    n_title = union_by(title.map(lambda t: f"t:{t}" if t else ""))
    n_meta = union_by(pd.Series([f"m:{_norm(m)}" if (not t and _norm(m)) else "" for t, m in zip(title, meta)],
                                index=title.index))
    # Scènes consécutives d'une même vidéo avec la même description
    order = man.assign(_d=desc).sort_values(["fichier", "start_s"]) if "start_s" in man else man.assign(_d=desc)
    n_run, prev = 0, None
    for u, r in order.iterrows():
        if prev is not None and r["fichier"] == prev[1] and r["_d"] and r["_d"] == prev[2] and find(u) != find(prev[0]):
            parent[find(u)] = find(prev[0])
            n_run += 1
        prev = (u, r["fichier"], r["_d"])
    n_dup = union_by(pd.Series(video_groups(man["fichier"]), index=man.index).map(
        lambda g, d={min(g) for g in DUPLICATE_GROUPS}: f"d:{g}" if g in d else ""))

    blocks = np.array([find(u) for u in uids])
    if verbose:
        _, sizes = np.unique(blocks, return_counts=True)
        print(f"[INFO] Découpage par émission : {len(sizes)} blocs pour {len(uids)} scènes "
              f"(fusions : {n_title} par titre, {n_meta} par métadonnées, {n_run} scènes consécutives, "
              f"{n_dup} par doubles). Plus gros bloc : {sizes.max()} scènes ({100 * sizes.max() / len(uids):.0f} %), "
              f"{int((sizes == 1).sum())} scènes seules.")
        if sizes.max() > len(uids) / 5:
            print("[ATTENTION] Un bloc dépasse 1/5 des scènes : les plis seront déséquilibrés "
                  "(un titre très général ? voir le titre le plus fréquent).")
    return blocks


# --- Classifieurs ----------------------------------------------------------------------
def make_classifier(name: str, seed: int, C: float | None = None):
    if name == "logreg":
        return make_pipeline(StandardScaler(), OneVsRestClassifier(
            LogisticRegression(C=LOGREG_C if C is None else C, class_weight="balanced", max_iter=3000), n_jobs=-1))
    if name == "rf":
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features="sqrt",
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(256,), alpha=1e-2, max_iter=500, random_state=seed))
    raise ValueError(name)


def fit_predict(name: str, Xtr, Ytr, Xte, seed: int, C: float | None = None) -> np.ndarray:
    """Probabilités (n_test, n_étiquettes). Une étiquette absente (ou toujours présente) du train
    ne peut pas être apprise : on prédit sa fréquence dans le train."""
    freq = Ytr.mean(axis=0)
    P = np.tile(freq, (len(Xte), 1)).astype(float)
    if name == "prior":
        return P
    var = (freq > 0) & (freq < 1)
    if not var.any():
        return P
    Yv = Ytr[:, var]
    if Yv.shape[1] == 1:
        Yv = Yv.ravel()
    model = make_classifier(name, seed, C)
    model.fit(Xtr, Yv)
    proba = model.predict_proba(Xte)
    if isinstance(proba, list):                       # forêt multi-sorties : une matrice par étiquette
        proba = np.column_stack([p[:, 1] for p in proba])
    elif Yv.ndim == 1:                                # une seule étiquette : colonnes (0, 1)
        proba = proba[:, 1:2]
    P[:, var] = proba
    return P


# --- Réglage de C et des seuils, uniquement dans les scènes d'entraînement --------------
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0]


def inner_splits(n: int, groups: np.ndarray | None, k: int, seed: int):
    """Plis internes pour le réglage : groupés comme les plis externes s'il y a assez de groupes, sinon au hasard."""
    if groups is not None and len(np.unique(groups)) >= k and len(np.unique(groups)) < n:
        return list(GroupKFold(n_splits=k).split(np.zeros(n), groups=groups))
    return list(KFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(n)))


def best_thresholds(Y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Pour chaque étiquette, le seuil qui maximise le F1 sur des prédictions hors-pli."""
    thr = np.full(Y.shape[1], 0.5)
    for j in range(Y.shape[1]):
        y = Y[:, j]
        if y.sum() == 0:
            thr[j] = 1.01                    # jamais vue en entraînement : ne jamais la prédire
            continue
        prec, rec, t = precision_recall_curve(y, P[:, j])
        f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
        thr[j] = t[int(np.argmax(f1))]
    return thr


def fit_predict_tuned(name: str, Xtr, Ytr, Xte, groups_tr, seed: int, c_grid: list[float] | None,
                      tune_thresholds: bool, k_inner: int = 3):
    """Comme fit_predict, mais choisit d'abord, par validation croisée INTERNE aux scènes d'entraînement :
      - C (régression logistique) : la valeur de c_grid qui donne la meilleure mAP interne ;
      - un seuil par étiquette : celui qui maximise le F1 sur les prédictions internes.
    Le pli de test n'est jamais utilisé pour ces choix. Renvoie (probabilités, seuils, C choisi)."""
    cs = c_grid if (name == "logreg" and c_grid) else [None]
    thr = np.full(Ytr.shape[1], 0.5)
    best_c = cs[0]
    if len(cs) > 1 or tune_thresholds:
        inner = inner_splits(len(Xtr), groups_tr, k_inner, seed)
        best_score, best_P = -1.0, None
        for c in cs:
            Pin = np.zeros(Ytr.shape)
            for a, b in inner:
                Pin[b] = fit_predict(name, Xtr[a], Ytr[a], Xtr[b], seed, C=c)
            aps = [average_precision_score(Ytr[:, j], Pin[:, j]) for j in range(Ytr.shape[1]) if Ytr[:, j].any()]
            score = float(np.mean(aps)) if aps else 0.0
            if score > best_score:
                best_score, best_c, best_P = score, c, Pin
        if tune_thresholds:
            thr = best_thresholds(Ytr, best_P)
    return fit_predict(name, Xtr, Ytr, Xte, seed, C=best_c), thr, best_c


# --- Métriques -------------------------------------------------------------------------
def evaluate(Y: np.ndarray, P: np.ndarray, tags: list[str], pred: np.ndarray | None = None) -> tuple[dict, np.ndarray]:
    """pred : prédictions oui / non avec les seuils réglés ; sans elles, seuil 0,5."""
    ap = np.array([average_precision_score(Y[:, j], P[:, j]) if Y[:, j].any() else np.nan
                   for j in range(Y.shape[1])])
    visible = np.array([is_visible(t) for t in tags])
    pred05 = (P >= 0.5).astype(int)
    pred = pred05 if pred is None else pred.astype(int)
    present = Y.any(axis=0)          # une étiquette sans aucune scène positive ne compte pas dans les moyennes
    m = {
        "mAP": np.nanmean(ap),
        "micro_AP": average_precision_score(Y, P, average="micro"),
        "F1_macro": f1_score(Y[:, present], pred[:, present], average="macro", zero_division=0),
        "F1_micro": f1_score(Y, pred, average="micro", zero_division=0),
        "F1_macro_0.5": f1_score(Y[:, present], pred05[:, present], average="macro", zero_division=0),
        "mAP_visibles": np.nanmean(ap[visible]) if visible.any() else np.nan,
        "mAP_non_visibles": np.nanmean(ap[~visible]) if (~visible).any() else np.nan,
    }
    return m, ap


# --- Affichage final -------------------------------------------------------------------
def print_report(summary: pd.DataFrame, split_info: str, baseline: Path) -> None:
    """Tableau final lisible : mAP par features x classifieur, puis le détail trié, avec l'écart au
    découpage par vidéo (results/metrics_summary.csv de train_classifiers.py) s'il existe."""
    W = 119
    prior = summary.loc[summary["classifier"] == "prior", "mAP"]
    models = summary[summary["classifier"] != "prior"].sort_values("mAP", ascending=False)
    if models.empty:
        return
    best = models.iloc[0]

    ref = None
    if baseline.exists():
        b = pd.read_csv(baseline)
        ref = {(r["features"], r["classifier"]): r["mAP"] for _, r in b.iterrows()}

    print("\n" + "═" * W)
    print(" RÉSULTATS · K-fold par émission" + (f"  ({split_info})" if split_info else ""))
    print("═" * W)

    # 1. Vue d'ensemble : mAP par features (lignes) et classifieur (colonnes)
    clfs = [c for c in CLASSIFIERS if c in set(models["classifier"])]
    feats = list(models.groupby("features")["mAP"].max().sort_values(ascending=False).index)
    print("\n mAP par features et classifieur"
          + (f"   (référence sans image : {prior.iloc[0]:.3f})" if len(prior) else ""))
    print(" " + "─" * (W - 2))
    print(f" {'features':<26}" + "".join(f"{c:>12}" for c in clfs))
    for f in feats:
        cells = []
        for c in clfs:
            v = models.loc[(models["features"] == f) & (models["classifier"] == c), "mAP"]
            if v.empty:
                cells.append(f"{'–':>12}")
            else:
                mark = "★ " if (f, c) == (best["features"], best["classifier"]) else ""
                cells.append(f"{mark + f'{v.iloc[0]:.3f}':>12}")
        print(f" {f:<26}" + "".join(cells))

    # 2. Détail trié par mAP
    print("\n Détail (trié par mAP)")
    print(" " + "─" * (W - 2))
    head = (f" {'features':<22}{'classif.':<8}{'mAP':>7}{'visibles':>10}{'non vis.':>10}{'micro-AP':>10}"
            f"{'F1 réglé':>10}{'F1 à 0,5':>10}{'C':>8}")
    if ref:
        head += f"{'par vidéo':>11}{'écart':>8}"
    print(head)
    for _, r in models.iterrows():
        line = (f" {r['features']:<22}{r['classifier']:<8}{r['mAP']:>7.3f}{r['mAP_visibles']:>10.3f}"
                f"{r['mAP_non_visibles']:>10.3f}{r['micro_AP']:>10.3f}{r['F1_macro']:>10.3f}"
                f"{r.get('F1_macro_0.5', np.nan):>10.3f}{str(r.get('C', '-')):>8}")
        if ref:
            v = ref.get((r["features"], r["classifier"]))
            line += f"{v:>11.3f}{r['mAP'] - v:>+8.3f}" if v is not None else f"{'–':>11}{'':>8}"
        print(line)

    # 3. Conclusion en une ligne
    print("\n" + "─" * W)
    msg = f" Meilleur : {best['features']} + {best['classifier']}  ·  mAP {best['mAP']:.3f}"
    msg += f"  (visibles {best['mAP_visibles']:.3f}, non visibles {best['mAP_non_visibles']:.3f})"
    if ref and (best["features"], best["classifier"]) in ref:
        v = ref[(best["features"], best["classifier"])]
        msg += f"  ·  par vidéo {v:.3f} ({best['mAP'] - v:+.3f})"
    print(msg)
    if not ref:
        print(f" (Pas de {baseline} : lancer train_classifiers.py pour voir l'écart avec le découpage par vidéo.)")
    print("─" * W)


# --- Programme principal ------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", type=Path, default=Path("processed/features"))
    ap.add_argument("--features", nargs="+", default=None,
                    help="Noms des fichiers de features sans .npz (défaut : clip_ViT-B-16 resnet_resnet50 basic)")
    ap.add_argument("--labels", type=Path, default=Path("processed/scene_labels.csv"))
    ap.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    ap.add_argument("--classifiers", nargs="+", choices=CLASSIFIERS, default=CLASSIFIERS)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-videos", type=int, default=4,
                    help="Si les étiquettes sont recalculées : garder celles présentes dans au moins N vidéos")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--c-grid", type=float, nargs="+", default=C_GRID,
                    help="Valeurs de C testées pour logreg (choisies dans les scènes d'entraînement)")
    ap.add_argument("--no-tune", action="store_true",
                    help="Pas de réglage : C = 0,1 et seuil 0,5 (comme avant, beaucoup plus rapide)")
    ap.add_argument("--inner-folds", type=int, default=3, help="Plis de la validation croisée interne")
    ap.add_argument("--visible-only", action="store_true",
                    help="Seulement les étiquettes visibles à l'image (retire NOT_VISIBLE)")
    ap.add_argument("--merge-threshold", type=float, default=0.7,
                    help="Indice de Jaccard à partir duquel deux étiquettes sont fusionnées (1.01 : aucune fusion)")
    ap.add_argument("--min-scenes", type=int, default=MIN_SCENES,
                    help="Nombre minimum de scènes pour garder une étiquette")
    ap.add_argument("--merge-talking", action="store_true",
                    help="Réunir interview et conférence / prise de parole en une étiquette (voir label_confusions.py)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Défaut : results_kfold_emission/ (results_visible_kfold_emission/ avec --visible-only)")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    if args.out_dir is None:
        args.out_dir = Path(("results_visible" if args.visible_only else "results") + "_kfold_emission")
    print("[INFO] K-fold par scène, scènes d'une même émission ensemble. Résultats dans " + str(args.out_dir))

    global MERGE_TALKING
    MERGE_TALKING = MERGE_TALKING or args.merge_talking
    labels, tags = load_labels(args)
    if args.visible_only:
        tags = visible_tags(tags)
    labels, tags = merge_synonym_labels(labels, tags, args.merge_threshold, args.out_dir)
    if "fichier" not in labels:
        man = pd.read_csv(args.manifest, encoding="utf-8-sig", usecols=["scene_uid", "fichier"])
        labels = labels.merge(man, on="scene_uid", how="left")
    labels = labels.drop_duplicates("scene_uid").set_index("scene_uid")

    names = args.features or DEFAULT_FEATURES
    feat_files = [args.features_dir / f"{n}.npz" for n in names]
    missing = [p.name for p in feat_files if not p.exists()]
    if missing:
        print(f"[ATTENTION] Absents de {args.features_dir}, ignorés : {', '.join(missing)} (lancer extract_features.py)")
    feat_files = [p for p in feat_files if p.exists()]
    if not feat_files:
        sys.exit(f"[ERREUR] Aucun fichier .npz dans {args.features_dir} (lancer extract_features.py).")

    rows, per_label, oof = [], {}, {"tags": np.array(tags)}
    split_info = ""
    for path in feat_files:
        feat = path.stem
        F = load_npz(path)
        uids = F["scene_uids"]
        inside = np.isin(uids, labels.index)
        if not inside.all():
            print(f"[INFO] {feat} : {int((~inside).sum())} scènes sans étiquettes ignorées.")
        uids, X = uids[inside], F["scene_mean"][inside].astype(np.float64)
        Y = labels.loc[uids, tags].to_numpy().astype(int)
        groups = video_groups(labels.loc[uids, "fichier"])
        # LA DIFFÉRENCE avec train_classifiers.py : blocs par émission au lieu de groupes par vidéo
        blocks = emission_blocks(uids, args.manifest)
        split_info = (f"{args.folds} plis, {len(uids)} scènes, {len(np.unique(blocks))} blocs par émission, "
                      f"{len(tags)} étiquettes")
        if len(np.unique(blocks)) < args.folds:
            sys.exit(f"[ERREUR] Seulement {len(np.unique(blocks))} blocs par émission pour {args.folds} plis : "
                     "un titre est probablement commun à presque toutes les scènes.")
        folds = list(GroupKFold(n_splits=args.folds).split(X, Y, blocks))
        cv_groups = blocks
        print(f"\n=== {feat} : {len(uids)} scènes, {X.shape[1]} dims, {len(np.unique(blocks))} blocs par émission, "
              f"{args.folds} plis ===")
        oof[f"{feat}__scene_uids"], oof[f"{feat}__Y"] = uids, Y

        for clf in ["prior"] + args.classifiers:
            t0 = time.time()
            P, pred, chosen_c = np.zeros(Y.shape), np.zeros(Y.shape, dtype=int), []
            for tr, te in folds:
                P[te], thr, c = fit_predict_tuned(
                    clf, X[tr], Y[tr], X[te], None if cv_groups is None else cv_groups[tr], args.seed,
                    None if args.no_tune else args.c_grid, not args.no_tune, args.inner_folds)
                pred[te] = P[te] >= thr
                chosen_c.append(c)
            m, ap_tags = evaluate(Y, P, tags, pred)
            # C le plus souvent choisi dans les plis (le détail par pli est dans la colonne C_plis)
            c_txt = "-" if chosen_c[0] is None else f"{max(set(chosen_c), key=chosen_c.count):g}"
            c_all = "-" if chosen_c[0] is None else " ".join(f"{c:g}" for c in chosen_c)
            rows.append({"features": feat, "classifier": clf, **m, "C": c_txt, "C_plis": c_all,
                         "seconds": round(time.time() - t0, 1)})
            per_label[f"{feat}/{clf}"] = ap_tags
            oof[f"{feat}__{clf}"] = P.astype(np.float32)
            oof[f"{feat}__{clf}__pred"] = pred.astype(np.int8)     # oui / non avec les seuils réglés
            split = "" if args.visible_only else (f"  (visibles {m['mAP_visibles']:.3f}, "
                                                  f"non visibles {m['mAP_non_visibles']:.3f})")
            print(f"  {clf:<7} mAP {m['mAP']:.3f}{split}  micro-AP {m['micro_AP']:.3f}  "
                  f"F1 macro {m['F1_macro']:.3f} (à 0,5 : {m['F1_macro_0.5']:.3f})"
                  + (f"  C={c_txt} (plis : {c_all})" if c_txt != "-" else "") + f"  [{time.time() - t0:.0f} s]")

    # Sauvegarde
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows).round(4)
    summary.to_csv(args.out_dir / "metrics_summary.csv", index=False)

    pos = labels[tags]
    table = pd.DataFrame(per_label, index=tags).round(4)
    table.insert(0, "visible", [is_visible(t) for t in tags])
    table.insert(0, "n_videos", [labels.loc[pos[t] == 1, "fichier"].nunique() for t in tags])
    table.insert(0, "n_scenes", pos.sum().astype(int).to_numpy())
    table.index.name = "etiquette"
    table.to_csv(args.out_dir / "per_label_ap.csv", encoding="utf-8-sig")
    np.savez(args.out_dir / "oof_predictions.npz", **oof)

    baseline = Path("results_visible" if args.visible_only else "results") / "metrics_summary.csv"
    print_report(summary, split_info, baseline)
    print(f"\nFichiers : {args.out_dir / 'metrics_summary.csv'}, per_label_ap.csv, oof_predictions.npz")


if __name__ == "__main__":
    main()
