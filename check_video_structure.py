"""
Les scènes d'une même vidéo se ressemblent-elles, en dehors de celles d'une même émission ?

Hypothèse à tester : « une vidéo est une suite de petites scènes sans rapport entre elles ; la seule chose qui peut
faire sur-apprendre, ce sont les scènes d'une même émission en entraînement et en test ».

Le script range chaque paire de scènes dans une des trois catégories :
  même émission              même bloc par émission (même titre, mêmes métadonnées, scènes consécutives de même
                             description, ou cassettes en double : comme train_classifiers_kfold.py)
  même vidéo, autre émission même vidéo (doubles regroupés) mais blocs différents
  vidéos différentes         ni même vidéo, ni même émission

puis fait trois vérifications :
  1. Structure des titres : combien d'émissions par vidéo, part de la plus grosse émission, scènes sans titre,
     émissions (titres) présentes dans plusieurs vidéos.
  2. Ressemblance visuelle (le test décisif) : similarité cosinus entre les vecteurs des scènes, pour CLIP (contenu)
     et pour les features basic (couleurs, contours : « l'allure » de la cassette).
       - moyenne par catégorie ;
       - plus proche voisin : pour chaque scène, on cherche la scène la plus semblable EN DEHORS de son émission ;
         si les vidéos sont vraiment des suites de scènes sans rapport, ce voisin tombe dans la même vidéo à peu près
         aussi souvent que le hasard. S'il y tombe beaucoup plus souvent, les scènes d'une même vidéo se ressemblent.
  3. Ressemblance des étiquettes : indice de Jaccard entre les ensembles d'étiquettes de deux scènes. Si « même vidéo,
     autre émission » est plus haut que « vidéos différentes », les cassettes sont thématiques (même sujet) : c'est
     une ressemblance de contenu, pas une fuite.

  4. Tests de significativité :
     - test de permutation (pour 2.) : on réattribue au hasard les vidéos aux émissions (chaque émission reste
       entière), --permutations fois, et on recalcule les deux statistiques (écart de similarité, plus proche voisin).
       Cela donne leur distribution SI les vidéos n'avaient aucun lien ; la p-value est la part des mélanges qui
       atteignent la valeur observée. (Un test t sur les paires serait faux : les paires ne sont pas indépendantes,
       chaque scène apparaît dans plus de mille paires.)

Sorties : résumé à l'écran, results/video_structure.png (figure), results/video_structure.csv (chiffres),
results/significance_tests.csv (tests).

Exemples :
  python check_video_structure.py
  python check_video_structure.py --features clip_ViT-B-16 basic resnet_resnet50
  python check_video_structure.py --permutations 5000

À mettre dans le même dossier que train_classifiers.py, clean_descriptions.py et tags.py.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")   # pas de fenêtre (évite les plantages sur Mac)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from train_classifiers import emission_blocks, load_labels, load_npz, video_groups

CATS = ["même émission", "même vidéo, autre émission", "vidéos différentes"]
COLORS = {"même émission": "#c98a3e", "même vidéo, autre émission": "#1b4f8a", "vidéos différentes": "#9a9a9a"}


def prep_features(X: np.ndarray, standardize: bool) -> np.ndarray:
    X = X.astype(np.float64)
    if standardize:                         # features basic : échelles très différentes
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def cosine_matrix(X: np.ndarray, standardize: bool) -> np.ndarray:
    X = prep_features(X, standardize)
    return X @ X.T


def pair_masks(blocks: np.ndarray, vids: np.ndarray) -> dict[str, np.ndarray]:
    same_b = blocks[:, None] == blocks[None, :]
    same_v = vids[:, None] == vids[None, :]
    upper = np.triu(np.ones_like(same_b, dtype=bool), k=1)       # chaque paire une fois, sans (i, i)
    return {"même émission": same_b & upper,
            "même vidéo, autre émission": same_v & ~same_b & upper,
            "vidéos différentes": ~same_v & ~same_b & upper}


def nearest_neighbour_test(S: np.ndarray, blocks: np.ndarray, vids: np.ndarray) -> tuple[float, float, int]:
    """Pour chaque scène : plus proche voisin hors de son émission. Renvoie (part observée dans la même vidéo,
    part attendue au hasard, nombre de scènes testées)."""
    obs, exp = [], []
    for i in range(len(S)):
        cand = blocks != blocks[i]
        cand[i] = False
        same_vid = cand & (vids == vids[i])
        if not same_vid.any() or not cand.any():
            continue                        # vidéo à une seule émission : rien à tester pour cette scène
        j = np.flatnonzero(cand)[np.argmax(S[i, cand])]
        obs.append(vids[j] == vids[i])
        exp.append(same_vid.sum() / cand.sum())
    return float(np.mean(obs)), float(np.mean(exp)), len(obs)


def permutation_test(S: np.ndarray, blocks: np.ndarray, vids: np.ndarray, n_perm: int, seed: int) -> dict:
    """Test de permutation au niveau des émissions.
    H0 : l'appartenance d'une émission à telle vidéo n'a aucun lien avec son contenu.
    Chaque émission garde ses scènes ; on mélange au hasard la vidéo attribuée à chaque émission (une émission
    présente dans plusieurs vidéos prend sa vidéo majoritaire) et on recalcule :
      T_sim : similarité moyenne « même vidéo, autre émission » − similarité moyenne « vidéos différentes »
      T_nn  : part des scènes dont le plus proche voisin, hors de leur propre émission, est dans la même vidéo
    p = (1 + nombre de mélanges >= valeur observée) / (1 + n_perm)  (test unilatéral : « plus de ressemblance »)."""
    ub, binv = np.unique(blocks, return_inverse=True)
    B = len(ub)
    bvid = np.array([pd.Series(vids[binv == b]).mode().iloc[0] for b in range(B)])
    size = np.bincount(binv, minlength=B).astype(float)
    M = np.zeros((len(blocks), B))
    M[np.arange(len(blocks)), binv] = 1
    Sb = M.T @ S @ M                         # somme des similarités entre les scènes de deux émissions
    pairs_b = np.outer(size, size)
    off = ~np.eye(B, dtype=bool)
    S2 = S.copy()                            # plus proche voisin hors de sa propre émission : calculé une seule fois
    S2[binv[:, None] == binv[None, :]] = -np.inf
    has = np.isfinite(S2).any(axis=1)
    nnb = binv[S2.argmax(axis=1)]

    def stats(pv: np.ndarray) -> tuple[float, float]:
        same = (pv[:, None] == pv[None, :]) & off
        diff = pv[:, None] != pv[None, :]
        t_sim = Sb[same].sum() / max(pairs_b[same].sum(), 1) - Sb[diff].sum() / pairs_b[diff].sum()
        t_nn = float((pv[nnb] == pv[binv])[has].mean())
        return t_sim, t_nn

    obs = np.array(stats(bvid))
    rng = np.random.default_rng(seed)
    null = np.array([stats(rng.permutation(bvid)) for _ in range(n_perm)])
    p = (1 + (null >= obs).sum(axis=0)) / (1 + n_perm)
    return {"T_sim": obs[0], "T_nn": obs[1], "null_sim": null[:, 0], "null_nn": null[:, 1],
            "p_sim": p[0], "p_nn": p[1], "n_perm": n_perm}


def fmt_p(p: float, n_perm: int | None = None) -> str:
    if n_perm is not None and p <= 1 / (n_perm + 1) + 1e-12:
        return f"p < {1 / n_perm:.0e}".replace("e-0", "e-")
    return f"p = {p:.3f}" if p >= 0.001 else f"p = {p:.1e}"


FEAT_NAMES = {"clip_ViT-B-16": "CLIP\n(contenu de l'image)", "basic": "basic\n(couleurs, texture)",
              "resnet_resnet50": "ResNet-50"}


def fr_p(ptxt: str) -> str:
    """« p < 1e-3 » -> « p < 0,001 » pour la figure."""
    return ptxt.replace("1e-3", "0,001").replace("1e-4", "0,0001").replace(".", ",")


def plot_summary(nn: dict, jac: dict, p_jac: str, path: Path) -> None:
    """Figure en deux panneaux, lisible sans connaître la similarité cosinus.
    nn  : {features: (part observée, part au hasard, p-value en texte)} pour le plus proche voisin hors émission
    jac : {catégorie: indice de Jaccard moyen des étiquettes}"""
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                         "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [max(len(nn), 1), 1.6]})
    blue, grey = COLORS["même vidéo, autre émission"], COLORS["vidéos différentes"]

    # a. plus proche voisin
    x = np.arange(len(nn))
    w = 0.36
    obs = np.array([100 * v[0] for v in nn.values()])
    exp = np.array([100 * v[1] for v in nn.values()])
    a.bar(x - w / 2, obs, w, color=blue)          # observé
    a.bar(x + w / 2, exp, w, color=grey)          # attendu si les vidéos n'avaient aucun lien
    for xi, o, e, (_, _, ptxt) in zip(x, obs, exp, nn.values()):
        a.text(xi - w / 2, o + 1, f"{o:.0f} %", ha="center", va="bottom", fontsize=8)
        a.text(xi + w / 2, e + 1, f"{e:.0f} %\nau hasard", ha="center", va="bottom", fontsize=8)
        a.text(xi - w / 2, o + 8, f"\u00d7{o / e:.0f} le hasard\n{fr_p(ptxt)}", ha="center", va="bottom",
               fontsize=7, color="#555555")
    a.set_xticks(x, [FEAT_NAMES.get(f, f) for f in nn])
    a.set_ylabel("Part des scènes (%)")
    a.set_ylim(0, max(obs.max() + 25, 50))
    a.set_title("a  Pour chaque scène, la scène qui lui ressemble le plus\n"
                "    (hors de sa propre émission) est-elle dans la même vidéo ?")

    # b. étiquettes en commun
    cats = list(jac)
    vals = [jac[c] for c in cats]
    b.bar(range(len(cats)), vals, 0.6, color=[COLORS[c] for c in cats])
    for i, v in enumerate(vals):
        b.text(i, v + 0.01, f"{v:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=8)
    b.set_xticks(range(len(cats)), ["même\némission", "même vidéo,\nautre émission", "vidéos\ndifférentes"])
    b.set_ylabel("Étiquettes en commun\n(indice de Jaccard moyen)")
    b.set_ylim(0, max(vals) * 1.25)
    b.text(1, jac["même vidéo, autre émission"] + 0.07, fr_p(p_jac), ha="center", va="bottom", fontsize=7,
           color="#555555")
    b.set_title("b  Deux scènes partagent-elles\n    les mêmes étiquettes ?")

    fig.tight_layout(w_pad=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Correction de Benjamini-Hochberg (taux de fausses découvertes) pour des tests multiples."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1)
    return out


def per_video_tests(S: np.ndarray, vids: np.ndarray, blocks: np.ndarray, n_perm: int, seed: int) -> pd.DataFrame:
    """Vidéo par vidéo : ses scènes se ressemblent-elles plus entre elles qu'avec les scènes des autres vidéos ?
      dedans     : similarité moyenne entre deux scènes de la vidéo
      dehors     : similarité moyenne entre une scène de la vidéo et une scène d'une autre vidéo
      ecart      : dedans − dehors (> 0 : la vidéo forme un groupe à part)
      dedans_hors_emission : comme dedans, mais seulement entre scènes d'émissions différentes (vidéos à plusieurs
                   émissions) : la ressemblance qui ne vient pas d'une même émission
      plus_proche_video, dehors_plus_proche : l'autre vidéo qui lui ressemble le plus, et la similarité moyenne avec elle
      silhouette : moyenne sur ses scènes de (b − a) / max(a, b), avec a = distance moyenne aux autres scènes de la
                   vidéo et b = distance moyenne aux scènes de la vidéo la plus proche (distance = 1 − similarité).
                   > 0 : ses scènes sont plus proches entre elles que de n'importe quelle autre vidéo.
      p          : test de permutation : n_perm groupes de scènes tirés au hasard, de la même taille que la vidéo ;
                   p = part des groupes au hasard dont l'écart atteint celui de la vidéo.
      q          : p corrigée pour le nombre de vidéos testées (Benjamini-Hochberg)."""
    N = len(S)
    rng = np.random.default_rng(seed)
    row = S.sum(axis=1) - np.diag(S)
    uv, vinv = np.unique(vids, return_inverse=True)
    M = np.zeros((N, len(uv)))
    M[np.arange(N), vinv] = 1
    cnt = M.sum(axis=0)
    D = 1 - S
    np.fill_diagonal(D, 0)
    mean_dist = (D @ M) / np.maximum(cnt - (M > 0), 1)      # distance moyenne de chaque scène à chaque vidéo
    VS = (M.T @ S @ M)                                        # sommes de similarités entre vidéos

    def gap(idx: np.ndarray) -> tuple[float, float, float]:
        n = len(idx)
        sub = S[np.ix_(idx, idx)]
        w = (sub.sum() - np.trace(sub)) / (n * (n - 1))
        out = (row[idx].sum() - (sub.sum() - np.trace(sub))) / (n * (N - n))
        return w, out, w - out

    null = {}
    for n in sorted(set(int(c) for c in cnt if c >= 2)):
        null[n] = np.array([gap(rng.choice(N, n, replace=False))[2] for _ in range(n_perm)])
    rows = []
    for k, v in enumerate(uv):
        idx = np.flatnonzero(vinv == k)
        n = len(idx)
        if n < 2:
            continue
        w, out, g = gap(idx)
        sub = S[np.ix_(idx, idx)]
        cross = blocks[idx][:, None] != blocks[idx][None, :]
        w_cross = sub[cross].mean() if cross.any() else np.nan
        others = np.flatnonzero(np.arange(len(uv)) != k)
        between = VS[k, others] / (n * cnt[others])
        j = others[np.argmax(between)]
        a = mean_dist[idx, k]
        b = np.min(np.delete(mean_dist[idx], k, axis=1), axis=1)
        sil = np.mean((b - a) / np.maximum(np.maximum(a, b), 1e-12))
        p = (1 + (null[n] >= g).sum()) / (1 + n_perm)
        rows.append({"video": v, "scenes": n, "emissions": len(np.unique(blocks[idx])), "dedans": w, "dehors": out,
                     "ecart": g, "dedans_hors_emission": w_cross, "plus_proche_video": uv[j],
                     "dehors_plus_proche": between.max(), "silhouette": sil, "p": p})
    df = pd.DataFrame(rows)
    df["q"] = bh_qvalues(df["p"].to_numpy())
    return df


def plot_per_video(res: dict, path: Path) -> None:
    """Une ligne par features : pour chaque vidéo, similarité de ses scènes entre elles (bleu) et avec les autres
    vidéos (gris), vidéos triées par écart ; point plein = significatif après correction (q < 0,05)."""
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                         "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig, axes = plt.subplots(len(res), 1, figsize=(7.2, 2.4 * len(res)), squeeze=False)
    blue, grey = COLORS["même vidéo, autre émission"], COLORS["vidéos différentes"]
    for ax, (feat, df) in zip(axes[:, 0], res.items()):
        d = df.sort_values("ecart").reset_index(drop=True)
        x = np.arange(len(d))
        sig = (d["q"] < 0.05).to_numpy()
        ax.vlines(x, d["dehors"], d["dedans"], color="#cccccc", lw=0.8, zorder=1)
        ax.scatter(x, d["dehors"], s=10, color=grey, zorder=2, label="avec les scènes des autres vidéos")
        ax.scatter(x[sig], d["dedans"][sig], s=12, color=blue, zorder=3,
                   label="entre scènes de la vidéo (différence significative)")
        ax.scatter(x[~sig], d["dedans"][~sig], s=12, facecolor="white", edgecolor=blue, lw=0.8, zorder=3,
                   label="entre scènes de la vidéo (non significative)")
        ax.set_xticks([])
        ax.set_xlim(-1, len(d))
        ax.set_xlabel(f"{len(d)} vidéos, triées de la moins distincte à la plus distincte")
        ax.set_ylabel("Similarité moyenne")
        ax.set_title(f"{FEAT_NAMES.get(feat, feat).replace(chr(10), ' ')} : {int(sig.sum())} vidéos sur {len(d)} "
                     f"ont des scènes nettement plus semblables entre elles qu'avec les autres vidéos")
        ax.margins(y=0.08)
    axes[0, 0].legend(loc="upper left", markerscale=1.3, handletextpad=0.3)
    fig.tight_layout(h_pad=1.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def cluster_analysis(X: np.ndarray, vids: np.ndarray, blocks: np.ndarray, k: int | None, n_perm: int,
                     seed: int, min_block: int = 3) -> dict:
    """Clustering sans étiquettes : les scènes d'une même vidéo se retrouvent-elles toutes seules ensemble ?
    X est déjà normalisé (norme 1), donc les k-moyennes regroupent par similarité cosinus.
    1. Scènes : k-moyennes avec k = nombre de vidéos.
       - accord clusters / vidéos : information mutuelle normalisée (NMI, 0 = aucun lien, 1 = chaque vidéo est
         exactement un cluster) et ARI (0 = hasard) ; descriptif, comparé à l'accord clusters / émissions ;
       - test : part des paires de scènes dans le même cluster, pour « même vidéo, autre émission » contre
         « vidéos différentes » ; test de permutation des émissions entre vidéos (comme en section 2).
    2. Émissions d'au moins min_block scènes, résumées par la moyenne de leurs scènes, puis regroupées : deux
       émissions DIFFÉRENTES d'une même vidéo tombent-elles dans le même cluster ? (chaque émission compte pour un ;
       les toutes petites émissions sont écartées : une scène sans titre isolée de son émission ferait croire à un
       lien entre émissions)"""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    rng = np.random.default_rng(seed)
    n_vid = len(np.unique(vids))
    k = min(k or n_vid, len(X) - 1)

    # 1. Scènes
    cl = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
    same_cl = (cl[:, None] == cl[None, :]).astype(float)
    rates = {c: same_cl[m].mean() for c, m in pair_masks(blocks, vids).items()}
    pt = permutation_test(same_cl, blocks, vids, n_perm, seed)
    tab = pd.crosstab(vids, cl)
    main_share = tab.max(axis=1) / tab.sum(axis=1)       # part des scènes d'une vidéo dans son cluster principal

    # 2. Émissions (au moins min_block scènes)
    sizes = pd.Series(blocks).value_counts()
    ub = np.array(sorted(sizes[sizes >= min_block].index))
    co_same = co_diff = p_co = np.nan
    null_co = np.array([np.nan])
    n_pairs = 0
    if len(ub) > 2:
        bvid = np.array([pd.Series(vids[blocks == b]).mode().iloc[0] for b in ub])
        Xb = np.vstack([X[blocks == b].mean(axis=0) for b in ub])
        Xb /= np.linalg.norm(Xb, axis=1, keepdims=True) + 1e-12
        clb = KMeans(n_clusters=min(k, len(ub) - 1), n_init=10, random_state=seed).fit_predict(Xb)
        same_b = clb[:, None] == clb[None, :]
        upper = np.triu(np.ones_like(same_b, dtype=bool), k=1)

        def co(bv: np.ndarray) -> tuple[float, float]:
            sv = (bv[:, None] == bv[None, :]) & upper
            dv = (bv[:, None] != bv[None, :]) & upper
            return (same_b[sv].mean() if sv.any() else np.nan), same_b[dv].mean()

        co_same, co_diff = co(bvid)
        n_pairs = int(((bvid[:, None] == bvid[None, :]) & upper).sum())
        if n_pairs:
            null_co = np.array([co(rng.permutation(bvid))[0] for _ in range(n_perm)])
            p_co = (1 + (null_co >= co_same).sum()) / (1 + n_perm)
    return {"k": k, "nmi": normalized_mutual_info_score(vids, cl), "ari": adjusted_rand_score(vids, cl),
            "nmi_emissions": normalized_mutual_info_score(blocks, cl), "rates": rates, "perm": pt,
            "table": tab, "main_share": main_share, "co_same": co_same, "co_diff": co_diff, "null_co": null_co,
            "p_co": p_co, "n_emission_pairs": n_pairs, "n_emissions": len(ub), "min_block": min_block}


def plot_clusters(res: dict, path: Path, n_perm: int) -> None:
    """Ligne 1 : tableau vidéos × clusters (part des scènes de chaque vidéo dans chaque cluster), vidéos et clusters
    rangés pour que chaque vidéo soit en face de son cluster principal : une diagonale nette = les vidéos se
    regroupent toutes seules. Ligne 2 : part des paires de scènes qui tombent dans le même cluster."""
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.titlelocation": "left", "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
    n = len(res)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 6.2), squeeze=False, gridspec_kw={"height_ratios": [2.2, 1]})
    blue, grey = COLORS["même vidéo, autre émission"], COLORS["vidéos différentes"]
    for j, (feat, r) in enumerate(res.items()):
        name = FEAT_NAMES.get(feat, feat).replace("\n", " ")
        share = r["table"].div(r["table"].sum(axis=1), axis=0)
        main = share.idxmax(axis=1)
        col_order = list(dict.fromkeys(main.sort_values(kind="stable").tolist()))
        col_order += [c for c in share.columns if c not in col_order]
        row_order = sorted(share.index, key=lambda v: (col_order.index(main[v]), -share.loc[v].max()))
        ax = axes[0, j]
        im = ax.imshow(share.loc[row_order, col_order].to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1,
                       interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(f"{r['k']} clusters trouvés sans étiquettes")
        ax.set_ylabel(f"{share.shape[0]} vidéos")
        ax.set_title(f"{name}\naccord clusters / vidéos : NMI {r['nmi']:.2f}")
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax = axes[1, j]
        vals = [100 * r["rates"][c] for c in CATS]
        ax.bar(range(3), vals, 0.6, color=[COLORS[c] for c in CATS])
        for i, v in enumerate(vals):
            ax.text(i, v + 1, f"{v:.0f} %", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(3), ["même\némission", "même vidéo,\nautre émission", "vidéos\ndifférentes"])
        ax.set_ylim(0, max(vals) * 1.3 + 3)
        ax.set_ylabel("Paires de scènes\ndans le même cluster (%)")
        ax.text(1, vals[1] + 0.12 * max(vals) + 3, fr_p(fmt_p(r["perm"]["p_sim"], n_perm)), ha="center",
                va="bottom", fontsize=7, color="#555555")
    cb = fig.colorbar(im, ax=list(axes[0]), fraction=0.025, pad=0.02)
    cb.set_label("Part des scènes de la vidéo\ndans ce cluster")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", type=Path, default=Path("processed/features"))
    ap.add_argument("--features", nargs="+", default=["clip_ViT-B-16", "basic"])
    ap.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    ap.add_argument("--labels", type=Path, default=Path("processed/scene_labels.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--permutations", type=int, default=1000, help="Mélanges pour le test de permutation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clusters", type=int, default=None,
                    help="Nombre de clusters pour la section 5 (par défaut : le nombre de vidéos)")
    args = ap.parse_args()

    # Étiquettes (mêmes règles que l'entraînement), vidéos et blocs par émission
    labels, tags = load_labels(SimpleNamespace(labels=args.labels, manifest=args.manifest, min_videos=4,
                                               min_scenes=15, out_dir=None))
    if "fichier" not in labels:
        man = pd.read_csv(args.manifest, encoding="utf-8-sig", usecols=["scene_uid", "fichier"])
        labels = labels.merge(man, on="scene_uid", how="left")
    labels = labels.drop_duplicates("scene_uid").set_index("scene_uid")
    uids = labels.index.to_numpy()
    blocks = emission_blocks(uids, args.manifest)
    vids = video_groups(labels["fichier"])

    # 1. Structure des titres
    print("\n=== 1. Structure : émissions par vidéo ===")
    df = pd.DataFrame({"video": vids, "block": blocks})
    per_vid = df.groupby("video").agg(scenes=("block", "size"), emissions=("block", "nunique"),
                                      plus_grosse=("block", lambda b: b.value_counts().iloc[0]))
    per_vid["part_plus_grosse"] = per_vid["plus_grosse"] / per_vid["scenes"]
    block_sizes = df["block"].value_counts()
    seules = int((block_sizes == 1).sum())
    multi_vid = int((df.groupby("block")["video"].nunique() > 1).sum())
    print(f"  {len(per_vid)} vidéos (doubles regroupés), {df['block'].nunique()} émissions (blocs)")
    print(f"  émissions par vidéo : médiane {per_vid['emissions'].median():.0f} "
          f"(min {per_vid['emissions'].min()}, max {per_vid['emissions'].max()})")
    print(f"  part de la plus grosse émission dans sa vidéo : médiane {100 * per_vid['part_plus_grosse'].median():.0f} %")
    print(f"  vidéos faites d'une seule émission : {int((per_vid['emissions'] == 1).sum())}")
    print(f"  scènes seules (aucun lien de titre / métadonnées / description) : {seules}")
    print(f"  émissions présentes dans plusieurs vidéos : {multi_vid}")

    masks = pair_masks(blocks, vids)
    rows = []

    # 0. Réponse rapide : les scènes d'une même vidéo ont-elles un lien entre elles ?
    print("\n=== 0. Réponse rapide : deux scènes d'une même vidéo se ressemblent-elles plus que deux scènes au hasard ? ===")
    upper = np.triu(np.ones((len(uids), len(uids)), dtype=bool), k=1)
    same_vid = (vids[:, None] == vids[None, :]) & upper
    other_vid = (vids[:, None] != vids[None, :]) & upper
    for feat in args.features:
        path = args.features_dir / f"{feat}.npz"
        if not path.exists():
            continue
        F = load_npz(path)
        pos = pd.Index(F["scene_uids"]).get_indexer(uids)
        ok = pos >= 0
        S = cosine_matrix(F["scene_mean"][pos[ok]], standardize=not F["meta"].get("l2_normalized", False))
        sv, ov = S[same_vid[np.ix_(ok, ok)]], S[other_vid[np.ix_(ok, ok)]]
        # plus proche voisin (n'importe où) : dans la même vidéo ?
        S2 = S.copy()
        np.fill_diagonal(S2, -np.inf)
        nn = S2.argmax(axis=1)
        v = vids[ok]
        obs = (v[nn] == v).mean()
        n_same = pd.Series(v).map(pd.Series(v).value_counts()).to_numpy() - 1
        chance = (n_same / (len(v) - 1)).mean()
        print(f"  [{feat}] similarité moyenne : même vidéo {sv.mean():.3f}, vidéos différentes {ov.mean():.3f} "
              f"(écart {(sv.mean() - ov.mean()) / ov.std():+.2f} écart-type)")
        print(f"  [{feat}] la scène la plus ressemblante est dans la même vidéo pour {100 * obs:.0f} % des scènes "
              f"(hasard : {100 * chance:.0f} %, soit {obs / chance:.1f} fois plus)")
    print("  -> Si c'est proche du hasard : les scènes d'une vidéo n'ont pas de lien, on peut les séparer.")
    print("     Si c'est bien au-dessus : elles se ressemblent ; la suite dit si c'est seulement à cause des émissions.")
    print("\n=== 2. Ressemblance visuelle des paires de scènes (similarité cosinus) ===")
    sims, perm, tests, nn_fig, per_video, clusters = {}, {}, [], {}, {}, {}
    for feat in args.features:
        path = args.features_dir / f"{feat}.npz"
        if not path.exists():
            print(f"  [{feat}] absent, ignoré")
            continue
        F = load_npz(path)
        pos = pd.Index(F["scene_uids"]).get_indexer(uids)
        ok = pos >= 0
        if not ok.all():
            print(f"  [{feat}] {int((~ok).sum())} scènes sans features, ignorées")
        S = cosine_matrix(F["scene_mean"][pos[ok]], standardize=not F["meta"].get("l2_normalized", False))
        m = {c: v[np.ix_(ok, ok)] for c, v in masks.items()}
        diff = S[m["vidéos différentes"]]
        sims[feat] = {c: S[m[c]] for c in CATS}
        print(f"  [{feat}]")
        for c in CATS:
            v = S[m[c]]
            effect = (v.mean() - diff.mean()) / diff.std()
            print(f"    {c:<28} {len(v):>8} paires   moyenne {v.mean():.3f}   "
                  f"(écart avec vidéos différentes : {effect:+.2f} écart-type)")
            rows.append({"mesure": f"similarité {feat}", "categorie": c, "paires": len(v), "moyenne": v.mean(),
                         "ecart_en_ecart_type": effect})
        obs, exp, n = nearest_neighbour_test(S, blocks[ok], vids[ok])
        print(f"    plus proche voisin hors émission dans la même vidéo : {100 * obs:.0f} % des scènes "
              f"(hasard : {100 * exp:.0f} %, soit {obs / exp:.1f} fois plus ; {n} scènes testées)")
        rows.append({"mesure": f"plus proche voisin {feat}", "categorie": "même vidéo, autre émission",
                     "paires": n, "moyenne": obs, "ecart_en_ecart_type": np.nan, "hasard": exp})
        pt = permutation_test(S, blocks[ok], vids[ok], args.permutations, args.seed)
        perm[feat] = pt
        nn_fig[feat] = (obs, exp, fmt_p(pt["p_nn"], args.permutations))
        print(f"    test de permutation ({args.permutations} mélanges des émissions entre vidéos) :")
        print(f"      écart de similarité observé {pt['T_sim']:+.3f}, si aucun lien {pt['null_sim'].mean():+.3f} "
              f"± {pt['null_sim'].std():.3f} -> {fmt_p(pt['p_sim'], args.permutations)}")
        print(f"      voisin dans la même vidéo observé {100 * pt['T_nn']:.1f} %, si aucun lien "
              f"{100 * pt['null_nn'].mean():.1f} % ± {100 * pt['null_nn'].std():.1f} -> "
              f"{fmt_p(pt['p_nn'], args.permutations)}")
        clusters[feat] = cluster_analysis(prep_features(F["scene_mean"][pos[ok]],
                                                        not F["meta"].get("l2_normalized", False)),
                                          vids[ok], blocks[ok], args.clusters, args.permutations, args.seed)
        pv = per_video_tests(S, vids[ok], blocks[ok], args.permutations, args.seed)
        pv.insert(0, "features", feat)
        per_video[feat] = pv
        tests += [{"test": f"permutation {feat}", "A": "écart de similarité (même vidéo autre émission - vidéos "
                   "différentes)", "observe": pt["T_sim"], "si_aucun_lien": pt["null_sim"].mean(), "p": pt["p_sim"]},
                  {"test": f"permutation {feat}", "A": "plus proche voisin hors émission dans la même vidéo",
                   "observe": pt["T_nn"], "si_aucun_lien": pt["null_nn"].mean(), "p": pt["p_nn"]}]

    # 3. Ressemblance des étiquettes
    print("\n=== 3. Ressemblance des étiquettes (indice de Jaccard entre ensembles d'étiquettes) ===")
    Y = labels[tags].to_numpy().astype(np.int32)
    inter = Y @ Y.T
    n_lab = Y.sum(axis=1)
    union = n_lab[:, None] + n_lab[None, :] - inter
    J = np.divide(inter, union, out=np.zeros(inter.shape), where=union > 0)
    jac_fig = {}
    for c in CATS:
        v = J[masks[c]]
        jac_fig[c] = v.mean()
        print(f"    {c:<28} moyenne {v.mean():.3f}")
        rows.append({"mesure": "Jaccard des étiquettes", "categorie": c, "paires": len(v), "moyenne": v.mean()})
    j_vid, j_diff = J[masks["même vidéo, autre émission"]].mean(), J[masks["vidéos différentes"]].mean()
    pj = permutation_test(J, blocks, vids, args.permutations, args.seed)
    print(f"    test de permutation : écart observé {pj['T_sim']:+.3f}, si aucun lien {pj['null_sim'].mean():+.3f} "
          f"± {pj['null_sim'].std():.3f} -> {fmt_p(pj['p_sim'], args.permutations)}")
    tests.append({"test": "permutation étiquettes", "A": "écart de Jaccard des étiquettes (même vidéo autre émission - "
                  "vidéos différentes)", "observe": pj["T_sim"], "si_aucun_lien": pj["null_sim"].mean(), "p": pj["p_sim"]})

    # 4. Vidéo par vidéo
    print("\n=== 4. Vidéo par vidéo : les scènes d'une vidéo sont-elles différentes de celles des autres vidéos ? ===")
    print("  (pour chaque vidéo : similarité de ses scènes entre elles contre avec les scènes des autres vidéos ;")
    print("   test de permutation contre des groupes de scènes tirés au hasard de même taille ; q = p corrigée")
    print("   pour le nombre de vidéos testées, Benjamini-Hochberg ; silhouette > 0 = ses scènes sont plus proches")
    print("   entre elles que de la vidéo la plus ressemblante)")
    for feat, pv in per_video.items():
        n = len(pv)
        sig = int((pv["q"] < 0.05).sum())
        sil = int((pv["silhouette"] > 0).sum())
        multi = pv[pv["emissions"] > 1]
        print(f"  [{feat}] {n} vidéos testées (au moins 2 scènes)")
        print(f"    plus semblables entre elles qu'avec les autres vidéos (q < 0,05) : {sig}/{n} vidéos")
        print(f"    silhouette > 0 (plus proches entre elles que de la vidéo la plus ressemblante) : {sil}/{n} vidéos "
              f"(médiane {pv['silhouette'].median():+.2f})")
        if len(multi):
            hors = (multi["dedans_hors_emission"] > multi["dehors"]).sum()
            print(f"    vidéos à plusieurs émissions : {hors}/{len(multi)} ont des émissions différentes qui se "
                  f"ressemblent plus entre elles qu'avec les autres vidéos")
        low = pv.sort_values("silhouette").head(5)
        print("    les 5 vidéos les moins distinctes (vidéo -> vidéo la plus ressemblante) :")
        for r in low.itertuples():
            print(f"      vidéo {r.video:<4} ({r.scenes} scènes, {r.emissions} émission(s)) -> vidéo {r.plus_proche_video:<4}"
                  f" silhouette {r.silhouette:+.2f}, écart {r.ecart:+.3f}, q = {r.q:.3f}")
    if per_video:
        pd.concat(per_video.values()).round(4).to_csv(args.out_dir / "video_par_video.csv", index=False,
                                                      encoding="utf-8-sig")
        plot_per_video(per_video, args.out_dir / "video_par_video.png")

    # 5. Clustering
    print("\n=== 5. Clustering sans étiquettes : les scènes d'une même vidéo se regroupent-elles toutes seules ? ===")
    print("  (k-moyennes avec autant de clusters que de vidéos ; NMI : 0 = clusters sans lien avec les vidéos,")
    print("   1 = chaque vidéo forme exactement un cluster ; tests de permutation : émissions redistribuées entre vidéos)")
    for feat, r in clusters.items():
        pt = r["perm"]
        print(f"  [{feat}] {r['k']} clusters")
        print(f"    accord clusters / vidéos : NMI {r['nmi']:.3f}, ARI {r['ari']:.3f} "
              f"(clusters / émissions : NMI {r['nmi_emissions']:.3f})")
        print(f"    part des scènes d'une vidéo dans son cluster principal : médiane "
              f"{100 * r['main_share'].median():.0f} % ; {int((r['main_share'] >= 0.5).sum())}/{len(r['main_share'])} "
              f"vidéos ont au moins la moitié de leurs scènes dans un même cluster")
        print("    paires de scènes dans le même cluster : " + ", ".join(
            f"{c} {100 * v:.1f} %" for c, v in r["rates"].items()))
        print(f"    test de permutation (même vidéo, autre émission contre vidéos différentes) : écart observé "
              f"{100 * pt['T_sim']:+.1f} points, si aucun lien {100 * pt['null_sim'].mean():+.1f} ± "
              f"{100 * pt['null_sim'].std():.1f} -> {fmt_p(pt['p_sim'], args.permutations)}")
        if r["n_emission_pairs"]:
            print(f"    émissions d'au moins {r['min_block']} scènes ({r['n_emissions']}), résumées par leur moyenne : "
                  f"deux émissions DIFFÉRENTES d'une même vidéo sont dans le même cluster {100 * r['co_same']:.0f} % "
                  f"du temps, contre {100 * r['co_diff']:.0f} % pour deux émissions de vidéos différentes "
                  f"(hasard {100 * np.nanmean(r['null_co']):.0f} %, {fmt_p(r['p_co'], args.permutations)} ; "
                  f"{r['n_emission_pairs']} paires)")
        tests += [{"test": f"clustering {feat}", "A": "paires de scènes dans le même cluster (même vidéo autre "
                   "émission - vidéos différentes)", "observe": pt["T_sim"], "si_aucun_lien": pt["null_sim"].mean(),
                   "p": pt["p_sim"]},
                  {"test": f"clustering {feat}", "A": f"émissions (>= {r['min_block']} scènes) d'une même vidéo dans "
                   "le même cluster", "observe": r["co_same"], "si_aucun_lien": np.nanmean(r["null_co"]),
                   "p": r["p_co"]}]
    if clusters:
        plot_clusters(clusters, args.out_dir / "clustering.png", args.permutations)

    # Verdict
    print("\n=== Verdict ===")
    for feat, s in sims.items():
        d = s["vidéos différentes"]
        eff = (s["même vidéo, autre émission"].mean() - d.mean()) / d.std()
        nn = [r for r in rows if r["mesure"] == f"plus proche voisin {feat}"][0]
        ratio = nn["moyenne"] / nn["hasard"]
        pt = perm.get(feat)
        significant = pt is None or min(pt["p_sim"], pt["p_nn"]) < 0.05     # sans test : on suit la taille d'effet
        if not significant or (eff < 0.2 and ratio < 1.5):
            txt = ("confirmé : en dehors d'une même émission, les scènes d'une même vidéo ne se ressemblent pas plus "
                   "que des scènes de vidéos différentes" + (" (différence non significative)" if not significant else ""))
        elif eff < 0.5 and ratio < 2.5:
            txt = "en partie : ressemblance significative mais faible entre scènes d'une même vidéo, hors émission"
        else:
            txt = ("non confirmé : les scènes d'une même vidéo se ressemblent nettement et significativement, même "
                   "entre émissions différentes (même plateau, même époque, même allure de cassette)")
        sig = (f" ; test de permutation : {fmt_p(pt['p_sim'], pt['n_perm'])} (similarité), "
               f"{fmt_p(pt['p_nn'], pt['n_perm'])} (voisin)" if pt else "")
        print(f"  [{feat}] écart {eff:+.2f} écart-type, voisin {ratio:.1f}x le hasard{sig}\n      -> {txt}")
    print(f"  Étiquettes : même vidéo / autre émission {j_vid:.3f} contre {j_diff:.3f} entre vidéos différentes -> "
          + ("cassettes thématiques (des émissions différentes d'une même cassette parlent du même sujet)"
             if j_vid > 1.5 * j_diff and pj["p_sim"] < 0.05 else "pas de thème commun marqué au sein d'une vidéo")
          + f" ({fmt_p(pj['p_sim'], args.permutations)})")

    # Figure : plus proche voisin (a) et étiquettes en commun (b)
    plot_summary(nn_fig, jac_fig, fmt_p(pj["p_sim"], args.permutations), args.out_dir / "video_structure.png")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(args.out_dir / "video_structure.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(tests).to_csv(args.out_dir / "significance_tests.csv", index=False, encoding="utf-8-sig")
    print(f"\n[OK] -> {args.out_dir / 'video_structure.png'}, video_structure.csv, significance_tests.csv, "
          f"video_par_video.png, video_par_video.csv, clustering.png")


if __name__ == "__main__":
    main()
