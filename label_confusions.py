"""
Avec quoi le modèle confond-il une étiquette ? Par défaut : les scènes de conférence sont-elles prédites « interview » ?

Lit les prédictions hors-pli enregistrées par train_classifiers.py (results/oof_predictions.npz : chaque scène prédite
par un modèle qui ne l'a jamais vue) pour le meilleur modèle de results/metrics_summary.csv, et affiche, pour les
scènes qui ont vraiment l'étiquette --label :
  - combien ont AUSSI l'étiquette --other dans les annotations (les deux étiquettes se recouvrent déjà) ;
  - parmi les autres : la part prédite --label, prédite --other, les deux, ou aucune (avec les seuils réglés) ;
  - la part où le modèle donne une probabilité plus haute à --other qu'à --label ;
  - les étiquettes le plus souvent prédites à la place sur les scènes ratées.
Puis un verdict : si la majorité des scènes de --label sont prises pour --other, les deux sont visuellement
indiscernables pour le modèle, et il vaut mieux les réunir (MERGE_TALKING = True dans train_classifiers.py
et train_classifiers_kfold.py, ou option --merge-talking).

Exemples :
  python label_confusions.py
  python label_confusions.py --label "plateau TV" --other "salle de conférence"
  python label_confusions.py --results results_kfold_emission
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def find_tag(tags: list[str], name: str) -> int:
    hits = [i for i, t in enumerate(tags) if name.lower() in t.lower()]
    if not hits:
        sys.exit(f"[ERREUR] Aucune étiquette ne contient « {name} ». Étiquettes : {tags}")
    exact = [i for i in hits if tags[i].lower() == name.lower()]
    return (exact or hits)[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="conférence", help="Étiquette étudiée (un morceau du nom suffit)")
    ap.add_argument("--other", default="interview", help="Étiquette avec laquelle on soupçonne une confusion")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--features", default=None, help="Défaut : le meilleur modèle de metrics_summary.csv")
    ap.add_argument("--classifier", default=None)
    args = ap.parse_args()

    if args.features is None or args.classifier is None:
        s = pd.read_csv(args.results / "metrics_summary.csv")
        s = s[s["classifier"] != "prior"].sort_values("mAP", ascending=False).iloc[0]
        args.features = args.features or s["features"]
        args.classifier = args.classifier or s["classifier"]
    z = np.load(args.results / "oof_predictions.npz")
    tags = [str(t) for t in z["tags"]]
    key = f"{args.features}__{args.classifier}"
    if key not in z.files:
        sys.exit(f"[ERREUR] Pas de prédictions pour {key} dans {args.results}/oof_predictions.npz.")
    Y, P = z[f"{args.features}__Y"], z[key]
    pred = z[f"{key}__pred"] if f"{key}__pred" in z.files else (P >= 0.5).astype(int)
    seuils = "seuils réglés" if f"{key}__pred" in z.files else "seuil 0,5 (ancien fichier sans seuils réglés)"
    a, b = find_tag(tags, args.label), find_tag(tags, args.other)
    A, B = tags[a], tags[b]

    true_a = Y[:, a] == 1
    both_true = true_a & (Y[:, b] == 1)
    only_a = true_a & (Y[:, b] == 0)
    n, n_only = int(true_a.sum()), int(only_a.sum())
    pa, pb = pred[only_a, a] == 1, pred[only_a, b] == 1

    print(f"\nModèle : {args.features} + {args.classifier}  ({args.results}, {seuils})")
    print(f"Étiquette étudiée : « {A} »   comparée à : « {B} »\n")
    print(f"  {n} scènes ont vraiment « {A} »")
    print(f"    dont {int(both_true.sum())} ({100 * both_true.sum() / max(n, 1):.0f} %) ont AUSSI « {B} » dans les annotations")
    print(f"    et {n_only} ne l'ont pas : sur celles-ci, le modèle prédit")
    for txt, m in [(f"« {A} » seulement (juste)", pa & ~pb), (f"« {B} » seulement (confusion)", ~pa & pb),
                   ("les deux", pa & pb), ("ni l'une ni l'autre", ~pa & ~pb)]:
        print(f"      {txt:<52} {int(m.sum()):>4}  ({100 * m.mean():.0f} %)" if n_only else "")
    higher = (P[only_a, b] > P[only_a, a]).mean() if n_only else np.nan
    print(f"    probabilité de « {B} » plus haute que celle de « {A} » : {100 * higher:.0f} % de ces scènes")

    # Ce que le modèle prédit à la place, sur les scènes de A qu'il rate
    missed = true_a & (pred[:, a] == 0)
    if missed.any():
        counts = pred[missed].sum(axis=0)
        top = [(tags[j], int(counts[j])) for j in np.argsort(-counts) if counts[j] > 0 and j != a][:5]
        print(f"\n  Sur les {int(missed.sum())} scènes de « {A} » ratées, étiquettes prédites à la place :")
        for t, c in top:
            print(f"    {c:>4}  {t}")

    # Sens inverse : les scènes de B sont-elles prises pour A ?
    only_b = (Y[:, b] == 1) & (Y[:, a] == 0)
    if only_b.any():
        print(f"\n  Sens inverse : sur {int(only_b.sum())} scènes « {B} » sans « {A} », "
              f"{100 * (pred[only_b, a] == 1).mean():.0f} % sont prédites « {A} ».")

    confused = (~pa & pb).mean() if n_only else 0
    print("\n  Verdict : ", end="")
    if confused > 0.5:
        print(f"la majorité ({100 * confused:.0f} %) des scènes « {A} » sont prises pour « {B} » : pour le modèle, les deux "
              f"se ressemblent trop. Les réunir (MERGE_TALKING = True ou --merge-talking) est raisonnable.")
    elif confused > 0.25:
        print(f"confusion fréquente ({100 * confused:.0f} %) mais pas majoritaire : réunir les deux est défendable, "
              f"les garder séparées aussi. Regarder quelques scènes confondues avant de décider.")
    else:
        print(f"confusion limitée ({100 * confused:.0f} %) : la faiblesse de « {A} » vient d'ailleurs "
              f"(étiquette bruitée, scènes très variées). Ne pas réunir ; regarder les scènes ratées.")


if __name__ == "__main__":
    main()
