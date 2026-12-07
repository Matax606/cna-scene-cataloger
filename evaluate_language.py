"""Compare Whisper's language guesses (language_id.py) with the archivists' labels
(weak_labels.py).

Two scores:
  - lenient: the prediction is one of the languages named in the comment
             (fair for dubbed scenes, where two languages are heard)
  - strict : only single-language scenes, prediction must equal that language
             -> per-language precision / recall / F1 and a confusion matrix

Usage:
    python3 evaluate_language.py
    python3 evaluate_language.py --split test     # report on the test videos only
"""
import argparse
from pathlib import Path

import pandas as pd


def main(args) -> None:
    pred = pd.read_csv(args.pred, encoding="utf-8-sig")
    wl = pd.read_csv(args.weak_labels, encoding="utf-8-sig")
    df = pred.merge(wl, on=["scene_uid", "fichier"])
    if args.split:
        df = df[df["split"] == args.split]

    lab = df[df["has_lang_label"]].copy()
    lab["lang_all"] = lab["lang_all"].fillna("")
    lab["lang_pred"] = lab["lang_pred"].fillna("")
    no_speech = lab["lang_pred"] == ""
    print(f"Scenes with a language label and a prediction attempt: {len(lab)}")
    print(f"  ...where Whisper found no speech: {int(no_speech.sum())}")
    lab = lab[~no_speech]

    # ---- lenient ----
    hit = [p in set(t.split("|")) for p, t in zip(lab["lang_pred"], lab["lang_all"])]
    print(f"\nLenient accuracy (prediction is one of the labelled languages): "
          f"{sum(hit)}/{len(lab)} = {sum(hit) / max(len(lab), 1):.1%}")

    # ---- strict, single-language scenes ----
    single = lab[lab["n_langs"] == 1]
    acc = (single["lang_pred"] == single["lang_all"]).mean()
    print(f"Strict accuracy (single-language scenes):                      "
          f"{(single['lang_pred'] == single['lang_all']).sum()}/{len(single)} = {acc:.1%}")

    # baseline: always answer the most common language
    majority = single["lang_all"].value_counts().idxmax()
    print(f"Baseline 'always {majority}':                                        "
          f"{(single['lang_all'] == majority).mean():.1%}")

    print("\nPer-language scores (single-language scenes):")
    rows = []
    for lang in sorted(single["lang_all"].unique()):
        tp = ((single["lang_pred"] == lang) & (single["lang_all"] == lang)).sum()
        fp = ((single["lang_pred"] == lang) & (single["lang_all"] != lang)).sum()
        fn = ((single["lang_pred"] != lang) & (single["lang_all"] == lang)).sum()
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"lang": lang, "n": int(tp + fn), "precision": prec, "recall": rec, "F1": f1})
    scores = pd.DataFrame(rows).set_index("lang")
    print(scores.round(2).to_string())
    print(f"Macro-F1: {scores['F1'].mean():.2f}")

    print("\nConfusion matrix (rows = label, columns = Whisper):")
    print(pd.crosstab(single["lang_all"], single["lang_pred"]).to_string())

    wrong = single[single["lang_pred"] != single["lang_all"]]
    wrong_out = Path("processed/language_errors.csv")
    wrong.to_csv(wrong_out, index=False, encoding="utf-8-sig")
    print(f"\n{len(wrong)} disagreements saved to {wrong_out} (listen to a few!)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pred", type=Path, default=Path("processed/language_id.csv"))
    p.add_argument("--weak-labels", type=Path, default=Path("processed/audio_weak_labels.csv"))
    p.add_argument("--split", choices=["train", "val", "test"], default=None)
    main(p.parse_args())
