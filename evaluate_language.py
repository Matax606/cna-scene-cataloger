"""Compare Whisper's language guesses (language_id.py) with the archivists' labels
(weak_labels.py).

Reports two versions of the prediction side by side:
  - restricted   (lang_pred): only the archive's languages (+ out-of-set escape hatch)
  - unrestricted (lang_raw) : Whisper's raw answer among its ~100 languages

Two scores for each:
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


def per_language(single: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    for lang in sorted(single["lang_all"].unique()):
        tp = ((single[col] == lang) & (single["lang_all"] == lang)).sum()
        fp = ((single[col] == lang) & (single["lang_all"] != lang)).sum()
        fn = ((single[col] != lang) & (single["lang_all"] == lang)).sum()
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"lang": lang, "n": int(tp + fn), "precision": prec, "recall": rec, "F1": f1})
    return pd.DataFrame(rows).set_index("lang")


def main(args) -> None:
    pred = pd.read_csv(args.pred, encoding="utf-8-sig")
    if "lang_raw" not in pred.columns:
        raise SystemExit("[ERROR] This file comes from the old language_id.py. Rerun it first.")
    wl = pd.read_csv(args.weak_labels, encoding="utf-8-sig")
    df = pred.merge(wl, on=["scene_uid", "fichier"])
    if args.split:
        df = df[df["split"] == args.split]

    lab = df[df["has_lang_label"]].copy()
    for c in ["lang_all", "lang_pred", "lang_raw"]:
        lab[c] = lab[c].fillna("")
    no_speech = lab["lang_pred"] == ""
    print(f"Scenes with a language label{' (' + args.split + ' split)' if args.split else ''}: {len(lab)}")
    print(f"  ...where Whisper found no speech: {int(no_speech.sum())}")
    lab = lab[~no_speech]
    single = lab[lab["n_langs"] == 1]

    versions = {"restricted": "lang_pred", "unrestricted": "lang_raw"}

    # ---- summary table: both versions side by side ----
    summary = {}
    for name, col in versions.items():
        hit = [p in set(t.split("|")) for p, t in zip(lab[col], lab["lang_all"])]
        scores = per_language(single, col)
        summary[name] = {
            "lenient acc": sum(hit) / max(len(lab), 1),
            "strict acc": (single[col] == single["lang_all"]).mean(),
            "macro-F1": scores["F1"].mean(),
            "errors (strict)": int((single[col] != single["lang_all"]).sum()),
        }
    majority = single["lang_all"].value_counts().idxmax()
    print(f"\nSingle-language scenes: {len(single)}   |   all labelled scenes: {len(lab)}")
    print(f"Baseline 'always {majority}': {(single['lang_all'] == majority).mean():.1%}\n")
    print(pd.DataFrame(summary).T.to_string(
        formatters={"lenient acc": "{:.1%}".format, "strict acc": "{:.1%}".format,
                    "macro-F1": "{:.2f}".format, "errors (strict)": "{:.0f}".format}))

    if "out_of_set" in lab.columns:
        print(f"\nOut-of-set escapes (Whisper very sure of another language): "
              f"{int(lab['out_of_set'].fillna(False).astype(bool).sum())}")

    # ---- details for the restricted version (the one we use) ----
    col = "lang_pred"
    print("\nPer-language scores, restricted (single-language scenes):")
    scores = per_language(single, col)
    print(scores.round(2).to_string())

    print("\nConfusion matrix, restricted (rows = label, columns = prediction):")
    print(pd.crosstab(single["lang_all"], single[col]).to_string())

    fixed = single[(single["lang_raw"] != single["lang_all"]) & (single[col] == single["lang_all"])]
    broken = single[(single["lang_raw"] == single["lang_all"]) & (single[col] != single["lang_all"])]
    print(f"\nRestriction fixed {len(fixed)} scenes and broke {len(broken)}.")

    wrong = single[single[col] != single["lang_all"]]
    wrong_out = Path("processed/language_errors.csv")
    wrong.to_csv(wrong_out, index=False, encoding="utf-8-sig")
    print(f"{len(wrong)} remaining disagreements saved to {wrong_out} (listen to a few!)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pred", type=Path, default=Path("processed/language_id.csv"))
    p.add_argument("--weak-labels", type=Path, default=Path("processed/audio_weak_labels.csv"))
    p.add_argument("--split", choices=["train", "val", "test"], default=None)
    main(p.parse_args())
