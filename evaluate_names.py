"""Does the vocabulary list help? Compare transcription runs (e.g. 'base' vs 'vocab').

1. Name recall (val + test scenes only, the list was built from train):
   for every person named in a scene's comment, does the transcript mention them?
   A name counts as found if its surname appears in the transcript
     - exact : same spelling (accents/case ignored)            "Nicollier" == "nicollier"
     - fuzzy : close spelling (similarity >= --fuzzy, default 0.8) "Messerschmied" ~ "Messerschmid"
   Only capitalised transcript words are compared (Whisper capitalises names), so the
   word "young" doesn't count as the astronaut John Young.
   Reported separately for people IN the vocabulary list and NOT in it: the second group
   is the honest test of what happens with new videos.

   Note: absolute recall is limited because many people are named in the comment (often
   from an on-screen caption) but never named out loud. Compare the runs, not the 100%.

2. Safety check (did the list make Whisper invent words?):
   list words that appear in a transcript although the scene's comment does not mention
   them, counted overall and in credits / "sans commentaire" scenes, where nobody should
   be naming people.

Usage:
    python3 evaluate_names.py                       # compares --runs base vocab
    python3 evaluate_names.py --runs base vocab --show 10
"""
import argparse
import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from build_vocabulary import DOMAIN_TERMS, extract_persons, normalise, short_name, surname

RE_WORD = re.compile(r"[\wÀ-ÿ][\w\-À-ÿ’']*")


def transcript_words(text: str) -> list[str]:
    """Capitalised words + joined neighbouring pairs ('Chang Diaz' -> 'chang-diaz', 'changdiaz')."""
    words = RE_WORD.findall(text if isinstance(text, str) else "")
    caps = [w for w in words if w[0].isupper()]
    out = [normalise(w) for w in caps]
    for a, b in zip(words, words[1:]):
        if a[0].isupper():
            out += [normalise(a + "-" + b), normalise(a + b)]
    return out


def match(name: str, words: list[str], fuzzy: float) -> tuple[bool, bool]:
    target = normalise(surname(name))
    exact = target in words
    if exact:
        return True, True
    best = max((SequenceMatcher(None, target, w).ratio() for w in words), default=0.0)
    return False, best >= fuzzy


def main(args) -> None:
    man = pd.read_csv(args.manifest, encoding="utf-8-sig")[["scene_uid", "split", "category", "commentaire_fr"]]
    vocab = [v.strip() for v in args.vocabulary.read_text(encoding="utf-8").split(",") if v.strip()]
    vocab_keys = {normalise(short_name(v)) for v in vocab}

    runs = {}
    for tag in args.runs:
        path = Path(f"processed/transcripts_{tag}.csv")
        if not path.exists():
            raise SystemExit(f"[ERROR] {path} not found. Run transcribe.py --tag {tag} first.")
        runs[tag] = pd.read_csv(path, encoding="utf-8-sig")[["scene_uid", "text"]]

    # compare on exactly the same scenes
    common = set.intersection(*(set(r["scene_uid"]) for r in runs.values()))
    print(f"Scenes transcribed in all runs: {len(common)}")

    # ---------- 1. name recall on val + test ----------
    ev = man[man["scene_uid"].isin(common) & man["split"].isin(["val", "test"])].copy()
    ev["people"] = ev["commentaire_fr"].apply(extract_persons)
    ev = ev[ev["people"].str.len() > 0]
    n_names = int(ev["people"].str.len().sum())
    print(f"Val/test scenes whose comment names someone: {len(ev)}  ({n_names} names)\n")

    results, per_name = {}, []
    for tag, r in runs.items():
        text = dict(zip(r["scene_uid"], r["text"]))
        for _, s in ev.iterrows():
            words = transcript_words(text.get(s["scene_uid"], ""))
            for person in s["people"]:
                ex, fz = match(person, words, args.fuzzy)
                per_name.append({"run": tag, "scene_uid": s["scene_uid"], "person": person,
                                 "in_list": normalise(short_name(person)) in vocab_keys,
                                 "exact": ex, "fuzzy": fz})
    pn = pd.DataFrame(per_name)

    table = []
    for tag in runs:
        d = pn[pn["run"] == tag]
        for group, g in [("all", d), ("in list", d[d["in_list"]]), ("not in list", d[~d["in_list"]])]:
            table.append({"run": tag, "people": group, "n": len(g),
                          "exact recall": g["exact"].mean() if len(g) else float("nan"),
                          "fuzzy recall": g["fuzzy"].mean() if len(g) else float("nan")})
    t = pd.DataFrame(table).set_index(["people", "run"]).sort_index()
    print("Name recall (val + test):")
    print(t.to_string(formatters={"exact recall": "{:.1%}".format, "fuzzy recall": "{:.1%}".format}))

    # examples where the runs disagree
    if len(runs) == 2 and args.show:
        a, b = list(runs)
        wide = pn.pivot_table(index=["scene_uid", "person"], columns="run", values="exact", aggfunc="first")
        only_b = wide[(wide[b] == True) & (wide[a] == False)].index.tolist()
        only_a = wide[(wide[a] == True) & (wide[b] == False)].index.tolist()
        print(f"\nFound (exact) only with '{b}': {len(only_b)}   only with '{a}': {len(only_a)}")
        for sid, person in only_b[: args.show]:
            print(f"  +{b}: {person:28s} {sid}")
        for sid, person in only_a[: args.show]:
            print(f"  +{a}: {person:28s} {sid}")

    # ---------- 2. safety check: list words not supported by the comment ----------
    # what to look for in transcripts: full term for missions/terms, surname for people
    keys = {v: normalise(v) if (v in DOMAIN_TERMS or v.startswith("STS-")) else normalise(surname(v))
            for v in vocab}
    credits_mask = man["commentaire_fr"].fillna("").str.contains(
        r"(?i)générique|sans commentaire|sans son")
    credit_ids = set(man.loc[credits_mask, "scene_uid"])
    comments = dict(zip(man["scene_uid"], man["commentaire_fr"].fillna("").map(normalise)))

    print("\nSafety check: list words in transcripts that the scene's comment doesn't mention")
    rows = []
    for tag, r in runs.items():
        r = r[r["scene_uid"].isin(common)]
        unsupported, unsupported_credits, words_credits = 0, 0, 0
        for sid, txt in zip(r["scene_uid"], r["text"].fillna("")):
            ntxt = normalise(txt)
            hits = [v for v, k in keys.items()
                    if re.search(rf"\b{re.escape(k)}\b", ntxt) and k not in comments.get(sid, "")]
            unsupported += len(hits)
            if sid in credit_ids:
                unsupported_credits += len(hits)
                words_credits += len(txt.split())
        rows.append({"run": tag, "unsupported list words (all scenes)": unsupported,
                     "…in credits/no-commentary scenes": unsupported_credits,
                     "words transcribed in those scenes": words_credits})
    print(pd.DataFrame(rows).set_index("run").to_string())
    print("\n(Unsupported isn't always wrong: people say 'NASA' or 'Hubble' without the comment "
          "saying so. What matters is whether the 'vocab' run has many MORE than 'base'.)")

    out = Path("processed/name_recall_details.csv")
    pn.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\nPer-name details saved to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    p.add_argument("--vocabulary", type=Path, default=Path("processed/vocabulary.txt"))
    p.add_argument("--runs", nargs="+", default=["base", "vocab"])
    p.add_argument("--fuzzy", type=float, default=0.8, help="similarity needed for a fuzzy match")
    p.add_argument("--show", type=int, default=8, help="examples to print where the runs differ")
    main(p.parse_args())
