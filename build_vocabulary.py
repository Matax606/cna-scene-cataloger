"""Build the vocabulary list ("hotwords") that nudges Whisper towards the right spelling
of names and terms of the archive (e.g. "Nicollier" instead of "Nicolas").

Fairness: the list is built from the comments of the TRAIN split only, so names that
only appear in val/test videos are NOT in it. evaluate_names.py then measures on
val/test whether the list helps, which is the realistic situation for new videos.

The same person-name extractor is used by evaluate_names.py (imported from here).

Usage:
    python3 build_vocabulary.py                 # -> processed/vocabulary.txt
    python3 build_vocabulary.py --min-count 2   # keep names seen in >= 2 train scenes
Open processed/vocabulary.txt afterwards: it's plain text, you can read and edit it.
"""
import argparse
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

# A person name in the comments comes after words like "de", "par", "entre", "interview"
_TRIGGER = r"(?:\b(?:de|du|des|par|entre|et|avec|à|interview|Interview)\s+|d['’]|,\s+)"
_TITLE = r"(?:(?:dr|prof|Dr|Prof|M|Mme)\.?\s+)?"
_CAP = r"[A-ZÀ-Þ][\w\-’']+"
_NAME = rf"({_CAP}(?:\s+(?:[A-Z]\.|{_CAP}|von|van|de|da|di|le|la)){{1,3}})"
RE_PERSON = re.compile(_TRIGGER + _TITLE + _NAME)

# Capitalised phrases that are places/equipment/shows, not people
NOT_PERSON = {
    "space", "center", "centre", "café", "cafe", "laboratory", "system", "systems",
    "observatory", "telescope", "unit", "carrier", "trasportation", "transportation",
    "b-roll", "système", "station", "agency", "institute", "museum", "musée", "show",
    "mission", "programme", "program", "satellite", "shuttle", "navette",
    "radio", "fernsehen", "télévision", "télévisions", "television", "tv",
}
TRAILING_PARTICLES = {"de", "da", "di", "le", "la", "von", "van", "jr", "jr."}

# Archive terms worth spelling right (kept only if they occur in the train comments)
DOMAIN_TERMS = [
    "ESA", "NASA", "Hubble", "Eureca", "Spacelab", "Atlantis", "Endeavour", "Discovery",
    "Columbia", "Tethered Satellite System", "Kennedy Space Center", "Johnson Space Center",
    "Remote Manipulator System", "Neutral Buoyancy Laboratory", "Mir", "Ariane",
]
MAX_CHARS = 650   # Whisper's prompt holds ~220 tokens; ~650 characters stays below that


def normalise(text: str) -> str:
    """Lowercase, strip accents: 'Sérillion' -> 'serillion'."""
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return t.lower()


def extract_persons(comment: str) -> list[str]:
    """Person names mentioned in one comment (titles in quotes are ignored)."""
    if not isinstance(comment, str):
        return []
    before_title = comment.split('"')[0]        # programme titles are in quotes
    names = []
    for raw in RE_PERSON.findall(before_title):
        words = raw.split()
        while words and words[-1].lower() in TRAILING_PARTICLES:
            words.pop()
        if len(words) < 2:
            continue
        if any(w.lower().strip(".,") in NOT_PERSON for w in words):
            continue
        names.append(" ".join(words))
    return list(dict.fromkeys(names))


def short_name(name: str) -> str:
    """'Jeffrey A. Hoffman' -> 'Jeffrey Hoffman' (initials cost tokens, help little)."""
    return " ".join(w for w in name.split() if not re.fullmatch(r"[A-Z]\.", w))


def surname(name: str) -> str:
    words = [w for w in name.split() if not re.fullmatch(r"[A-Z]\.", w)]
    return words[-1] if words else name


def build(manifest: Path, min_count: int) -> tuple[list[str], dict]:
    m = pd.read_csv(manifest, encoding="utf-8-sig")
    train = m[m["split"] == "train"]
    comments = train["commentaire_fr"].fillna("")

    # people: count in how many train scenes each one appears (merge spelling variants
    # with the same normalised surname + first name)
    counts, display = Counter(), {}
    for c in comments:
        for n in extract_persons(c):
            key = normalise(short_name(n))
            counts[key] += 1
            display.setdefault(key, short_name(n))
    people = [display[k] for k, v in counts.most_common() if v >= min_count]

    missions = Counter(re.findall(r"\bSTS-\d+\b", " ".join(comments)))
    missions = [k for k, _ in missions.most_common()]

    all_text = " ".join(comments).lower()
    terms = [t for t in DOMAIN_TERMS if t.lower() in all_text]

    # order = priority (truncated at MAX_CHARS): the archive's subject, terms, missions, people
    ordered = ["Claude Nicollier"] + terms + missions + [p for p in people if p != "Claude Nicollier"]
    vocab, length = [], 0
    for item in dict.fromkeys(ordered):
        if length + len(item) + 2 > MAX_CHARS:
            break
        vocab.append(item)
        length += len(item) + 2
    stats = {"people_found": len(counts), "people_kept": len(people),
             "missions": len(missions), "terms": len(terms), "in_list": len(vocab)}
    return vocab, stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    p.add_argument("--out", type=Path, default=Path("processed/vocabulary.txt"))
    p.add_argument("--min-count", type=int, default=2,
                   help="keep people named in at least this many train scenes")
    args = p.parse_args()

    vocab, stats = build(args.manifest, args.min_count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(", ".join(vocab) + "\n", encoding="utf-8")
    print(f"[OK] {stats['in_list']} entries -> {args.out}")
    print(f"     people in train comments: {stats['people_found']} "
          f"(kept {stats['people_kept']} seen >= {args.min_count}x), "
          f"missions: {stats['missions']}, terms: {stats['terms']}")
    print(f"     {len(', '.join(vocab))} characters (limit {MAX_CHARS})\n")
    print(", ".join(vocab))
