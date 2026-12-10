"""
Nettoyage des descriptions des profs, SANS modifier le CSV d'origine.

Ajoute au manifest des colonnes dérivées (commentaire_fr / commentaire_en restent intacts) :
  description_fr / description_en   : la description seule, sans titre, production, lieu ni date
                                      (qu'il y ait des guillemets ou non), ni langue parlée
                                      (« en allemand », « avec trad. en anglais » : c'est dans l'audio)
  metadonnees_fr                    : ce qui a été retiré (titre, prod., date...)
  description_fr_masquee / _en_     : idem, noms de personnes remplacés par <PERSONNE>
  type_scene                        : générique, interview, mire, décompte, image de synthèse...
                                      (déduit par des règles simples sur la description)

Utilisé automatiquement par step2c_resnet_lstm.py. Lancé seul, il écrit un CSV pour vérifier
le nettoyage et affiche des exemples :
  python clean_descriptions.py
  python clean_descriptions.py --manifest processed/scenes_manifest.csv --out processed/scenes_manifest_clean.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd

# --- Description / métadonnées ------------------------------------------------
# Ce qui marque le début des métadonnées quand il n'y a pas de titre entre guillemets
META_START = re.compile(r",\s*(?:prod\.|r[ée]al\.|rél\.|présenté par|presented by|Schweizer Radio|Radio Télévision)", re.I)
TRAILING_DATE = re.compile(r"[\s.,]*\d{1,2}(?:-\d{1,2})?\.\d{1,2}\.\d{2,4}\.?\s*$")


def split_description(text) -> tuple[str, str]:
    """Sépare « description » et « métadonnées » d'un commentaire des profs."""
    t = "" if pd.isna(text) else str(text)
    t = t.replace("\\n", " ").replace("\n", " ").replace("’", "'")
    t = re.sub(r"\s+", " ", t).strip()
    cut = len(t)
    q = re.search(r'["«“]', t)                     # 1. un titre entre guillemets
    if q:
        cut = q.start()
    m = META_START.search(t[:cut])                 # 2. sinon (ou avant) « , prod. », « , réal. »...
    if m:
        cut = m.start()
    desc, meta = t[:cut], t[cut:]
    d = TRAILING_DATE.search(desc)                 # 3. une date restée en fin de description
    if d:
        desc, meta = desc[:d.start()], desc[d.start():] + " " + meta
    return desc.strip(" .,;:"), meta.strip(" ,")


# --- Langue parlée (dans l'audio, pas devinable depuis les images) ----------------
FR_LANG = (r"(?:anglais|allemand|fran[çc]ais|italien|espagnol|russe|japonais|n[ée]erlandais|portugais|chinois|"
           r"arabe|romanche|su[ée]dois|suisse[- ]allemand)")
EN_LANG = r"(?:English|German|French|Italian|Spanish|Russian|Japanese|Dutch|Portuguese|Chinese|Arabic|Swiss German|Romansh)"
LANGUAGE_PATTERNS = [
    # « avec trad. en anglais », « avec sous-titre en français », « avec traduction simultanée en allemand »
    rf",?\s*(?:avec|et)\s+(?:trad\.|traductions?|sous-titres?|sous-titrage|doublage)\s+(?:simultan[ée]e\s+)?en\s+{FR_LANG}"
    rf"(?:\s+et\s+(?:en\s+)?{FR_LANG})*",
    rf",?\s*sous-titr[ée]e?s?\s+en\s+{FR_LANG}",
    # « en anglais », « , en français », « en allemand et en anglais »
    rf",?\s*\ben\s+{FR_LANG}\b(?:\s+et\s+(?:en\s+)?{FR_LANG}\b)*",
    # anglais : « with French translation », « with subtitles in French », « in German »
    rf",?\s*with\s+(?:{EN_LANG}\s+)?(?:translation|subtitles?|dubbing|voice-?over)(?:\s+(?:in|into)\s+{EN_LANG})?",
    rf",?\s*\bin\s+{EN_LANG}\b(?:\s+and\s+{EN_LANG}\b)*",
]
LANGUAGE_RE = [re.compile(p, re.I) for p in LANGUAGE_PATTERNS]


def remove_language(text: str) -> str:
    """« Interview de X en allemand avec trad. en anglais » -> « Interview de X »."""
    for r in LANGUAGE_RE:
        text = r.sub("", text)
    text = re.sub(r"\s+([,:;.)])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip(" .,;:")


# --- Masquage des noms de personnes ---------------------------------------------
# Heuristique : au moins deux mots à majuscule (ou initiales « R. ») introduits par un mot qui annonce
# une personne. Les groupes contenant un mot d'institution / de lieu ne sont pas masqués.
TOKEN = r"(?:[A-ZÀ-ÝÉ][\w\-']*\.?|[A-Z]\.)"
NAME = rf"{TOKEN}(?:\s+(?:{TOKEN}|Jr\.))+"
TRIGGER = (r"(?:(?<=\b)(?:interview|parole|commentaire|duplex|débat|présenté par|par|avec|entre|et|dr\.|prof\.|"
           r"de|du|d'|by|with|and)\s*(?:de\s+|du\s+|d')?|,\s*|^)")
NAME_RE = re.compile(rf"(?P<pre>{TRIGGER})(?P<name>{NAME})")
NOT_PERSON = {
    "café", "center", "centre", "space", "station", "laboratory", "programme", "program", "technik",
    "wissenschaft", "radio", "fernsehen", "nebula", "telescope", "hubble", "atlantis", "discovery",
    "agency", "institute", "research", "facility", "ariane", "nasa", "esa", "transports", "mission",
    "advisory", "committee", "university", "department", "dept", "establishment", "system", "systems",
    "tape", "highlights", "galaxy", "planetary", "zig", "zag", "musée", "summertime", "deep", "field",
}


def mask_names(text: str) -> str:
    def repl(m):
        raw = [w.strip(".,'") for w in m.group("name").split()]
        acronym = any(len(w) >= 2 and w.isupper() for w in raw)       # « SSRF B-roll », « ESA », « HST »...
        if acronym or {w.lower() for w in raw} & NOT_PERSON:
            return m.group(0)
        return m.group("pre") + "<PERSONNE>"
    return NAME_RE.sub(repl, text)


# --- Type de scène (règles simples) -------------------------------------------
TYPE_RULES = [
    ("générique", r"^g[ée]n[ée]rique"),
    ("mire", r"^mire"),
    ("décompte", r"^d[ée]compte"),
    ("interview", r"interview|prise de parole|d[ée]bat|conf[ée]rence de presse"),
    ("duplex", r"duplex"),
    ("commentaire", r"^commentaire"),
    ("images hubble / satellites", r"images? (?:satellites?|du t[ée]lescope)"),
    ("image de synthèse", r"synth[èe]se|animation"),
    ("techniciens", r"techniciens"),
    ("résumé / rapport de mission", r"^r[ée]sum[ée]|^rapport"),
    ("reportage / documentaire", r"reportage|documentaire|s[ée]quence archives|vid[ée]o de pr[ée]sentation"),
    ("entraînement", r"entra[îi]nement|exercice"),
]
TRIVIAL_TYPES = {"générique", "mire", "décompte"}   # scènes faciles, évaluées à part


def scene_type(desc: str) -> str:
    d = desc.lower()
    for name, pattern in TYPE_RULES:
        if re.search(pattern, d):
            return name
    return "autre"


def add_clean_columns(df: pd.DataFrame, remove_lang: bool = True) -> pd.DataFrame:
    """remove_lang=True : retire aussi la langue parlée (« en allemand », « avec trad. en anglais »...)."""
    df = df.copy()
    for lang in ("fr", "en"):
        col = f"commentaire_{lang}"
        if col not in df:
            continue
        parts = df[col].map(split_description)
        df[f"description_{lang}"] = parts.str[0].map(remove_language) if remove_lang else parts.str[0]
        if lang == "fr":
            df["metadonnees_fr"] = parts.str[1]
        df[f"description_{lang}_masquee"] = df[f"description_{lang}"].map(mask_names)
    df["type_scene"] = df["description_fr"].map(scene_type)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    ap.add_argument("--out", type=Path, default=Path("processed/scenes_manifest_clean.csv"))
    ap.add_argument("--keep-language", action="store_true", help="Garde la langue parlée dans les descriptions")
    args = ap.parse_args()

    df = add_clean_columns(pd.read_csv(args.manifest, encoding="utf-8-sig"), remove_lang=not args.keep_language)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")

    print(f"[OK] {len(df)} scènes -> {args.out} (colonnes d'origine intactes)\n")
    print("Types de scène :")
    counts = df["type_scene"].value_counts()
    for t, n in counts.items():
        print(f"  {t:<30} {n:>5}  ({100 * n / len(df):.0f} %)")
    triv = df["type_scene"].isin(TRIVIAL_TYPES).mean()
    print(f"  -> génériques + mires + décomptes : {100 * triv:.0f} % des scènes\n")

    print("Exemples (commentaire d'origine -> description -> masquée) :")
    sample = df.drop_duplicates("description_fr").sample(min(12, len(df)), random_state=0)
    for _, r in sample.iterrows():
        print(f"  • {str(r['commentaire_fr'])[:110]}\n    -> {r['description_fr']}\n    -> {r['description_fr_masquee']}  [{r['type_scene']}]")
    n_masked = df["description_fr_masquee"].str.contains("<PERSONNE>").sum()
    print(f"\n{n_masked} descriptions contiennent au moins un nom masqué.")
    print("Le masquage est une heuristique : vérifie quelques lignes dans le CSV écrit ci-dessus.")


if __name__ == "__main__":
    main()