"""
Étiquettes visuelles déduites des descriptions des profs (règles lisibles, modifiables).

Trois familles ; une scène peut avoir plusieurs étiquettes (ou aucune dans une famille) :
  type     : générique, interview, conférence de presse, rapport de mission, reportage, image de synthèse...
  lieu     : plateau TV, salle de conférence, intérieur de la navette, espace, salle blanche, base / aérodrome...
  contenu  : navette, décollage, atterrissage, satellite, Hubble, astronautes, combinaison spatiale, avions...

Les règles portent sur la DESCRIPTION nettoyée (sans titre, production, date ni langue, voir
clean_descriptions.py) : ce qui se passe dans la scène, pas le titre de l'émission.

Lancé seul : affiche combien de scènes portent chaque étiquette et des exemples.
  python tags.py --csv processed/scenes_manifest.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd

# (famille, étiquette, motif) — le motif est cherché dans la description, sans tenir compte des majuscules.
# Vocabulaire construit en lisant les 439 descriptions différentes du CSV des profs (1165 scènes, 100 vidéos).
ASTRONAUTS = r"nicollier|hoffman|musgrave|covey|akers|kathryn c\.? thornton|bowersox|andrew m\.? allen|guidoni|cheli|horowitz|chang-diaz|shriver|malerba|ivins|grunsfeld|foale|steve smith|steven l\.? smith|scott j\.? kelly|scott kelly|clervoy|curt brown|curtis l\.? brown|frimout|melnick|richards|cabana|shepherd|pogue|garriott|john young|alan bean"   # astronautes nommés dans le corpus
TAG_RULES = [
    # --- type de scène (format) ---
    ("type", "générique", r"^g[ée]n[ée]rique"),
    ("type", "mire / décompte / logo", r"^mire|^d[ée]compte|^logo|^insigne"),
    ("type", "interview", r"interview|r[ée]actions? de|s'entretient|d[ée]bat"),
    ("type", "conférence / prise de parole", r"conf[ée]rence de presse|questions?(?: et r[ée]ponses?)? (?:à|de)|prise de parole|"
                                             r"^intervention de|briefing|debriefing|pr[ée]sentation d'un diaporama|"
                                             r"pr[ée]sentation de .*\((?:sao|rice)|lors d'une r[ée]ception"),
    ("type", "diaporama / photos", r"diaporama|photographie"),
    ("type", "duplex / direct", r"duplex|^direct|en direct|derni[èe]res heures"),
    ("type", "rapport / résumé de mission", r"^rapport|^r[ée]sum[ée]|^images de la mission"),
    ("type", "reportage / documentaire", r"reportage|documentaire|s[ée]quence archives|vid[ée]o (?:de pr[ée]sentation|promotion)|"
                                         r"film (?:promotion|avec pour sujet)|^extraits"),
    ("type", "émission TV / plateau", r"plateau|l'[ée]mission|[ée]mission sp[ée]ciale|pr[ée]sent[ée] par|sitcom|introduction du programme"),
    ("type", "explication / démonstration", r"explication|pr[ée]sentation (?:de la|des|du principe|de la th[ée]orie)|d[ée]monstration|"
                                            r"documentaire [ée]ducatif"),
    ("type", "image de synthèse / animation", r"synth[èe]ses?|animation"),
    ("type", "entraînement", r"entra[îi]nement|exercice incendie|essaie un casque"),
    ("type", "prises de vue d'activité", r"^(?:vue|atterrissage|d[ée]collage|largage|arrimage|d[ée]sarrimage|maintenance|"
                                         r"sortie dans l'espace|les astronautes au travail|int[ée]rieur de la navette|"
                                         r"techniciens|meeting a[ée]rien|vol |cam[ée]ra embarqu[ée]e|fermeture|arriv[ée]e|"
                                         r"[ée]quipement des astronautes|retour de la navette|mise en orbite|d[ée]collage)|"
                                         r"sans son|sans commentaire"),
    ("type", "images astronomiques", r"images? (?:satellites?|du t[ée]l[ée]scope)|^image$"),
    # --- lieu / décor ---
    ("lieu", "plateau TV", r"plateau|pr[ée]sent[ée] par|sitcom"),
    ("lieu", "salle de conférence / réception", r"conf[ée]rence de presse(?! des astronautes)|suite à la conf[ée]rence|"
                                                r"pr[ée]sentation d'un diaporama|"
                                                r"r[ée]ception|swiss american society|pr[ée]sentation de .* \((?:sao|rice)"),
    ("lieu", "intérieur de la navette", r"int[ée]rieur de la navette|cockpite?|à bord|dans la navette|couchettes|"
                                        r"am[ée]nagement int[ée]rieur|module spatial|[ée]quipement des astronautes"),
    ("lieu", "espace / orbite", r"sortie (?:dans l'espace|extrav[ée]hiculaire)|extrav[ée]hiculaire|maintenance (?:du|sur le) t[ée]lescope|"
                                r"en orbite|largage|d[ée]sarrimage|arrimage|amarrage|plan[èe]te terre|vue du hubble|vue du remote|"
                                r"soute|payload|cargo bay|canadarm|r[ée]paration sur le t[ée]lescope|astronautes au travail sur"),
    ("lieu", "salle blanche", r"salle blanche|cleanroom"),
    ("lieu", "salle / centre de contrôle", r"(?:salle|centre) de contr[ôo]le"),
    ("lieu", "centre d'entraînement", r"piscine|neutral buoyancy|simulat(?:eur|or)|weightless|exercice incendie|sauvetage|"
                                      r"mockup facility|\bsvmf\b"),
    ("lieu", "extérieur : base, aérodrome, ciel", r"tarmac|cap canaveral|d[ée]collage|atterrissage|ellington field|a[ée]rodrome|"
                                                 r"hangar|meeting a[ée]rien|arriv[ée]e des astronautes|autoroute|retour de la navette|"
                                                 r"vol en formation|cam[ée]ra embarqu[ée]e|vue a[ée]rienne|vol acrobatique"),
    # --- contenu ---
    ("contenu", "navette spatiale", r"navette|shuttle|atlantis|discovery|endeavour|challenger|columbia|soute|"
                                    r"syst[èe]me de transport spatial"),
    ("contenu", "décollage / atterrissage", r"d[ée]collage|s[ée]quence de lancement|atterrissage|retour de la navette|"
                                            r"entr[ée]e dans l'atmosph[èe]re"),
    ("contenu", "fusée / lanceur", r"fus[ée]e|ariane|lanceur"),
    ("contenu", "satellite / sonde", r"satellite(?!s? du t)|eureca|tethered|\btss\b|tdrss|sonde"),
    ("contenu", "télescope Hubble", r"hubble|\bhst\b|wfpc"),
    ("contenu", "astronomie", r"com[èe]tes?|trous? noirs?|[ée]toile|jupiter|n[ée]buleuse|galax|[ée]clipse|astronom|observatoire|"
                              r"images? satellites?|images? du t[ée]l[ée]scope"),
    ("contenu", "astronautes", rf"astronautes?|astronaumes|[ée]quipage|membres de la mission|{ASTRONAUTS}"),
    ("contenu", "combinaison spatiale", r"sortie (?:dans l'espace|extrav[ée]hiculaire)|extrav[ée]hiculaire|en vue d'une sortie|"
                                        r"piscine|neutral buoyancy|extravehicular mobility|astronautes au travail sur"),
    ("contenu", "scientifiques / techniciens", r"techniciens|scientifi|\bdr\b|\bprof\b|ing[ée]nieur|astronome|plan[ée]tologue|"
                                               r"\bdir\.|director|project|program manager|nutritionniste|m[ée]decin"),
    ("contenu", "avions", r"avions?|hawker|mirage|f/a-18|t-38|pilotes?|escadrille|meeting a[ée]rien|b-17|h[ée]licopt[èe]re|"
                          r"super puma|vol acrobatique|klm"),
    ("contenu", "armée suisse", r"arm[ée]e suisse|escadrille|forces a[ée]riennes|brigadier|cours de r[ée]p[ée]titions?"),
    ("contenu", "famille / public", r"famille|[ée]pouse|foule|susana nicollier|marina nicollier|maya nicollier|georges? nicollier"),
]
FAMILIES = ["type", "lieu", "contenu"]
_COMPILED = [(fam, tag, re.compile(pat, re.I)) for fam, tag, pat in TAG_RULES]

# Règle « mentionné mais pas montré » : dans une interview ou une conférence, la description dit souvent DE QUOI
# on parle (« Interview de X sur la réparation du télescope Hubble ») alors que l'image montre une personne qui
# parle. Ces objets sont alors retirés, sauf si la description dit qu'on les voit (images, vue, devant, à bord...).
TALKING = {"interview", "conférence / prise de parole"}
MENTIONED_ONLY = {"satellite / sonde", "navette spatiale", "télescope Hubble", "combinaison spatiale", "fusée / lanceur"}
SHOWN = re.compile(r"\bimages?\b|\bvues?\b|\bdevant\b|maquette|à bord|dans la navette|int[ée]rieur|\bfilm|"
                   r"extraits?|s[ée]quences?|\bplans?\b|d[ée]monstration|en combinaison|\bportant\b|\bvêtu", re.I)


# Règle temporelle : un passage introduit par « avant », « après », « à la veille de », « à son retour de »,
# « de retour de », ou « suite à » + un événement (atterrissage, décollage, lancement, vol, mission, sortie, retour),
# situe la scène par rapport à un événement qu'on ne voit pas
# (« Conférence de presse avant le décollage de la navette »). Ce passage, jusqu'à la prochaine ponctuation,
# est ignoré pour calculer les étiquettes. Exclus : « d'après » (= selon), « l'avant » (partie avant),
# « avant-première », « après-midi ». « suite à la conférence de presse » n'est PAS concerné (les questions se
# posent dans la même salle). « pendant », « lors de », « durant » ne sont PAS concernés
# (l'événement est en cours, souvent montré), ni « en vue de » (déjà utilisé pour l'entraînement).
_EVENT = r"(?:atterrissage|d[ée]collage|lancement|vol|mission|sortie|retour)"
TEMPORAL = re.compile(r"(?<![\w'’-])(?:avant|apr[eè]s|à la veille d(?:e|u|es|')|à son retour d(?:e|u|es|')|"
                      r"de retour d(?:e|u|es|')|suite (?:à|au|aux)(?=\s+(?:l'|l’|la\s+|le\s+|les\s+|sa\s+|son\s+)?"
                      + _EVENT + r"))(?![\w-])[^,.;:()]{0,80}", re.I)


def temporal_spans(description: str) -> list[str]:
    """Les passages ignorés par la règle temporelle (pour vérifier)."""
    return [m.group(0).strip() for m in TEMPORAL.finditer(str(description))]


def tags_for(description: str, mentioned_rule: bool = True, temporal_rule: bool = True) -> list[str]:
    """Étiquettes d'une description.
    temporal_rule=False : sans la règle temporelle ; mentioned_rule=False : sans « mentionné mais pas montré »."""
    d = str(description)
    if temporal_rule:
        d = TEMPORAL.sub(" ", d)
    tags = [tag for _, tag, rx in _COMPILED if rx.search(d)]
    if "générique" in tags:      # un générique, c'est du texte à l'écran : pas d'étiquette de lieu ni de contenu
        tags = [t for t in tags if family_of(t) == "type"]
    if mentioned_rule and TALKING & set(tags) and not SHOWN.search(d):
        tags = [t for t in tags if t not in MENTIONED_ONLY]
    return tags


def family_of(tag: str) -> str:
    return next(fam for fam, t, _ in TAG_RULES if t == tag)


def all_tags() -> list[str]:
    return [t for _, t, _ in TAG_RULES]


def main() -> None:
    from clean_descriptions import add_clean_columns
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path("processed/scenes_manifest.csv"))
    args = ap.parse_args()
    df = pd.read_csv(args.csv, encoding="utf-8-sig")
    if "commentaire_fr" not in df and "commentaire fr" in df:
        df = df.rename(columns={"commentaire fr": "commentaire_fr"})
    df = add_clean_columns(df)
    df["tags"] = df["description_fr"].map(tags_for)
    print(f"{len(df)} scènes\n")
    for fam in FAMILIES:
        print(f"[{fam}]")
        for t in [t for f, t, _ in TAG_RULES if f == fam]:
            has = df["tags"].map(lambda ts: t in ts)
            n = int(has.sum())
            nv = df.loc[has, "fichier"].nunique() if "fichier" in df else 0
            print(f"  {t:<34} {n:>5} scènes ({100 * n / len(df):>2.0f} %)  {nv:>3} vidéos")
        none = df["tags"].map(lambda ts: not any(family_of(x) == fam for x in ts)).mean()
        print(f"  {'(aucune étiquette)':<32} {100 * none:>12.0f} %\n")
    print(f"Étiquettes par scène : {df['tags'].map(len).mean():.1f} en moyenne\n")
    print("Exemples :")
    for _, r in df.drop_duplicates("description_fr").sample(min(12, len(df)), random_state=1).iterrows():
        print(f"  • {r['description_fr'][:90]}\n      -> {', '.join(r['tags']) or '(aucune)'}")


if __name__ == "__main__":
    main()