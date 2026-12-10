"""Parse the archivists' French comments into weak audio labels per scene.

These labels are the "answer key" we evaluate the audio models against:
spoken language(s), translation/dubbing, silent tapes, interviews, etc.

Usage:
    python weak_labels.py --manifest processed/scenes_manifest.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd

LANG_CODES = {
    "anglais": "en",
    "français": "fr",
    "francais": "fr",
    "allemand": "de",
    "suisse-allemand": "de",
    "italien": "it",
    "hébreu": "he",
    "hebreu": "he",
    "espagnol": "es",
    "russe": "ru",
    "japonais": "ja",
}
_LANG_ALT = "|".join(sorted(map(re.escape, LANG_CODES), key=len, reverse=True))
# "... avec trad. en italien" / "traduit en allemand"
RE_TRANSLATION = re.compile(rf"(?i)\b(?:trad\.?|traduit|traduction)\s+en\s+({_LANG_ALT})\b")
# any "... en anglais", also lists like "en hébreu et anglais" / "en français, anglais"
RE_LANG = re.compile(rf"(?i)\ben\s+((?:{_LANG_ALT})(?:\s*(?:,|et)\s*(?:{_LANG_ALT}))*)\b")
RE_LANG_WORD = re.compile(rf"(?i)\b({_LANG_ALT})\b")


def parse_comment(text: str) -> dict:
    t = "" if pd.isna(text) else str(text)
    low = t.lower()

    translated = [LANG_CODES[m.lower()] for m in RE_TRANSLATION.findall(t)]
    all_langs = [LANG_CODES[w.lower()]
                 for group in RE_LANG.findall(t)
                 for w in RE_LANG_WORD.findall(group)]
    # keep order of first appearance, drop duplicates
    all_langs = list(dict.fromkeys(all_langs))
    translated = list(dict.fromkeys(translated))
    primary = [l for l in all_langs if l not in translated]

    return {
        "lang_all": "|".join(all_langs),          # every language heard in the scene
        "lang_primary": "|".join(primary),        # original speech
        "lang_translation": "|".join(translated), # dubbed / voice-over translation
        "n_langs": len(all_langs),
        "has_lang_label": len(all_langs) > 0,
        "is_silent": "sans son" in low,
        "no_voiceover": "sans commentaire" in low,
        "has_voiceover": bool(re.search(r"\bcommentaire\b", low)) and "sans commentaire" not in low,
        "has_translation": len(translated) > 0,
        "is_interview": "interview" in low,
        "is_press_conference": "conférence de presse" in low or "conference de presse" in low,
        "is_mono": "son mono" in low,
    }


def build_weak_labels(manifest_path: Path, out_path: Path) -> pd.DataFrame:
    m = pd.read_csv(manifest_path, encoding="utf-8-sig")
    labels = pd.DataFrame([parse_comment(c) for c in m["commentaire_fr"]])
    out = pd.concat([m[["scene_uid", "fichier", "split", "category", "duration_s"]], labels], axis=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"[OK] Weak labels for {len(out)} scenes -> {out_path}")
    print(f"     scenes with a language label: {int(out['has_lang_label'].sum())}")
    print(f"     silent ('sans son'):          {int(out['is_silent'].sum())}")
    print(f"     with translation/dubbing:     {int(out['has_translation'].sum())}")
    print(f"     interviews:                   {int(out['is_interview'].sum())}")
    print("\n     Language sets (top 10):")
    print(out.loc[out["has_lang_label"], "lang_all"].value_counts().head(10).to_string())
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    p.add_argument("--out", type=Path, default=Path("processed/audio_weak_labels.csv"))
    args = p.parse_args()
    build_weak_labels(args.manifest, args.out)
