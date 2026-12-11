"""Combine all audio results into ONE table, one row per scene, for the rest of the team.

Columns:
  scene_uid, fichier, start_s, end_s, split   from the shared manifest (join key: scene_uid)
  has_sound            the scene contains real sound (not silence / steady hum)
  has_speech           the transcript contains at least one word
  language             spoken language (after the language re-check)
  language_confidence  Whisper's probability for that language (empty if the re-check changed it)
  n_words              words in the transcript
  names_found          people named out loud, matched to the archive's names ("A|B|C")
  transcript           full cleaned transcript

CONFIDENTIAL: built from the NDA videos. Share it like the videos, never on GitHub.

Usage:
    python3 build_audio_table.py        # -> processed/audio_features.csv
"""
import pandas as pd


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(f"processed/{name}", encoding="utf-8-sig")


m = read("scenes_manifest.csv")[["scene_uid", "fichier", "start_s", "end_s", "split"]]
e = read("audio_energy.csv")[["scene_uid", "has_sound"]]
l = read("language_id.csv")[["scene_uid", "lang_pred", "lang_prob"]]
t = read("transcripts_clean.csv")[["scene_uid", "lang", "lang_changed", "n_words", "names_found", "text"]]

d = (m.merge(e, on="scene_uid", how="left")
      .merge(l, on="scene_uid", how="left")
      .merge(t, on="scene_uid", how="left"))
d["language"] = d["lang"].fillna(d["lang_pred"]).fillna("")
d["language_confidence"] = d["lang_prob"].where(~d["lang_changed"].fillna(False).astype(bool))
d["n_words"] = d["n_words"].fillna(0).astype(int)
d["has_speech"] = d["n_words"] > 0
d["has_sound"] = d["has_sound"].fillna(False).astype(bool)
d = d.rename(columns={"text": "transcript"})

cols = ["scene_uid", "fichier", "start_s", "end_s", "split", "has_sound", "has_speech",
        "language", "language_confidence", "n_words", "names_found", "transcript"]
d[cols].to_csv("processed/audio_features.csv", index=False, encoding="utf-8-sig")

print(f"[OK] {len(d)} scenes -> processed/audio_features.csv")
print(f"     with sound: {d['has_sound'].sum()}, with speech: {d['has_speech'].sum()}, "
      f"with names: {(d['names_found'].fillna('') != '').sum()}")
print("     languages:", d.loc[d["language"] != "", "language"].value_counts().to_dict())
