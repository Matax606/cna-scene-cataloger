"""Look closer at the scenes audio_energy.py called silent although the comment
does not say 'sans son'. Are they real errors, or just unlabelled silent scenes?

Usage:
    python3 inspect_energy.py
"""
import pandas as pd

feats = pd.read_csv("processed/audio_energy.csv", encoding="utf-8-sig")
wl = pd.read_csv("processed/audio_weak_labels.csv", encoding="utf-8-sig")
man = pd.read_csv("processed/scenes_manifest.csv", encoding="utf-8-sig")[["scene_uid", "start_s", "end_s"]]
df = feats.merge(wl, on=["scene_uid", "fichier"]).merge(man, on="scene_uid")

suspects = df[~df["is_silent"] & ~df["has_sound"]]
print(f"{len(suspects)} scenes predicted silent without a 'sans son' label\n")

# 1. Scenes past the end of the audio file (features are empty -> counted as silent)
print("Scene runs past the end of the audio:", int((~suspects["audio_covered"]).sum()))

# 2. The real test: a scene whose comment names a language MUST contain speech
real_errors = suspects[suspects["has_lang_label"]]
print("...of which have a language label (= certainly real errors):", len(real_errors))

# 3. What kind of scenes are they?
print("\nBy category:")
print(suspects["category"].value_counts().to_string())
print("\nDuration (s):")
print(suspects["duration_s"].describe().round(1).to_string())

# 4. How 'silent' are they? Compare with the true silent scenes
cols = ["rms_db_p95", "rms_db_p10", "dynamic_range_db", "active_ratio"]
groups = {
    "labelled silent": df[df["is_silent"]],
    "suspects": suspects,
    "real errors (lang label)": real_errors,
    "predicted sound": df[df["has_sound"]],
}
print("\nMedian features:")
print(pd.DataFrame({k: v[cols].median() for k, v in groups.items()}).T.round(2).to_string())

# 5. A few real errors to listen to
if len(real_errors):
    print("\nReal errors to check by ear:")
    for _, r in real_errors.head(10).iterrows():
        print(f"  {r['scene_uid']}  {r['start_s']:.0f}-{r['end_s']:.0f} s  lang={r['lang_all']}  "
              f"p95={r['rms_db_p95']:.1f} dB  active={r['active_ratio']:.2f}")

real_errors[["scene_uid", "fichier", "start_s", "end_s", "category", "duration_s", "lang_all"] + cols].to_csv(
    "processed/energy_real_errors.csv", index=False, encoding="utf-8-sig")
print("\nSaved the real errors to processed/energy_real_errors.csv")
