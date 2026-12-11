"""Step 4 of the audio part: clean the transcripts and extract who is named.

1. Re-check uncertain languages.
   A language-ID error spreads to the transcript (English forced into Italian comes out as
   Italian-sounding nonsense). For scenes where language_id.py was unsure
   (lang_prob < --recheck-below, or the language restriction changed Whisper's answer):
     - transcribe a sample (first --sample-seconds) in each of the 2 most likely languages,
     - keep the language whose transcript Whisper is most confident about
       (average log-probability per token; real speech in the right language scores higher),
     - if it differs from the first choice, re-transcribe the whole scene in that language.

2. Remove Whisper's filler on music/noise ("you", "Thank you.", "Music", ...) and collapse
   phrases repeated 3+ times in a row ("Oui, c'est ça. Oui, c'est ça. Oui, c'est ça.").

3. names_found: people mentioned in the transcript, matched against the archive's list of
   known people (taken from the comments) with tolerant spelling:
   "Nicolier", "Nicollet" -> Claude Nicollier ; "Messerschmidt" -> Ernst Messerschmid.
   --names-from all   : names from all comments (for the final catalogue; domain knowledge)
   --names-from train : names from train comments only (use this when EVALUATING, so the
                        val/test answers are not fed in)

Outputs (the original files are not modified):
  processed/transcripts_clean.csv          one row per scene, with lang, text, names_found
  processed/transcript_segments_clean.csv  cleaned segments with timestamps
  processed/language_recheck.csv           what the language re-check decided, per scene

Usage:
    python3 clean_transcripts.py --device mps
    python3 clean_transcripts.py --skip-recheck            # only steps 2 and 3 (no Whisper)
"""
import argparse
import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from build_vocabulary import extract_persons, normalise, short_name, surname
from transcribe import transcribe_scene

# ---------------------------------------------------------------- 2. filler
FILLER = {"", "you", "thank you", "thanks", "music", "[music]", "(music)", "♪",
          "bye", "merci", "danke", "grazie"}
RE_REPEAT = re.compile(r"(.{3,80}?[.!?,])(?:\s*\1){2,}", re.IGNORECASE)


def clean_text(text: str) -> str:
    t = text.strip() if isinstance(text, str) else ""
    if t.lower().strip(" .!?…") in FILLER:      # a segment that is only filler
        return ""
    return RE_REPEAT.sub(r"\1", t).strip()


def clean_segments(segs: pd.DataFrame) -> pd.DataFrame:
    segs = segs.copy()
    segs["text"] = segs["text"].map(clean_text)
    segs = segs[segs["text"] != ""]
    # same sentence repeated in 3+ consecutive segments -> keep the first
    keep, prev, run = [], None, 0
    for sid, txt in zip(segs["scene_uid"], segs["text"]):
        key = (sid, txt.lower())
        run = run + 1 if key == prev else 1
        keep.append(run < 3)
        prev = key
    return segs[keep]


# ---------------------------------------------------------------- 3. names
# surnames that are also common words / first names: only accept them with the first name
COMMON = {"young", "brown", "smith", "grey", "allen", "thomas", "bean", "reid", "wells",
          "adams", "kelly", "lund", "roth", "clerc", "hughes", "shepherd", "estes", "colas",
          "richards", "carriere", "schweizer", "schneider"}


def known_people(manifest: pd.DataFrame, source: str) -> dict:
    """surname (normalised) -> list of (full name, count), most frequent first."""
    m = manifest if source == "all" else manifest[manifest["split"] == "train"]
    counts = {}
    for c in m["commentaire_fr"]:
        for p in extract_persons(c):
            name = short_name(p)
            counts[name] = counts.get(name, 0) + 1
    by_surname = {}
    for name, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        by_surname.setdefault(normalise(surname(name)), []).append((name, n))
    return by_surname


def ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def find_names(text: str, people: dict) -> list[str]:
    """Rules, per capitalised word of the transcript:
      - first name right before + surname roughly similar (>= 0.7) -> that person
        ("Walter Fluri" -> Walter Flury, "Bruno Stanneck" -> Bruno Stanek)
      - surname alone must be very similar (>= 0.8 for 7+ letters, 0.88 for 6, exact for
        5 or fewer), is never accepted for common words ("Young", "Allen", "Schweizer"),
        and goes to the most frequent person with that surname ("Nicolier" -> Claude Nicollier)
    """
    words = re.findall(r"[\wÀ-ÿ][\w\-À-ÿ’']*", text if isinstance(text, str) else "")
    found = []
    for i, w in enumerate(words):
        if not w[0].isupper() or len(w) < 4:
            continue
        nw = normalise(w)
        prev = normalise(words[i - 1]) if i > 0 else ""
        best, best_r = None, 0.0
        for sname, candidates in people.items():
            r = ratio(nw, sname)
            if r < 0.7:
                continue
            with_first = next((n for n, _ in candidates
                               if ratio(prev, normalise(n.split()[0])) >= 0.8), None)
            # surname alone: short names (<= 5 letters, e.g. "Huber", "Covey") must match
            # exactly, otherwise "Über" -> "Huber"
            need = 0.8 if len(sname) >= 7 else (0.88 if len(sname) == 6 else 1.0)
            if with_first:
                hit = with_first
            elif sname not in COMMON and r >= need:
                hit = candidates[0][0]
            else:
                continue
            if r > best_r:
                best, best_r = hit, r
        if best:
            found.append(best)
    return list(dict.fromkeys(found))


# ---------------------------------------------------------------- 1. language re-check
def score(segs: list[dict]) -> float:
    """Whisper's confidence in its own transcript: duration-weighted mean log-probability."""
    if not segs:
        return -np.inf
    w = np.array([max(s["end_s"] - s["start_s"], 0.1) for s in segs])
    lp = np.array([s["avg_logprob"] for s in segs])
    return float((w * lp).sum() / w.sum())


def recheck_languages(args, man, lid, segs_all, trans):
    allowed = [c[2:] for c in lid.columns if c.startswith("p_")]
    lid = lid[lid["lang_pred"].fillna("") != ""].copy()
    unsure = lid[(lid["lang_prob"] < args.recheck_below) | (lid["lang_raw"] != lid["lang_pred"])]
    unsure = unsure[unsure["scene_uid"].isin(trans["scene_uid"])]
    print(f"[INFO] {len(unsure)} scenes with an uncertain language -> re-check")
    if unsure.empty:
        return segs_all, trans, pd.DataFrame()

    from faster_whisper import WhisperModel
    compute = "int8" if args.device == "cpu" else "default"
    model = WhisperModel(args.model, device=args.device, compute_type=compute)
    info = man.set_index("scene_uid")

    log, new_segs, changed = [], [], {}
    for i, (_, r) in enumerate(unsure.iterrows(), 1):
        s = info.loc[r["scene_uid"]]
        flac = args.audio_dir / f"{int(s['fichier']):04d}.flac"
        probs = {l: r[f"p_{l}"] for l in allowed}
        cands = sorted(probs, key=probs.get, reverse=True)[:2]
        sample = min(s["duration_s"], args.sample_seconds)
        scores = {}
        for lang in cands:
            segs, _ = transcribe_scene(model, flac, s["start_s"], sample, lang, 1)
            scores[lang] = score(segs)
        best = max(scores, key=scores.get)
        first = r["lang_pred"]
        first_score = scores.get(first, -np.inf)
        switch = (best != first
                  and np.isfinite(first_score)            # first language found no speech:
                                                          # it's music/noise, not a wrong language
                  and scores[best] >= args.min_score      # the new transcript must be clearly good
                  and scores[best] - first_score > args.margin)
        log.append({"scene_uid": r["scene_uid"], "lang_first": first, "candidates": "|".join(cands),
                    **{f"score_{l}": round(v, 3) for l, v in scores.items()},
                    "lang_final": best if switch else first, "changed": switch})
        mark = f"  -> CHANGED {first} -> {best}" if switch else ""
        print(f"[{i}/{len(unsure)}] {r['scene_uid']}  "
              + "  ".join(f"{l}:{v:.2f}" for l, v in scores.items()) + mark)
        if switch:
            full, _ = transcribe_scene(model, flac, s["start_s"], min(s["duration_s"], 100000), best, 1)
            new_segs += [{"scene_uid": r["scene_uid"], **g} for g in full]
            changed[r["scene_uid"]] = best

    if changed:
        segs_all = pd.concat([segs_all[~segs_all["scene_uid"].isin(changed)],
                              pd.DataFrame(new_segs)], ignore_index=True)
        trans.loc[trans["scene_uid"].isin(changed), "lang"] = trans["scene_uid"].map(changed)
    print(f"[INFO] language changed for {len(changed)} scenes")
    return segs_all, trans, pd.DataFrame(log)


# ---------------------------------------------------------------- main
def main(args) -> None:
    man = pd.read_csv(args.manifest, encoding="utf-8-sig")
    trans = pd.read_csv(args.transcripts, encoding="utf-8-sig")
    segs = pd.read_csv(args.segments, encoding="utf-8-sig")
    trans["lang_changed"] = False

    if not args.skip_recheck:
        lid = pd.read_csv(args.language, encoding="utf-8-sig")
        segs, trans, log = recheck_languages(args, man, lid, segs, trans)
        if not log.empty:
            log.to_csv("processed/language_recheck.csv", index=False, encoding="utf-8-sig")
            trans.loc[trans["scene_uid"].isin(log.loc[log["changed"], "scene_uid"]), "lang_changed"] = True

    before = len(segs)
    segs = clean_segments(segs.sort_values(["scene_uid", "start_s"]))
    print(f"[INFO] removed {before - len(segs)} filler/repeated segments")

    text = segs.groupby("scene_uid")["text"].apply(" ".join)
    trans["text"] = trans["scene_uid"].map(text).fillna("")
    trans["n_words"] = trans["text"].str.split().str.len().fillna(0).astype(int)

    people = known_people(man, args.names_from)
    trans["names_found"] = trans["text"].map(lambda t: "|".join(find_names(t, people)))

    cols = ["scene_uid", "fichier", "lang", "lang_changed", "n_words", "names_found", "text"]
    trans[cols].to_csv(args.out, index=False, encoding="utf-8-sig")
    segs.to_csv(args.out_segments, index=False, encoding="utf-8-sig")

    n_names = (trans["names_found"] != "").sum()
    print(f"[OK] {len(trans)} scenes -> {args.out}")
    print(f"     scenes with text: {(trans['n_words'] > 0).sum()}, "
          f"with at least one name: {n_names} (names from {args.names_from} comments)")
    top = pd.Series([n for s in trans["names_found"] for n in s.split("|") if n]).value_counts()
    print("     most mentioned people:", ", ".join(f"{k} ({v})" for k, v in top.head(8).items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    p.add_argument("--transcripts", type=Path, default=Path("processed/transcripts.csv"))
    p.add_argument("--segments", type=Path, default=Path("processed/transcript_segments.csv"))
    p.add_argument("--language", type=Path, default=Path("processed/language_id.csv"))
    p.add_argument("--audio-dir", type=Path, default=Path("processed/audio"))
    p.add_argument("--out", type=Path, default=Path("processed/transcripts_clean.csv"))
    p.add_argument("--out-segments", type=Path, default=Path("processed/transcript_segments_clean.csv"))
    p.add_argument("--model", default="small")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "auto"])
    p.add_argument("--recheck-below", type=float, default=0.9,
                   help="re-check scenes whose language probability is below this")
    p.add_argument("--sample-seconds", type=float, default=120.0,
                   help="seconds transcribed per candidate language to decide")
    p.add_argument("--margin", type=float, default=0.1,
                   help="only switch language if the other one scores at least this much better")
    p.add_argument("--min-score", type=float, default=-0.5,
                   help="only switch if the new language's transcript scores at least this "
                        "(-0.5 ~ average token probability 0.6; chosen after inspecting the re-check)")
    p.add_argument("--names-from", choices=["all", "train"], default="all")
    p.add_argument("--skip-recheck", action="store_true", help="skip step 1 (no Whisper)")
    main(p.parse_args())
