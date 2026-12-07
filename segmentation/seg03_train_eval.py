"""
Step 3: baselines, candidate-cut classifier and evaluation, from the caches of steps 1 and 2.

  python seg03_train_eval.py                       # grouped CV on train+val
  python seg03_train_eval.py --only-cached --smoke # quick test on the few videos already processed
  python seg03_train_eval.py --final-test          # run ONCE at the very end

Outputs in processed/seg/results/.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from seg_common import SEG_DIR, build_gt, evaluate, fmt_eval, get_video_info, in_mask, load_manifest, nms_1d, video_table

WINDOWS = (2, 5, 15, 45)
TOLS = (0.5, 1.0, 2.0)
LABEL_TOL = 1.0
LOW_KEEP = ("brightness", "contrast", "black_ratio", "sat_mean", "edge_density", "sharpness", "colorfulness")
CONTEXT_COLS = ["score", "log_gap_prev", "log_gap_next", "n_cand_10s", "rank_score_local", "rel_pos", "log_t"]


def load_candidates(seg_dir: Path, method: str, fichiers) -> pd.DataFrame:
    rows = []
    for f in fichiers:
        p = seg_dir / "candidates" / method / f"{f:04d}.csv"
        if p.exists():
            d = pd.read_csv(p)
            d.insert(0, "fichier", f)
            rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["fichier", "time_s", "score"])


def load_timeline(seg_dir: Path, f: int):
    p = seg_dir / "timeline" / f"{f:04d}.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=True)
    return z["emb"].astype(np.float32), z["low"].astype(np.float32), [str(n) for n in z["low_names"]]


def candidate_features(cands: pd.DataFrame, timelines: dict, durations: dict) -> pd.DataFrame:
    out = []
    for f, g in cands.groupby("fichier"):
        g = g.sort_values("time_s").reset_index(drop=True)
        tl = timelines.get(f)
        if tl is None:
            continue
        emb, low, low_names = tl
        T = len(emb)
        t = g["time_s"].to_numpy()
        s = g["score"].to_numpy()
        feats = {"fichier": np.full(len(g), f), "time_s": t, "score": s}

        gap_prev = np.diff(t, prepend=-1e3)
        gap_next = np.diff(t, append=t[-1] + 1e3)
        feats["log_gap_prev"] = np.log1p(np.clip(gap_prev, 0, 3600))
        feats["log_gap_next"] = np.log1p(np.clip(gap_next, 0, 3600))
        feats["n_cand_10s"] = np.array([((t > ti - 10) & (t < ti + 10)).sum() - 1 for ti in t])
        feats["rank_score_local"] = np.array([(s[(t > ti - 10) & (t < ti + 10)] > si).sum() for ti, si in zip(t, s)])
        feats["rel_pos"] = t / max(durations[f], 1.0)
        feats["log_t"] = np.log1p(t)

        idx = np.clip(np.round(t).astype(int), 0, T)
        for w in WINDOWS:
            cos = np.full(len(g), np.nan)
            dlow = np.full((len(g), low.shape[1]), np.nan)
            for i, k in enumerate(idx):
                b0, a1 = max(0, k - w), min(T, k + w)
                if k - b0 < 1 or a1 - k < 1:
                    continue
                mb, ma = emb[b0:k].mean(0), emb[k:a1].mean(0)
                cos[i] = 1.0 - float(mb @ ma / (np.linalg.norm(mb) * np.linalg.norm(ma) + 1e-8))
                dlow[i] = low[k:a1].mean(0) - low[b0:k].mean(0)
            feats[f"cos_w{w}"] = cos
            if w in (2, 15):
                for j, name in enumerate(low_names):
                    if name in LOW_KEEP:
                        feats[f"d_{name}_w{w}"] = dlow[:, j]
                feats[f"hist_l1_w{w}"] = np.nansum(np.abs(dlow[:, :16]), axis=1)
        j_black = low_names.index("black_ratio")
        feats["black_before"] = np.array([low[max(0, k - 2):max(1, k), j_black].mean() for k in idx])
        feats["black_after"] = np.array([low[min(k, T - 1):min(T, k + 3), j_black].mean() for k in idx])
        out.append(pd.DataFrame(feats))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def label_candidates(X: pd.DataFrame, gt: dict, masks: dict) -> pd.DataFrame:
    y, m = np.zeros(len(X), dtype=int), np.zeros(len(X), dtype=bool)
    for f, g in X.groupby("fichier"):
        ii = g.index.to_numpy()
        t = g["time_s"].to_numpy()
        if len(gt[f]):
            y[ii] = (np.abs(t[:, None] - gt[f][None, :]).min(1) <= LABEL_TOL).astype(int)
        m[ii] = in_mask(t, masks[f])
    X = X.copy()
    X["y"], X["masked"] = y, m
    return X


def feature_cols(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in ("fichier", "time_s", "y", "masked")]


def to_pred(cands: pd.DataFrame, thr: float, min_sep: float = 0.0) -> dict:
    pred = {}
    for f, g in cands.groupby("fichier"):
        g = g[g["score"] >= thr].sort_values("time_s")
        t, s = g["time_s"].to_numpy(), g["score"].to_numpy()
        if min_sep > 0 and len(t):
            t = t[nms_1d(t, s, min_sep)]
        pred[f] = t
    return pred


def stride_pred(fichiers, durations, every_s: float) -> dict:
    return {f: np.arange(every_s, durations[f] - 1, every_s) for f in fichiers}


def sweep(cands, thrs, gt, masks, fichiers, min_sep=0.0, tol=1.0):
    rows = []
    for thr in thrs:
        r = evaluate(to_pred(cands, thr, min_sep), gt, masks, (tol,), fichiers)[tol]
        rows.append({"thr": thr, **r})
    return pd.DataFrame(rows)


def best_row(df: pd.DataFrame) -> pd.Series:
    return df.loc[df["f1"].idxmax()]


def flat(r: dict) -> dict:
    return {f"{k}_{t}": v for t, d in r.items() for k, v in d.items() if k in ("precision", "recall", "f1")}


def scored(X: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"fichier": X["fichier"], "time_s": X["time_s"], "score": scores})


def make_model(kind: str):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced"))
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                          class_weight="balanced", random_state=0)


def fit_predict(model, Xtr, ytr, Xte):
    Xtr, Xte = np.nan_to_num(Xtr, nan=0.0), np.nan_to_num(Xte, nan=0.0)
    model.fit(Xtr, ytr)
    return model.predict_proba(Xte)[:, 1]


def cv_oof(X: pd.DataFrame, cols, kind: str, n_splits: int) -> np.ndarray:
    """Out-of-fold probabilities, grouped by video; masked candidates are excluded from training."""
    oof = np.zeros(len(X))
    gkf = GroupKFold(n_splits=min(n_splits, X["fichier"].nunique()))
    y, masked = X["y"].to_numpy(), X["masked"].to_numpy()
    for tr, te in gkf.split(X, y, groups=X["fichier"]):
        trm = tr[~masked[tr]]
        if y[trm].sum() == 0:
            continue
        oof[te] = fit_predict(make_model(kind), X.iloc[trm][cols].to_numpy(), y[trm], X.iloc[te][cols].to_numpy())
    return oof


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("processed/scenes_manifest.csv"))
    ap.add_argument("--video-dir", type=Path, default=None)
    ap.add_argument("--splits-csv", type=Path, default=None)
    ap.add_argument("--seg-dir", type=Path, default=SEG_DIR)
    ap.add_argument("--candidates", default="transnet", choices=["transnet", "pysd"], help="Candidate source for the classifier")
    ap.add_argument("--min-sep", type=float, default=5.0, help="Minimum gap (s) between predicted boundaries (NMS)")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--final-test", action="store_true", help="Evaluate on the test split (run once!)")
    ap.add_argument("--only-cached", action="store_true", help="Only use videos already processed by steps 1 and 2")
    ap.add_argument("--smoke", action="store_true", help="Pipeline test: ignore the split, all videos in dev (numbers are meaningless)")
    args = ap.parse_args()

    res_dir = args.seg_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.manifest, args.video_dir, args.splits_csv)
    if args.only_cached:
        have = [f for f in manifest["fichier"].unique()
                if (args.seg_dir / "candidates" / args.candidates / f"{f:04d}.csv").exists()
                and (args.seg_dir / "timeline" / f"{f:04d}.npz").exists()]
        if not have:
            raise SystemExit(f"[ERROR] no video has both '{args.candidates}' candidates and a timeline.")
        manifest = manifest[manifest["fichier"].isin(have)]
        print(f"[INFO] --only-cached: {len(have)} videos ({sorted(int(f) for f in have)})")
    if args.smoke:
        if args.final_test:
            raise SystemExit("[ERROR] --smoke and --final-test cannot be combined.")
        manifest = manifest.assign(split="train")
        print("[INFO] --smoke: pipeline test, all videos in dev, numbers are meaningless")
    vt = get_video_info(video_table(manifest), args.seg_dir)
    durations = dict(zip(vt["fichier"], vt["duration_s"]))
    gt, masks = build_gt(manifest, vt)
    split_of = dict(zip(vt["fichier"], vt["split"]))
    dev = [f for f in vt["fichier"] if split_of[f] in ("train", "val")]
    test = [f for f in vt["fichier"] if split_of[f] == "test"]
    print(f"[INFO] {len(dev)} train+val videos, {len(test)} test videos; "
          f"{sum(len(gt[f]) for f in dev)} GT boundaries (dev), {sum(len(gt[f]) for f in test)} (test)")

    # Baselines, tuned on dev only
    rows = []
    for every in (30, 60, 120):
        r = evaluate(stride_pred(dev, durations, every), gt, masks, TOLS, dev)
        rows.append({"method": f"fixed_stride_{every}s", "param": every, **flat(r)})
    cand = {}
    for m, thrs in (("pysd", np.arange(10, 60, 2.5)), ("transnet", np.round(np.arange(0.05, 0.96, 0.05), 2))):
        c = load_candidates(args.seg_dir, m, dev)
        cand[m] = c
        if c.empty:
            print(f"[WARN] no '{m}' candidates (run seg01 --method {m})")
            continue
        b = best_row(sweep(c, thrs, gt, masks, dev, 0.0, 1.0))
        ceiling = evaluate(to_pred(c, float(thrs[0])), gt, masks, TOLS, dev)
        r = evaluate(to_pred(c, float(b["thr"]), args.min_sep), gt, masks, TOLS, dev)
        rows.append({"method": f"{m}_best_thr", "param": float(b["thr"]), **flat(r)})
        print(f"[CEILING] {m} low threshold ({thrs[0]}): {fmt_eval(ceiling)}  <- max recall reachable by the classifier")
        print(f"[BASELINE] {m} best threshold {b['thr']} (NMS {args.min_sep}s): {fmt_eval(r)}")
    base = pd.DataFrame(rows)
    base.to_csv(res_dir / "baselines.csv", index=False)
    print(base.round(3).to_string(index=False))

    # Candidate classifier
    c_all = load_candidates(args.seg_dir, args.candidates, list(vt["fichier"]))
    if c_all.empty:
        raise SystemExit(f"[ERROR] no '{args.candidates}' candidates: run seg01_candidates.py first")
    timelines = {f: load_timeline(args.seg_dir, f) for f in vt["fichier"]}
    miss = [f for f, v in timelines.items() if v is None]
    if miss:
        print(f"[WARN] missing timeline for {len(miss)} videos (run seg02): they are skipped")
    X = label_candidates(candidate_features(c_all, timelines, durations).reset_index(drop=True), gt, masks)
    cols = feature_cols(X)
    Xd = X[X["fichier"].isin(dev)].reset_index(drop=True)
    if Xd["fichier"].nunique() < 2 or Xd["y"].sum() == 0:
        raise SystemExit(f"[ERROR] cross-validation needs at least 2 dev videos with boundaries "
                         f"(got {Xd['fichier'].nunique()} video(s), {int(Xd['y'].sum())} positive(s)). "
                         f"Process more videos with seg01/seg02.")
    print(f"[INFO] {len(Xd)} dev candidates, {int(Xd['y'].sum())} positives ({Xd['y'].mean():.1%}), {len(cols)} features")

    cv_rows, oofs = [], {}
    for kind in ("logreg", "hgb"):
        oof = cv_oof(Xd, cols, kind, args.cv_folds)
        oofs[kind] = oof
        b = best_row(sweep(scored(Xd, oof), np.round(np.arange(0.05, 1.0, 0.025), 3), gt, masks, dev, args.min_sep, 1.0))
        r = evaluate(to_pred(scored(Xd, oof), float(b["thr"]), args.min_sep), gt, masks, TOLS, dev)
        cv_rows.append({"model": kind, "thr": float(b["thr"]), **flat(r)})
        print(f"[CV] {kind}: threshold {b['thr']:.3f} -> {fmt_eval(r)}")
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(res_dir / "cv_results.csv", index=False)

    # Feature-group ablation (hgb)
    groups = {"transnet_score_only": ["score"],
              "+ temporal context": CONTEXT_COLS,
              "+ CLIP (cos_w*)": CONTEXT_COLS + [c for c in cols if c.startswith("cos_w")],
              "all": cols}
    abl = []
    for name, cs in groups.items():
        oof = cv_oof(Xd, cs, "hgb", args.cv_folds)
        b = best_row(sweep(scored(Xd, oof), np.round(np.arange(0.05, 1.0, 0.05), 2), gt, masks, dev, args.min_sep, 1.0))
        abl.append({"features": name, "n_features": len(cs), "thr": b["thr"],
                    "precision": b["precision"], "recall": b["recall"], "f1": b["f1"]})
    abl = pd.DataFrame(abl)
    abl.to_csv(res_dir / "ablation_features.csv", index=False)
    print("[ABLATION] hgb, ±1 s, grouped CV:\n" + abl.round(3).to_string(index=False))

    # Permutation importance (model fit on all of dev, indicative only)
    from sklearn.inspection import permutation_importance
    ok = ~Xd["masked"].to_numpy()
    A = np.nan_to_num(Xd[cols].to_numpy(), nan=0.0)
    mdl = make_model("hgb").fit(A[ok], Xd["y"].to_numpy()[ok])
    pi = permutation_importance(mdl, A[ok], Xd["y"].to_numpy()[ok], n_repeats=3, random_state=0, scoring="average_precision")
    (pd.DataFrame({"feature": cols, "importance": pi.importances_mean})
     .sort_values("importance", ascending=False).to_csv(res_dir / "feature_importance.csv", index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4))
        for name, c, thrs in (("PySceneDetect", cand.get("pysd"), np.arange(10, 60, 2.5)),
                              ("TransNetV2 only", cand.get("transnet"), np.arange(0.05, 0.96, 0.05))):
            if c is not None and not c.empty:
                s = sweep(c, thrs, gt, masks, dev, args.min_sep, 1.0)
                ax.plot(s["recall"], s["precision"], label=name)
        for kind, oof in oofs.items():
            s = sweep(scored(Xd, oof), np.arange(0.02, 1.0, 0.02), gt, masks, dev, args.min_sep, 1.0)
            ax.plot(s["recall"], s["precision"], label=f"+ classifier ({kind})")
        ax.set_xlabel("Recall (±1 s)")
        ax.set_ylabel("Precision")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(res_dir / "pr_curve.png", dpi=150)
    except Exception as e:
        print("[WARN] plot not drawn:", e)

    if args.final_test:
        best = cv.loc[cv["f1_1.0"].idxmax()]
        kind, thr = str(best["model"]), float(best["thr"])
        print(f"[TEST] model {kind}, threshold {thr:.3f} (chosen by CV on train+val)")
        Xt = X[X["fichier"].isin(test)].reset_index(drop=True)
        trm = ~Xd["masked"].to_numpy()
        sc = fit_predict(make_model(kind), Xd[cols].to_numpy()[trm], Xd["y"].to_numpy()[trm], Xt[cols].to_numpy())
        pred = to_pred(scored(Xt, sc), thr, args.min_sep)
        r = evaluate(pred, gt, masks, TOLS, test)
        print("[TEST] classifier:", fmt_eval(r))
        trows = [{"method": f"candidates+{kind}", **flat(r)}]
        for m in ("pysd", "transnet"):
            if cand.get(m) is not None and not cand[m].empty:
                bth = float(base.loc[base["method"] == f"{m}_best_thr", "param"].iloc[0])
                rr = evaluate(to_pred(load_candidates(args.seg_dir, m, test), bth, args.min_sep), gt, masks, TOLS, test)
                print(f"[TEST] {m} threshold {bth}:", fmt_eval(rr))
                trows.append({"method": f"{m}_thr{bth}", **flat(rr)})
        pd.DataFrame(trows).to_csv(res_dir / "test_results.csv", index=False)
        pdir = res_dir / "predictions"
        pdir.mkdir(exist_ok=True)
        for f, t in pred.items():
            pd.DataFrame({"time_s": t}).to_csv(pdir / f"{f:04d}.csv", index=False)
        print("[OK] test results in", res_dir)


if __name__ == "__main__":
    main()