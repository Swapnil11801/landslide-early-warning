"""Train, evaluate (spatial cross-validation) and export the landslide model.

Outputs
  web/model/model.json    - gradient-boosted trees for in-browser inference
  web/model/results.json  - metrics, curves and importances shown on the Research page
  research/figures/*.png  - figures for the paper / README
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss,  # noqa: E402
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, StandardScaler  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from features import (FEATURES, LABELS, MAX_RELIEF_M, MIN_ELEV_M, MONOTONE, RAIN_FEATURES,  # noqa: E402
                      TERRAIN_FEATURES, terrain_is_plausible)
import slope_stability as ss  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..", "..")
DATA = os.path.join(HERE, "..", "data")
FIG = os.path.join(HERE, "..", "figures")
WEB = os.path.join(ROOT, "web", "model")
SEED = 42
MODEL_VERSION = "1.1.0"
# same size of model as v1.0 (250 trees, depth 3, learning rate 0.05, 20 cases per leaf)
GBM_PARAMS = dict(max_iter=250, learning_rate=0.05, max_depth=3, max_leaf_nodes=None,
                  min_samples_leaf=20, early_stopping=False, random_state=SEED)
V1_PARAMS = dict(n_estimators=250, learning_rate=0.05, max_depth=3,
                 subsample=0.8, min_samples_leaf=20, random_state=SEED)
RISK_BANDS = [0.25, 0.5, 0.75]  # Low | Moderate | High | Very high


def gbm(cols, seed=SEED):
    """Gradient boosting in which rainfall can only raise the risk (see features.MONOTONE)."""
    return HistGradientBoostingClassifier(**{**GBM_PARAMS, "random_state": seed},
                                          monotonic_cst=[MONOTONE.get(c, 0) for c in cols])


def gbm_v1(cols):
    """The unconstrained model of SlopeWatch v1.0, kept for comparison."""
    return GradientBoostingClassifier(**V1_PARAMS)


def logreg(cols):
    return make_pipeline(FunctionTransformer(lambda X: np.log1p(np.clip(X, 0, None))), StandardScaler(),
                         LogisticRegression(max_iter=2000))


def guzzetti_score(df):
    """Guzzetti et al. (2008) global rainfall intensity-duration threshold
    I = 2.20 * D^-0.44 (mm/h, h). Score = max exceedance ratio over 1/3/7-day windows."""
    s = np.zeros(len(df))
    for col, days in (("r1", 1), ("r3", 3), ("r7", 7)):
        d_h = 24 * days
        s = np.maximum(s, (df[col].values / d_h) / (2.20 * d_h ** -0.44))
    return s


def load_dataset():
    """The case-control table without corrupt terrain. Returns (table, number of landslides dropped)."""
    df = pd.read_csv(os.path.join(DATA, "dataset.csv"))
    ok = df[terrain_is_plausible(df.relief_2km, df.elev)]
    # keep only cases whose landslide is still there, so every control has its positive
    ok = ok[ok.event_id.isin(ok[ok.label == 1].event_id)].reset_index(drop=True)
    return ok, int((df.label == 1).sum() - (ok.label == 1).sum())


def spatial_groups(df):
    """An event and its two controls always share a group; groups are 5-degree cells,
    so the model is always tested on regions it has never seen."""
    ev = df[df.label == 1].set_index("event_id")
    cell = ((ev.lat // 5).astype(int).astype(str) + "_" + (ev.lon // 5).astype(int).astype(str))
    return df.event_id.map(cell).values


def cross_validate(df, make_model, cols, groups, k=5):
    oof = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=k).split(df, df.label, groups):
        m = make_model(cols).fit(df.iloc[tr][cols], df.iloc[tr].label)
        oof[te] = m.predict_proba(df.iloc[te][cols])[:, 1]
    return oof


def metrics(y, s, kind):
    out = {"roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}
    for ctl in ("temporal_control", "spatial_control"):
        m = (kind == "landslide") | (kind == ctl)
        out[f"auc_vs_{ctl.split('_')[0]}"] = roc_auc_score(y[m], s[m])
    return {k: round(float(v), 4) for k, v in out.items()}


def bootstrap_auc(y, scores, groups, n=1000, seed=SEED):
    """Cluster bootstrap over spatial blocks (whole 5-degree cells are resampled, so the
    intervals respect spatial dependence). Returns 95% CIs for each score's ROC-AUC and for
    the difference between the main model and each other score."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by_g = {g: np.flatnonzero(groups == g) for g in ug}
    names = list(scores)
    draws = {k: [] for k in names}
    for _ in range(n):
        idx = np.concatenate([idx_by_g[g] for g in rng.choice(ug, len(ug))])
        if y[idx].min() == y[idx].max():
            continue
        for k in names:
            draws[k].append(roc_auc_score(y[idx], scores[k][idx]))
    main = np.array(draws[names[0]])
    out = {}
    for k in names:
        d = np.array(draws[k])
        diff = main - d
        out[k] = {"ci": [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)],
                  "diff_vs_main_ci": [round(float(np.percentile(diff, 2.5)), 3), round(float(np.percentile(diff, 97.5)), 3)]}
    return out


def physics(df):
    """Infinite-slope stability for every case (see slope_stability.py)."""
    P = pd.read_csv(os.path.join(DATA, "precip_30d.csv")).set_index("id").loc[df.id.astype(str)].values
    smp = ss.sample_parameters()
    beta = df.slope_p90_1km.values  # steepest 10% of cells: the failure-prone part of the neighbourhood
    res = [ss.stability(b, p, smp) for b, p in zip(beta, P)]
    out = pd.DataFrame(res, index=df.index)
    out["fs_dry"] = [float(ss.factor_of_safety(b, 0.0, **ss.DETERMINISTIC)[0]) for b in beta]
    out["dfs"] = out.fs_dry - out.fs
    return out, smp


def repeated_cv(df, models, groups, repeats=20, k=5):
    """ROC-AUC for `repeats` different random assignments of the spatial blocks to folds, so that no
    conclusion rests on one lucky split. Every model sees the same splits."""
    y, ug, out = df.label.values, np.unique(groups), {name: [] for name in models}
    for r in range(repeats):
        rng = np.random.default_rng(r)
        fold = pd.Series(rng.permutation(len(ug)) % k, index=ug).loc[groups].values
        for name, make in models.items():
            oof = np.zeros(len(df))
            for j in range(k):
                tr, te = fold != j, fold == j
                oof[te] = make(FEATURES).fit(df.loc[tr, FEATURES], y[tr]).predict_proba(df.loc[te, FEATURES])[:, 1]
            out[name].append(roc_auc_score(y, oof))
    main = np.array(out[next(iter(models))])
    return {"repeats": repeats, "models": {
        n: {"mean": round(float(np.mean(v)), 4), "min": round(float(np.min(v)), 4), "max": round(float(np.max(v)), 4),
            "main_better_in": int((main > np.array(v)).sum())} for n, v in out.items()}}


REGIONS = {"United States": ["United States"],
           "South Asia": ["India", "Nepal", "Bangladesh", "Sri Lanka", "Pakistan", "Bhutan", "Afghanistan"],
           "Southeast Asia": ["Philippines", "Indonesia", "Malaysia", "Thailand", "Vietnam", "Myanmar [Burma]", "Laos",
                              "Cambodia", "Singapore", "Brunei", "East Timor", "Timor-Leste"]}


def by_region(df, s, groups):
    """Out-of-fold ROC-AUC within regions. Controls take the country of their landslide."""
    country = df.event_id.map(df[df.label == 1].set_index("event_id").country)
    region = pd.Series("Other countries", index=df.index)
    for name, cs in REGIONS.items():
        region[country.isin(cs)] = name
    region[country.isna()] = "Country not recorded"
    y, out = df.label.values, {}
    for name in [*REGIONS, "Other countries", "Country not recorded"]:
        m = (region == name).values
        ci = bootstrap_auc(y[m], {"s": s[m]}, groups[m])["s"]["ci"]
        out[name] = {"landslides": int(y[m].sum()), "roc_auc": round(float(roc_auc_score(y[m], s[m])), 4), "ci": ci}
    return out


def rain_consistency(model, df, step=5, top=300):
    """How often does adding rain on the day *lower* a model's score? (It never should.)
    Repeats the app's what-if slider, 0-300 mm in 5 mm steps, for every case in the dataset."""
    runs = []
    for x in range(0, top + 1, step):
        X = df[FEATURES].copy()
        X[["r1", "r3", "r7", "r30"]] += x
        runs.append(model.predict_proba(X)[:, 1])
    P = np.array(runs)
    drop = (np.maximum.accumulate(P, axis=0) - P).max(axis=0)
    B = np.digitize(P, RISK_BANDS)
    return {"share_score_falls": round(float((drop > 1e-9).mean()), 3),
            "share_band_falls": round(float(((np.maximum.accumulate(B, axis=0) - B).max(axis=0) > 0).mean()), 3),
            "median_largest_fall": round(float(np.median(drop)), 3)}


# ---------------------------------------------------------------- export ---
def export_tree(predictor):
    """One tree of the scikit-learn histogram model as plain arrays (learning rate already applied)."""
    t = predictor.nodes
    leaf = t["is_leaf"].astype(bool)
    left = np.where(leaf, -1, t["left"].astype(int))
    right = np.where(leaf, -1, t["right"].astype(int))
    val, w = t["value"].astype(float).copy(), t["count"].astype(float)
    # propagate case-weighted means upward so that every internal node carries a consistent
    # expected value (for per-feature attribution); children always come after their parent
    for i in reversed(range(len(t))):
        if left[i] != -1:
            l, r = left[i], right[i]
            val[i] = (val[l] * w[l] + val[r] * w[r]) / (w[l] + w[r])
    return {"f": np.where(leaf, -1, t["feature_idx"].astype(int)).tolist(),
            "t": [0.0 if q else float(x) for q, x in zip(leaf, t["num_threshold"])],
            "l": left.tolist(), "r": right.tolist(), "v": [round(float(x), 7) for x in val]}


def js_like_predict(model_json, X):
    """Re-implementation of web/js/model.js used to verify the export is exact."""
    out = []
    for row in np.asarray(X, dtype=float):
        raw = model_json["init"]
        for tr in model_json["trees"]:
            i = 0
            while tr["l"][i] != -1:
                i = tr["l"][i] if row[tr["f"][i]] <= tr["t"][i] else tr["r"][i]
            raw += tr["v"][i]
        out.append(1 / (1 + math.exp(-raw)))
    return np.array(out)


# ------------------------------------------------------------------ main ---
def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(WEB, exist_ok=True)
    df, n_dropped = load_dataset()
    print("landslides dropped for corrupt terrain:", n_dropped)
    y, kind = df.label.values, df.kind.values
    groups = spatial_groups(df)
    print(df.kind.value_counts().to_dict(), "groups:", len(set(groups)))

    phys, smp = physics(df)
    df = pd.concat([df, phys[["pf", "fs", "wetness", "dfs"]]], axis=1)
    scores = {
        "Gradient boosting (all features)": cross_validate(df, gbm, FEATURES, groups),
        "Gradient boosting (v1.0, rainfall unconstrained)": cross_validate(df, gbm_v1, FEATURES, groups),
        "Logistic regression (all features)": cross_validate(df, logreg, FEATURES, groups),
        "Gradient boosting (rainfall only)": cross_validate(df, gbm, RAIN_FEATURES, groups),
        "Gradient boosting (terrain only)": cross_validate(df, gbm, TERRAIN_FEATURES, groups),
        "Guzzetti 2008 rainfall threshold": guzzetti_score(df),
        "Mean slope only": df.slope_mean_1km.values,
        "Infinite slope: probability of failure": df.pf.values,
        "Infinite slope: soil wetness only": df.wetness.values,
        "Infinite slope: rain-induced drop in FS": df.dfs.values,
    }
    table = {name: metrics(y, s, kind) for name, s in scores.items()}
    for name, m in table.items():
        print(f"{name:40s} {m}")

    ci = bootstrap_auc(y, scores, groups)
    for name in table:
        table[name]["roc_auc_ci"] = ci[name]["ci"]
        table[name]["diff_vs_main_ci"] = ci[name]["diff_vs_main_ci"]
    print({k: v["ci"] for k, v in ci.items()})

    # physics-informed ML: does giving the trees the physics outputs add information?
    hybrid = {}
    for label, extra in (("+ P(FS<1) and FS", ["pf", "fs"]), ("+ soil wetness and drop in FS", ["wetness", "dfs"])):
        hybrid[label] = metrics(y, cross_validate(df, gbm, FEATURES + extra, groups), kind)
    print("hybrid", hybrid)
    df["guzzetti"] = scores["Guzzetti 2008 rainfall threshold"]
    with_gz = metrics(y, cross_validate(df, gbm, FEATURES + ["guzzetti"], groups), kind)
    guzzetti_gain = round(with_gz["roc_auc"] - table["Gradient boosting (all features)"]["roc_auc"], 4)
    print("gain from adding the Guzzetti ratio as a feature:", guzzetti_gain)

    # physics diagnostics + sensitivity (rank correlation of each soil parameter with FS
    # for a representative steep, wet slope: 35 degrees, 150 mm stored water)
    fs35, _ = ss.factor_of_safety(35.0, 150.0, **smp)
    sens = sorted(({"param": k, "rho": round(float(spearmanr(v, fs35)[0]), 3)} for k, v in smp.items()),
                  key=lambda d: -abs(d["rho"]))
    slopes = list(range(0, 51, 2))
    curves_pf = {lab: [round(float(np.mean(ss.factor_of_safety(b, st, **smp)[0] < 1)), 4) for b in slopes]
                 for lab, st in (("Dry soil", 0.0), ("Wet (75 mm stored)", 75.0), ("Saturated (300 mm stored)", 300.0))}
    lsl = df[df.label == 1]
    phys_res = {
        "slope_input": "slope_p90_1km",
        "landslide_slope_median": round(float(lsl.slope_p90_1km.median()), 1),
        "landslide_slope_iqr": [round(float(lsl.slope_p90_1km.quantile(q)), 1) for q in (0.25, 0.75)],
        "share_landslides_fs_below_1": round(float((lsl.fs < 1).mean()), 3),
        "share_controls_fs_below_1": round(float((df[df.label == 0].fs < 1).mean()), 3),
        "sensitivity": sens, "pf_vs_slope": {"slopes": slopes, "curves": curves_pf},
        "priors": ss.PRIORS, "deterministic": ss.DETERMINISTIC, "tau_days": ss.TAU_DAYS,
        "hybrid": hybrid,
    }
    json.dump({"priors": ss.PRIORS, "deterministic": ss.DETERMINISTIC, "tau_days": ss.TAU_DAYS,
               "gamma_w": ss.GAMMA_W, "samples": {k: v.tolist() for k, v in smp.items()}},
              open(os.path.join(WEB, "stability.json"), "w"), separators=(",", ":"))

    main_s = scores["Gradient boosting (all features)"]
    # Guzzetti threshold as a binary warning, for comparison with our banded output
    gz = guzzetti_score(df) >= 1
    ours = main_s >= 0.5
    binary = {}
    for name, pred in (("Guzzetti 2008 (exceeded)", gz), ("This model (p ≥ 0.5)", ours)):
        tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
        fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
        binary[name] = {"hit_rate": round(tp / (tp + fn), 3), "false_alarm_rate": round(fp / (fp + tn), 3),
                        "precision": round(tp / max(tp + fp, 1), 3), "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    # fair comparison: our hit rate when allowed exactly Guzzetti's false-alarm rate (and vice versa)
    fa_g, hr_g = binary["Guzzetti 2008 (exceeded)"]["false_alarm_rate"], binary["Guzzetti 2008 (exceeded)"]["hit_rate"]
    fpr, tpr, _ = roc_curve(y, main_s)
    matched = {"at_guzzetti_false_alarm_rate": {"false_alarm_rate": fa_g, "hit_rate": round(float(np.interp(fa_g, fpr, tpr)), 3)},
               "at_guzzetti_hit_rate": {"hit_rate": hr_g, "false_alarm_rate": round(float(np.interp(hr_g, tpr, fpr)), 3)}}
    print(binary, matched)

    # risk bands: what share of real landslides / controls land in each band (out-of-fold)
    edges = [0] + RISK_BANDS + [1.0001]
    names = ["Low", "Moderate", "High", "Very high"]
    bands = []
    for i, nm in enumerate(names):
        m = (main_s >= edges[i]) & (main_s < edges[i + 1])
        bands.append({"band": nm, "from": edges[i], "to": min(edges[i + 1], 1),
                      "landslides": int((m & (y == 1)).sum()), "controls": int((m & (y == 0)).sum()),
                      "landslide_share": round(float(y[m].mean()), 3) if m.any() else None})

    # curves (downsampled) for the web page
    curves = {}
    for name in ("Gradient boosting (all features)", "Logistic regression (all features)",
                 "Guzzetti 2008 rainfall threshold", "Mean slope only"):
        fpr, tpr, _ = roc_curve(y, scores[name])
        idx = np.unique(np.linspace(0, len(fpr) - 1, 80).astype(int))
        curves[name] = {"fpr": np.round(fpr[idx], 4).tolist(), "tpr": np.round(tpr[idx], 4).tolist()}

    # final model on all data
    model = gbm(FEATURES).fit(df[FEATURES], y)
    consistency = {"v1.0": rain_consistency(gbm_v1(FEATURES).fit(df[FEATURES], y), df),
                   MODEL_VERSION: rain_consistency(model, df)}
    print("rain consistency", consistency)
    assert consistency[MODEL_VERSION]["share_score_falls"] == 0
    # importance measured on held-out regions only (mean over the 5 spatial folds)
    imps = []
    for tr, te in GroupKFold(n_splits=5).split(df, y, groups):
        m = gbm(FEATURES).fit(df.iloc[tr][FEATURES], y[tr])
        imps.append(permutation_importance(m, df.iloc[te][FEATURES], y[te], scoring="roc_auc",
                                           n_repeats=10, random_state=SEED).importances_mean)
    importance = sorted(({"feature": f, "label": LABELS[f], "importance": round(float(v), 4)}
                         for f, v in zip(FEATURES, np.mean(imps, axis=0))),
                        key=lambda d: -d["importance"])

    # upper end of what the model has seen: beyond it a tree model stops responding, and the app says so
    p99 = {f: round(float(df[f].quantile(0.99)), 1) for f in FEATURES}
    mj = {"version": MODEL_VERSION, "p99": p99, "plausible": {"max_relief_m": MAX_RELIEF_M, "min_elev_m": MIN_ELEV_M}, "features": FEATURES, "labels": LABELS,
          "init": float(np.ravel(model._baseline_prediction)[0]),
          "trees": [export_tree(it[0]) for it in model._predictors],
          "risk_bands": RISK_BANDS, "params": {**GBM_PARAMS, "monotone_increasing": sorted(MONOTONE)}}
    chk = js_like_predict(mj, df[FEATURES].values)
    err = np.abs(chk - model.predict_proba(df[FEATURES])[:, 1]).max()
    print(f"export check max |diff| = {err:.2e}")
    assert err < 1e-5
    json.dump(mj, open(os.path.join(WEB, "model.json"), "w"), separators=(",", ":"))

    repeats = repeated_cv(df, {"Gradient boosting (all features)": gbm, "Gradient boosting (v1.0, rainfall unconstrained)": gbm_v1,
                               "Logistic regression (all features)": logreg}, groups)
    regions = by_region(df, main_s, groups)
    print("repeated CV", repeats)
    print("regions", regions)

    # descriptive stats for the paper
    desc = (df.groupby("kind")[FEATURES].median().round(1).T)
    results = {
        "version": MODEL_VERSION, "rain_consistency": consistency, "guzzetti_feature_gain": guzzetti_gain,
        "n_dropped_terrain": n_dropped, "repeated_cv": repeats, "regions": regions,
        "n": {k: int(v) for k, v in df.kind.value_counts().items()},
        "n_countries": int(df[df.label == 1].country.nunique()),
        "n_spatial_groups": int(len(set(groups))),
        "top_countries": df[df.label == 1].country.value_counts().head(8).to_dict(),
        "metrics": table, "binary": binary, "matched": matched, "bands": bands, "roc": curves,
        "importance": importance, "medians": desc.to_dict(), "physics": phys_res,
        "date_range": [df.date.min(), df.date.max()],
    }
    json.dump(results, open(os.path.join(WEB, "results.json"), "w"), indent=1)

    # --------------------------------------------------------------- figures
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, c in curves.items():
        ax.plot(c["fpr"], c["tpr"], label=f"{name} (AUC {table[name]['roc_auc']:.2f})")
    ax.plot([0, 1], [0, 1], ":", color="grey")
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC, 5-fold spatial cross-validation")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "roc.png"), dpi=200)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    imp = importance[::-1]
    ax.barh([d["label"] for d in imp], [d["importance"] for d in imp], color="#b4532a")
    ax.set(xlabel="Drop in ROC-AUC when shuffled", title="Permutation feature importance")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "importance.png"), dpi=200)

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for lbl, nm in ((1, "Landslides"), (0, "Controls")):
        ax.hist(main_s[y == lbl], bins=25, range=(0, 1), alpha=0.6, label=nm, density=True)
    ax.set(xlabel="Out-of-fold predicted risk", ylabel="Density", title="Score separation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "score_hist.png"), dpi=200)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for lab, ys in curves_pf.items():
        ax.plot(slopes, ys, label=lab)
    ax.axvspan(*phys_res["landslide_slope_iqr"], color="grey", alpha=0.15, label="Landslide sites (DEM slope, IQR)")
    ax.set(xlabel="Slope angle (°)", ylabel="P(FS < 1)", title="Infinite-slope probability of failure")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "physics.png"), dpi=200)
    print("done")


if __name__ == "__main__":
    main()
