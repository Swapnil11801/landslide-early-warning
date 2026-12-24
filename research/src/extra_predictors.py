"""Does geological structure, or slower subsurface drainage, improve the model?

Rock type, geological structure and groundwater depth also control whether a slope fails under a
given rainfall. This script tests such predictors one group at a time, with the same model, folds
and spatial blocks as train.py:

  * active faults    distance to the nearest mapped active fault and fault length nearby
                     (GEM Global Active Faults Database, Styron & Pagani 2020)
  * slow drainage    30-day rain held in stores that drain over 10 and 20 days instead of 3, a rough
                     stand-in for deeper water. It is NOT a groundwater measurement.
  * water-table depth and soil moisture
                     modelled, from GLOBGM and ERA5-Land. research/data/earth_engine.csv holds the values
                     (made by earth_engine_features.py).

    python research/src/extra_predictors.py

Writes web/model/extra_predictors.json (shown on the Research page) and research/data/faults.csv.

Coverage: the fault database does not cover the Malay Archipelago, Madagascar, Canada and a few
other regions, where distances are therefore too large. The test is repeated without the affected
countries (events with no country name in the catalogue are kept).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from features import FEATURES, MONOTONE  # noqa: E402
from train import DATA, WEB, bootstrap_auc, cross_validate, gbm, load_dataset, metrics, spatial_groups  # noqa: E402

GEM_COMMIT = "56816508ad92fd6846dad1163b1c8c01376a2cd1"
GEM_FILE = "geojson/gem_active_faults_harmonized.geojson"
KM_PER_DEG = 111.195
FAR_KM = 500.0  # distances are capped here: beyond it a fault cannot matter
FAULT_FEATURES = ["fault_km", "fault_len_25km", "fault_len_50km"]
STORE_FEATURES = ["store_10d", "store_20d"]
EE_FEATURES = {"water-table depth": ["wtd_m"], "soil moisture": ["sm_0_28cm", "sm_28_100cm", "sm_100_289cm"]}
GAPS = ["Indonesia", "Malaysia", "Philippines", "Papua New Guinea", "Canada", "Madagascar", "Brunei",
        "East Timor", "Timor-Leste", "Singapore"]


def load_faults():
    """All fault segments as two arrays of (lon, lat) end points."""
    path = os.path.join(DATA, "gem_active_faults_harmonized.geojson")
    if not os.path.exists(path):
        print("downloading the GEM fault database ...")
        r = requests.get(f"https://raw.githubusercontent.com/GEMScienceTools/gem-global-active-faults/{GEM_COMMIT}/{GEM_FILE}",
                         timeout=300)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    start, end, n = [], [], 0
    for ft in json.load(open(path, encoding="utf-8"))["features"]:
        g = ft["geometry"]
        if not g:
            continue
        n += 1
        for line in ([g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]):
            c = np.array([p[:2] for p in line], dtype=float)
            start.append(c[:-1])
            end.append(c[1:])
    return np.vstack(start), np.vstack(end), n


def fault_features(lat, lon, a, b):
    """Point-to-segment distances on a local equirectangular plane centred on the point."""
    kx = KM_PER_DEG * np.cos(np.radians(lat))

    def local(p):
        return np.c_[((p[:, 0] - lon + 180) % 360 - 180) * kx, (p[:, 1] - lat) * KM_PER_DEG]

    p, q = local(a), local(b)
    v = q - p
    len2 = (v ** 2).sum(1)
    t = np.clip(-(p * v).sum(1) / np.maximum(len2, 1e-12), 0, 1)
    dist = np.hypot(*(p + t[:, None] * v).T)
    mid, length = np.hypot(*((p + q) / 2).T), np.sqrt(len2)
    return min(float(dist.min()), FAR_KM), float(length[mid < 25].sum()), float(length[mid < 50].sum())


def add_faults(df):
    a, b, n = load_faults()
    seen = {}
    for ll in zip(df.lat, df.lon):
        if ll not in seen:
            seen[ll] = fault_features(*ll, a, b)
    df[FAULT_FEATURES] = np.round([seen[ll] for ll in zip(df.lat, df.lon)], 3)
    return n


def add_stores(df):
    P = pd.read_csv(os.path.join(DATA, "precip_30d.csv")).set_index("id").loc[df.id.astype(str)].values[:, ::-1]
    for tau, col in zip((10, 20), STORE_FEATURES):
        df[col] = (np.nan_to_num(P) * np.exp(-np.arange(P.shape[1]) / tau)).sum(1)


def compare(df, sets):
    """Out-of-fold scores for each feature set, with bootstrap intervals for the change against the current model."""
    y, kind, groups = df.label.values, df.kind.values, spatial_groups(df)
    scores = {name: cross_validate(df, gbm, cols, groups) for name, cols in sets.items()}
    ci = bootstrap_auc(y, scores, groups)
    out = {}
    base = next(iter(sets))
    for name, s in scores.items():
        m = metrics(y, s, kind)
        lo, hi = ci[name]["diff_vs_main_ci"]
        out[name] = {**m, "roc_auc_ci": ci[name]["ci"],
                     "gain": round(m["roc_auc"] - roc_auc_score(y, scores[base]), 4) + 0.0,
                     "gain_ci": [round(-hi, 3) + 0.0, round(-lo, 3) + 0.0]}
    return out


def repeated_gain(df, sets, repeats=20, k=5):
    """Mean change in ROC-AUC over random assignments of blocks to folds, and how often it is positive."""
    y, groups = df.label.values, spatial_groups(df)
    ug, auc = np.unique(groups), {name: [] for name in sets}
    for r in range(repeats):
        fold = pd.Series(np.random.default_rng(r).permutation(len(ug)) % k, index=ug).loc[groups].values
        for name, cols in sets.items():
            oof = np.zeros(len(df))
            for j in range(k):
                tr, te = fold != j, fold == j
                oof[te] = gbm(cols).fit(df.loc[tr, cols], y[tr]).predict_proba(df.loc[te, cols])[:, 1]
            auc[name].append(roc_auc_score(y, oof))
    base = np.array(auc[next(iter(sets))])
    return {n: {"mean_gain": round(float((np.array(v) - base).mean()), 4), "better_in": int((np.array(v) > base).sum())}
            for n, v in auc.items()}


def main():
    df, _ = load_dataset()
    df["id"] = df.id.astype(str)
    n_faults = add_faults(df)
    add_stores(df)
    MONOTONE.update({f: 1 for f in STORE_FEATURES})  # more stored rain cannot lower the risk either
    df[["id"] + FAULT_FEATURES].to_csv(os.path.join(DATA, "faults.csv"), index=False)

    sets = {"Current model": FEATURES,
            "+ active faults": FEATURES + FAULT_FEATURES,
            "+ slow drainage": FEATURES + STORE_FEATURES}
    ee_path = os.path.join(DATA, "earth_engine.csv")
    if os.path.exists(ee_path):
        df = df.merge(pd.read_csv(ee_path, dtype={"id": str}), on="id", how="left", validate="one_to_one")
        for name, cols in EE_FEATURES.items():
            print(f"{name}: {100 * df[cols].notna().all(axis=1).mean():.1f}% of cases have a value")
            sets[f"+ {name}"] = FEATURES + cols
        MONOTONE.update({c: 1 for c in EE_FEATURES["soil moisture"]})
    main_res = compare(df, sets)
    for name, rep in repeated_gain(df, sets).items():
        main_res[name].update(rep)
    ee = None
    if "wtd_m" in df:
        sm = EE_FEATURES["soil moisture"]
        ee = {"share_with_value": {n: round(float(df[c].notna().all(axis=1).mean()), 3) for n, c in EE_FEATURES.items()},
              "median_wtd_m": df.groupby("kind").wtd_m.median().round(0).to_dict(),
              "median_sm_0_28cm": df.groupby("kind").sm_0_28cm.median().round(2).to_dict(),
              "wtd_rank_correlation": df[["relief_2km", "slope_mean_1km"]].corrwith(df.wtd_m, method="spearman").round(2).to_dict(),
              "sm_rank_correlation_r30": df[sm].corrwith(df.r30, method="spearman").round(2).to_dict()}

    country = df[df.label == 1].set_index("event_id").country
    covered = df[~df.event_id.map(country).isin(GAPS)].reset_index(drop=True)
    covered_res = compare(covered, {k: sets[k] for k in ("Current model", "+ active faults")})

    med = df.groupby("kind").fault_km.median().round(1).to_dict()
    res = {"results": main_res, "covered_only": {"n_landslides": int((covered.label == 1).sum()),
                                                    "n_unknown_country": int(df[df.label == 1].country.isna().sum()), "results": covered_res},
           "faults": {"n_faults": n_faults, "median_km": med, "commit": GEM_COMMIT[:7]}, "repeats": 20, "earth_engine": ee}
    json.dump(res, open(os.path.join(WEB, "extra_predictors.json"), "w"), indent=1)
    for title, r in (("all cases", main_res), ("countries covered by the fault database", covered_res)):
        print(f"\n{title}")
        for k, m in r.items():
            print(f"  {k:22s} AUC {m['roc_auc']:.4f}  vs spatial {m['auc_vs_spatial']:.4f}  vs temporal {m['auc_vs_temporal']:.4f}"
                  f"  change {m['gain']:+.4f} {m['gain_ci']}  repeated {m.get('mean_gain')}, better in {m.get('better_in')}/20")
    print("\nmedian distance to a fault (km):", med)


if __name__ == "__main__":
    main()
