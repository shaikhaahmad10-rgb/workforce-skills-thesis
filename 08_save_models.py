"""08_save_models.py — Re-train and serialize the fitted ML models for reuse.

Saves (via joblib) the three reusable machine-learning objects and a manifest:
  - RandomForestClassifier  (emerging-skill classifier)
  - LinearRegression        (skill demand -> industry growth exposure)
  - KMeans                  (skill co-occurrence clusters, k chosen by silhouette)

ARIMA / ExponentialSmoothing objects are intentionally NOT saved: they are fit on
five yearly observations (WBG 2015-2019), degenerate, and of no reusable value.
This is noted in the manifest.

Outputs: models/rf_classifier.joblib, models/linear_regression.joblib,
         models/kmeans.joblib, models/manifest.json
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression

from common import RESULTS_DIR, SKILLS_LONG, SKILL_PENETRATION, set_seed, log

set_seed()

from common import ROOT as _ROOT
MODELS_DIR = _ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

MIN_POSTINGS = 100
TOP_N_CLUSTER = 300
INDUSTRY_GROWTH = SKILL_PENETRATION.parent / "public_use-industry-employment-growth.xlsx"
YEARS = ["growth_rate_2015", "growth_rate_2016", "growth_rate_2017", "growth_rate_2018", "growth_rate_2019"]


def load_sec_growth() -> pd.Series:
    g = pd.read_excel(INDUSTRY_GROWTH, sheet_name="Growth from Industry Transition")
    g.columns = [str(c).strip() for c in g.columns]
    for y in YEARS:
        g[y] = pd.to_numeric(g[y], errors="coerce")
    return g.groupby("isic_section_index")[YEARS].mean().mean(axis=1)


def build_features(long: pd.DataFrame, freq: pd.DataFrame, sec_growth: pd.Series) -> pd.DataFrame:
    grp = long.groupby("skill").agg(
        postings=("job_link", "nunique"),
        n_industries=("industry_section_name", "nunique"),
        n_countries=("search_country", "nunique"),
        mean_experience=("experience_years_proxy", "mean"),
        tech_share=("isic_section", lambda s: (s == "J").mean()),
    ).reset_index()
    long["sec_growth"] = long["isic_section"].map(sec_growth)
    ge = long.groupby("skill")["sec_growth"].mean().rename("growth_exposure")
    f = freq[["skill", "tfidf_mean", "is_tech"]].merge(grp, on="skill", how="left")
    f = f.merge(ge, on="skill", how="left")
    f = f[f["postings"] >= MIN_POSTINGS].copy()
    f["freq_log"] = np.log1p(f["postings"])
    f["is_tech"] = f["is_tech"].astype(int)
    f["growth_exposure"] = f["growth_exposure"].fillna(f["growth_exposure"].median())
    f["emerging"] = (f["growth_exposure"] > f["growth_exposure"].median()).astype(int)
    return f


def main() -> None:
    log("loading data ...")
    long = pd.read_pickle(SKILLS_LONG)
    freq = pd.read_csv(RESULTS_DIR / "skill_freq.csv")
    sec_growth = load_sec_growth()

    # --- features + labels -------------------------------------------------
    f = build_features(long, freq, sec_growth)
    feats = ["freq_log", "tech_share", "mean_experience", "n_industries", "n_countries",
             "tfidf_mean", "is_tech"]
    X = f[feats].fillna(0).values
    y = f["emerging"].values

    # --- Random Forest (best params from results/model_rf.json) -----------
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=1, random_state=0)
    rf.fit(X, y)
    joblib.dump(rf, MODELS_DIR / "rf_classifier.joblib")
    log(f"saved rf_classifier.joblib (n_estimators=200, max_depth=10)")

    # --- Linear Regression --------------------------------------------------
    lr_feats = ["freq_log", "tech_share", "n_industries", "n_countries", "is_tech"]
    Xlr = f[lr_feats].fillna(0).values
    ylr = f["growth_exposure"].values
    lr = LinearRegression().fit(Xlr, ylr)
    joblib.dump(lr, MODELS_DIR / "linear_regression.joblib")
    log("saved linear_regression.joblib")

    # --- KMeans (k=2 on skill co-occurrence similarity) --------------------
    top_skills = freq.head(TOP_N_CLUSTER)["skill"].tolist()
    sub = long[long["skill"].isin(top_skills)]
    rows = sub["skill"].astype("category").cat.codes.values
    cols = sub["job_link"].astype("category").cat.codes.values
    Xc = sp.csr_matrix((np.ones(len(sub)), (rows, cols)))
    cooc = (Xc @ Xc.T).toarray().astype(float)
    norms = np.sqrt(np.diag(cooc)) + 1e-12
    sim = cooc / np.outer(norms, norms)
    km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(sim)
    joblib.dump(km, MODELS_DIR / "kmeans.joblib")
    joblib.dump(top_skills, MODELS_DIR / "kmeans_skill_order.joblib")
    log("saved kmeans.joblib (+ skill order)")

    manifest = {
        "rf_classifier": {
            "file": "rf_classifier.joblib",
            "task": "emerging-skill binary classifier",
            "features": feats,
            "target": "emerging = growth_exposure > median",
            "best_params": {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 1},
        },
        "linear_regression": {
            "file": "linear_regression.joblib",
            "task": "predict industry-growth exposure from skill demand features",
            "features": lr_feats,
            "target": "growth_exposure",
        },
        "kmeans": {
            "file": "kmeans.joblib",
            "skill_order_file": "kmeans_skill_order.joblib",
            "task": "cluster top-300 skills by co-occurrence similarity",
            "n_clusters": 2,
            "note": "fit on cosine similarity of co-occurrence vectors",
        },
        "not_saved": (
            "ARIMA/ExponentialSmoothing: fit on 5 yearly WBG observations (2015-2019), "
            "degenerate; intentionally excluded."
        ),
    }
    with open(MODELS_DIR / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    log("wrote models/manifest.json")
    log("DONE.")


if __name__ == "__main__":
    main()
