"""05_models.py — RQ3: emerging-skill RF classifier, regression, and WBG-based forecasting.

Adaptation (postings data is a single snapshot): "emerging" is defined cross-sectionally as
a skill whose demand is concentrated in above-median-growth industries (WBG LinkedIn Digital
Data 2015-2019 industry growth). Forecasting uses the WBG time series (industry growth and
skill penetration), since the postings have no temporal depth.

Inputs:  data/skills_long.pkl, results/skill_freq.csv,
         data/public_use-industry-employment-growth.xlsx, data/public_use-skill-penetration.xlsx
Outputs: results/model_features.csv, results/model_rf.json,
         results/model_forecast_metrics.csv, figures/rq3_forecast.png
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_validate, train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, r2_score,
)
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA

from common import RESULTS_DIR, FIGURES_DIR, SKILLS_LONG, SKILL_PENETRATION, save_csv, save_json, log, set_seed

set_seed()

MIN_POSTINGS = 100
INDUSTRY_GROWTH = SKILL_PENETRATION.parent / "public_use-industry-employment-growth.xlsx"
YEARS = ["growth_rate_2015", "growth_rate_2016", "growth_rate_2017", "growth_rate_2018", "growth_rate_2019"]
YEAR_LABELS = ["2015", "2016", "2017", "2018", "2019"]


# ---------------------------------------------------------------------------
# WBG loaders
# ---------------------------------------------------------------------------
def load_industry_growth() -> tuple[pd.Series, pd.Series]:
    xl = pd.ExcelFile(INDUSTRY_GROWTH)
    sheet = "Growth from Industry Transition"
    g = pd.read_excel(INDUSTRY_GROWTH, sheet_name=sheet)
    g.columns = [str(c).strip() for c in g.columns]
    for y in YEARS:
        g[y] = pd.to_numeric(g[y], errors="coerce")
    # national mean per year (5-point series)
    national = g[YEARS].mean()
    national.index = YEAR_LABELS
    # per ISIC section mean growth (across all years)
    sec = g.groupby("isic_section_index")[YEARS].mean().mean(axis=1)
    return national, sec


def load_penetration_series() -> pd.DataFrame:
    xl = pd.ExcelFile(SKILL_PENETRATION)
    sheet = next(s for s in xl.sheet_names if "Skill Penetration" in s)
    sp = pd.read_excel(SKILL_PENETRATION, sheet_name=sheet)
    sp.columns = [str(c).strip() for c in sp.columns]
    sp["skill_group_penetration_rate"] = pd.to_numeric(
        sp["skill_group_penetration_rate"], errors="coerce"
    )
    piv = (
        sp.groupby(["skill_group_name", "year"])["skill_group_penetration_rate"]
        .mean().reset_index()
    )
    return piv


# ---------------------------------------------------------------------------
# Features + emerging label
# ---------------------------------------------------------------------------
def build_features(long: pd.DataFrame, freq: pd.DataFrame, sec_growth: pd.Series) -> pd.DataFrame:
    grp = long.groupby("skill").agg(
        postings=("job_link", "nunique"),
        n_industries=("industry_section_name", "nunique"),
        n_countries=("search_country", "nunique"),
        mean_experience=("experience_years_proxy", "mean"),
        tech_share=("isic_section", lambda s: (s == "J").mean()),
    ).reset_index()

    # growth exposure: mean WBG industry-growth over the skill's postings
    long["sec_growth"] = long["isic_section"].map(sec_growth)
    growth_exposure = long.groupby("skill")["sec_growth"].mean().rename("growth_exposure")

    f = freq[["skill", "tfidf_mean", "is_tech"]].merge(grp, on="skill", how="left")
    f = f.merge(growth_exposure, on="skill", how="left")
    f = f[f["postings"] >= MIN_POSTINGS].copy()
    f["freq_log"] = np.log1p(f["postings"])
    f["is_tech"] = f["is_tech"].astype(int)
    f["growth_exposure"] = f["growth_exposure"].fillna(f["growth_exposure"].median())

    # emerging = above-median growth exposure (cross-sectional WBG-anchored definition)
    med = f["growth_exposure"].median()
    f["emerging"] = (f["growth_exposure"] > med).astype(int)
    return f, float(med)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def rf_classify(f: pd.DataFrame) -> dict:
    feats = ["freq_log", "tech_share", "mean_experience", "n_industries", "n_countries",
             "tfidf_mean", "is_tech"]
    X = f[feats].fillna(0).values
    y = f["emerging"].values
    log(f"RF samples={len(f)}, emerging positives={int(y.sum())} ({100*y.mean():.1f}%)")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    grid = GridSearchCV(
        RandomForestClassifier(random_state=0),
        {"n_estimators": [100, 200], "max_depth": [None, 10, 20], "min_samples_leaf": [1, 5]},
        cv=cv, scoring="roc_auc", n_jobs=-1,
    )
    grid.fit(X, y)
    log(f"best RF params: {grid.best_params_}")

    scores = cross_validate(
        grid.best_estimator_, X, y, cv=cv,
        scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
    )
    metrics = {k: round(float(v.mean()), 4) for k, v in scores.items()}

    imp = dict(zip(feats, grid.best_estimator_.feature_importances_.tolist()))
    imp = dict(sorted(imp.items(), key=lambda kv: -kv[1]))

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    best = RandomForestClassifier(random_state=0, **grid.best_params_)
    best.fit(Xtr, ytr)
    yp = best.predict(Xte); ypr = best.predict_proba(Xte)[:, 1]
    split_metrics = {
        "accuracy": round(accuracy_score(yte, yp), 4),
        "precision": round(precision_score(yte, yp, zero_division=0), 4),
        "recall": round(recall_score(yte, yp, zero_division=0), 4),
        "f1": round(f1_score(yte, yp, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(yte, ypr), 4),
    }
    return {"cv": metrics, "split": split_metrics, "importances": imp, "best_params": grid.best_params_}


def linear_regression(f: pd.DataFrame) -> dict:
    feats = ["freq_log", "tech_share", "n_industries", "n_countries", "is_tech"]
    X = f[feats].fillna(0).values
    y = f["growth_exposure"].values
    lr = LinearRegression().fit(X, y)
    pred = lr.predict(X)
    coefs = dict(zip(feats, [round(float(c), 4) for c in lr.coef_]))
    return {"r2": round(float(r2_score(y, pred)), 4), "coefficients": coefs}


# ---------------------------------------------------------------------------
# Forecasting (generic, on WBG yearly series)
# ---------------------------------------------------------------------------
def _metrics(actual, pred):
    actual = np.asarray(actual, dtype=float); pred = np.asarray(pred, dtype=float)
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    mae = float(np.mean(np.abs(actual - pred)))
    mape = float(np.mean(np.abs((actual - pred) / np.where(actual == 0, 1, actual))) * 100)
    return rmse, mae, mape


def forecast_series(values: np.ndarray, name: str) -> dict:
    s = pd.Series(values)
    train = s.iloc[:-1]      # chronological split: all but last year
    test = s.iloc[-1:]
    out = {"series": name, "n_points": int(len(s))}
    out["naive_rmse"], out["naive_mae"], out["naive_mape"] = _metrics(test, [train.iloc[-1]] * len(test))
    try:
        ets = ExponentialSmoothing(train, trend="add", seasonal=None).fit()
        ets_pred = ets.forecast(len(test))
        out["ets_rmse"], out["ets_mae"], out["ets_mape"] = _metrics(test, ets_pred)
        out["forecast"] = [round(float(v), 4) for v in ets.forecast(2)]
    except Exception as e:
        out["ets_error"] = str(e)[:100]
    try:
        arima = ARIMA(train, order=(1, 1, 1)).fit()
        arima_pred = arima.forecast(len(test))
        out["arima_rmse"], out["arima_mae"], out["arima_mape"] = _metrics(test, arima_pred)
        out["arima_forecast"] = [round(float(v), 4) for v in arima.forecast(2)]
    except Exception as e:
        out["arima_error"] = str(e)[:100]
    return out


def main() -> None:
    log("loading data ...")
    long = pd.read_pickle(SKILLS_LONG)
    freq = pd.read_csv(RESULTS_DIR / "skill_freq.csv")
    national_growth, sec_growth = load_industry_growth()
    log("WBG national industry growth (2015-2019):")
    log(str(dict(national_growth.round(4))))

    # --- features + classifier + regression ------------------------------
    f, med = build_features(long, freq, sec_growth)
    save_csv(f, "model_features.csv")
    rf_res = rf_classify(f)
    lr_res = linear_regression(f)
    save_json(
        {"emerging_threshold_growth_exposure": med,
         "random_forest": rf_res, "linear_regression": lr_res},
        "model_rf.json",
    )

    # --- forecasting on WBG time series ----------------------------------
    rows = [forecast_series(national_growth.values, "Industry employment growth (national)")]

    pen = load_penetration_series()
    # forecast penetration for a few headline skill groups (matched to top skills)
    top_skills = freq.head(8)["skill"].tolist()
    for skill in top_skills:
        hit = pen[pen["skill_group_name"].str.lower() == skill.lower()]["skill_group_name"].unique()
        if len(hit) == 0:
            hit = pen[pen["skill_group_name"].str.lower().str.contains(skill.lower(), na=False)]["skill_group_name"].unique()
        if len(hit) > 0:
            gname = hit[0]
            series = pen[pen["skill_group_name"] == gname].sort_values("year")["skill_group_penetration_rate"].values
            if len(series) >= 3:
                rows.append(forecast_series(series, f"Skill penetration: {gname}"))

    fc = pd.DataFrame(rows)
    save_csv(fc, "model_forecast_metrics.csv")
    log("forecasting metrics:")
    for _, r in fc.iterrows():
        log(f"  {r['series']}: naive RMSE={r.get('naive_rmse')}, arima={r.get('arima_rmse')}, ets={r.get('ets_rmse')}")

    # figure: industry growth trend + forecasts
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(YEAR_LABELS, national_growth.values, marker="o", label="WBG industry growth")
    r = fc.iloc[0]
    if "forecast" in r and isinstance(r["forecast"], list):
        ax.plot(["2020", "2021"], r["forecast"], marker="s", ls="--", color="tab:red", label="ETS forecast")
    ax.set_title("Industry employment growth (WBG LinkedIn Digital Data) and forecast")
    ax.set_xlabel("Year"); ax.set_ylabel("Mean growth rate"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "rq3_forecast.png", dpi=130)
    plt.close(fig)
    log("wrote figures/rq3_forecast.png")
    log("RQ3 complete.")


if __name__ == "__main__":
    main()
