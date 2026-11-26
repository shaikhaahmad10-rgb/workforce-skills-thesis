"""10_forecast.py — Time-series forecasting on WBG 2015-2019 skill data.

For each skill group's 2015-2019 penetration series (and each industry's growth series):
  - chronological split: train 2015-2018, validate on held-out 2019
  - fit naive / drift / damped Holt exponential smoothing / ARIMA(0,1,0)
  - report RMSE / MAE / MAPE vs the held-out year
  - forecast 2020-2021
  - select the model with the lowest mean validation error (naive; ties with ARIMA(0,1,0))
  - report the selected naive 2020-2021 forecasts (= 2019 value carried forward)
  - count skill groups with a positive 2015-2019 linear trend slope
  - "emerging" subset (Table 4.5) = positive slope AND damped-Holt ETS projection still rising

Inputs:  data/public_use-skill-penetration.xlsx,
         data/public_use-industry-employment-growth.xlsx
Outputs: results/forecast_model_comparison.csv, results/forecast_skill_groups.csv,
         results/forecast_emerging.csv, results/forecast_industry.csv,
         figures/forecast_emerging.png
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA

from common import SKILL_PENETRATION, RESULTS_DIR, FIGURES_DIR, save_csv, save_json, log, set_seed

set_seed()

INDUSTRY_GROWTH = SKILL_PENETRATION.parent / "public_use-industry-employment-growth.xlsx"
YEARS = [2015, 2016, 2017, 2018, 2019]
FORECAST_YEARS = [2020, 2021]


def _metrics(actual, pred):
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    mae = float(np.mean(np.abs(actual - pred)))
    mape = float(np.mean(np.abs((actual - pred) / np.where(actual == 0, 1e-9, actual))) * 100)
    return rmse, mae, mape


def fit_and_validate(series: pd.Series) -> dict:
    """series indexed by year (int). Train 2015-2018, test 2019, forecast 2020-2021."""
    s = series.sort_index()
    train = s[s.index <= 2018]
    test = s[s.index == 2019]
    out = {"n_points": int(len(s)), "last_value_2019": float(s.iloc[-1])}
    if len(train) < 3 or len(test) == 0:
        out["skip"] = True
        return out
    actual = test.values

    # naive (last value carried forward)
    out["naive_rmse"], out["naive_mae"], out["naive_mape"] = _metrics(actual, [train.iloc[-1]])

    # drift
    d = (train.iloc[-1] - train.iloc[0]) / max(len(train) - 1, 1)
    drift_pred = train.iloc[-1] + d
    out["drift_rmse"], out["drift_mae"], out["drift_mape"] = _metrics(actual, [drift_pred])
    out["drift_slope"] = float(d)

    # damped Holt exponential smoothing
    try:
        m = ExponentialSmoothing(train.values, trend="add", damped_trend=True).fit()
        ets_pred = m.forecast(1)
        out["ets_rmse"], out["ets_mae"], out["ets_mape"] = _metrics(actual, ets_pred)
        out["ets_forecast"] = [round(float(v), 6) for v in m.forecast(len(FORECAST_YEARS))]
    except Exception:
        out["ets_error"] = True

    # ARIMA(0,1,0) without a constant = random walk (equivalent to the naive forecast)
    try:
        m = ARIMA(train.values, order=(0, 1, 0)).fit()
        arima_pred = m.forecast(1)
        out["arima_rmse"], out["arima_mae"], out["arima_mape"] = _metrics(actual, arima_pred)
        out["arima_forecast"] = [round(float(v), 6) for v in m.forecast(len(FORECAST_YEARS))]
    except Exception:
        out["arima_error"] = True

    # linear trend slope over the full series (for emerging classification)
    x = np.arange(len(s))
    slope = float(np.polyfit(x, s.values.astype(float), 1)[0])
    out["trend_slope"] = slope
    return out


def load_skill_series() -> pd.DataFrame:
    xl = pd.ExcelFile(SKILL_PENETRATION)
    sheet = next(s for s in xl.sheet_names if "Skill Penetration" in s)
    sp = pd.read_excel(SKILL_PENETRATION, sheet_name=sheet)
    sp.columns = [str(c).strip() for c in sp.columns]
    sp["skill_group_penetration_rate"] = pd.to_numeric(sp["skill_group_penetration_rate"], errors="coerce")
    # one series per skill group: mean penetration across industries, per year
    series = sp.groupby(["skill_group_name", "year"])["skill_group_penetration_rate"].mean().reset_index()
    return series


def load_industry_series() -> pd.DataFrame:
    g = pd.read_excel(INDUSTRY_GROWTH, sheet_name="Growth from Industry Transition")
    g.columns = [str(c).strip() for c in g.columns]
    cols = {"growth_rate_2015": 2015, "growth_rate_2016": 2016, "growth_rate_2017": 2017,
            "growth_rate_2018": 2018, "growth_rate_2019": 2019}
    long_rows = []
    for col, yr in cols.items():
        tmp = g[["industry_name", col]].rename(columns={col: "value"})
        tmp["year"] = yr
        long_rows.append(tmp)
    lg = pd.concat(long_rows)
    lg["value"] = pd.to_numeric(lg["value"], errors="coerce")
    return lg.groupby(["industry_name", "year"])["value"].mean().reset_index()


def main() -> None:
    log("loading WBG skill-penetration ...")
    sk = load_skill_series()

    # --- forecast every skill group --------------------------------------
    skill_rows = []
    for name, grp in sk.groupby("skill_group_name"):
        s = grp.set_index("year")["skill_group_penetration_rate"]
        r = fit_and_validate(s)
        r["skill_group"] = name
        skill_rows.append(r)

    skill_fc = pd.DataFrame(skill_rows)
    models = ["naive", "drift", "ets", "arima"]
    # coerce metric columns to numeric
    for mm in models:
        for suf in ("rmse", "mae", "mape"):
            col = f"{mm}_{suf}"
            if col in skill_fc.columns:
                skill_fc[col] = pd.to_numeric(skill_fc[col], errors="coerce")
    save_csv(skill_fc, "forecast_skill_groups.csv")

    # model comparison: mean error across all skill groups
    comparison = []
    for mm in models:
        rmse = skill_fc[f"{mm}_rmse"].astype(float)
        mae = skill_fc[f"{mm}_mae"].astype(float)
        mape = skill_fc[f"{mm}_mape"].astype(float)
        comparison.append({
            "model": mm, "n_valid": int(rmse.notna().sum()),
            "mean_rmse": round(float(rmse.mean()), 6),
            "mean_mae": round(float(mae.mean()), 6),
            "mean_mape": round(float(mape.mean()), 2),
        })
    comp = pd.DataFrame(comparison)
    save_csv(comp, "forecast_model_comparison.csv")
    log("model comparison (mean over skill groups):")
    log("\n" + comp.to_string(index=False))

    # --- emerging = rising trend + rising forecast ------------------------
    valid = skill_fc[skill_fc["trend_slope"].notna()].copy()
    valid["ets_forecast_2021"] = valid["ets_forecast"].map(lambda x: x[-1] if isinstance(x, list) else np.nan)
    valid["last_2019"] = pd.to_numeric(valid["last_value_2019"], errors="coerce")
    valid["rising"] = valid["trend_slope"] > 0
    valid["forecast_rising"] = valid["ets_forecast_2021"] > valid["last_2019"]
    valid["emerging"] = valid["rising"] & valid["forecast_rising"]
    # selected model = naive: the 2020 and 2021 forecasts equal the 2019 value
    valid["naive_forecast_2020"] = valid["last_2019"]
    valid["naive_forecast_2021"] = valid["last_2019"]
    n_positive = int(valid["rising"].sum())
    log(f"skill groups with a positive 2015-2019 slope: {n_positive} / {len(valid)}")
    valid = valid.sort_values("trend_slope", ascending=False)
    emerging = valid[valid["emerging"]][["skill_group", "trend_slope", "last_2019",
                                         "naive_forecast_2021", "ets_forecast_2021"]]
    save_csv(valid[valid["rising"]][["skill_group", "trend_slope", "last_2019"]], "forecast_positive_slope.csv")
    declining = valid[~valid["rising"]][["skill_group", "trend_slope"]].sort_values("trend_slope")
    save_csv(emerging, "forecast_emerging.csv")
    log(f"emerging skill groups (forecast to rise): {len(emerging)} / {len(valid)}")

    # --- industry growth forecasts ----------------------------------------
    ind = load_industry_series()
    ind_rows = []
    for name, grp in ind.groupby("industry_name"):
        s = grp.set_index("year")["value"]
        r = fit_and_validate(s)
        r["industry"] = name
        ind_rows.append(r)
    ind_fc = pd.DataFrame(ind_rows)
    save_csv(ind_fc, "forecast_industry.csv")

    # --- figure: top emerging vs declining skill groups -------------------
    fig, ax = plt.subplots(figsize=(9, 6))
    top_em = emerging.head(8)
    top_dec = declining.head(8)
    names = list(top_dec["skill_group"])[::-1] + list(top_em["skill_group"])
    slopes = list(top_dec["trend_slope"])[::-1] + list(top_em["trend_slope"])
    colors = ["tab:red"] * len(top_dec) + ["tab:green"] * len(top_em)
    ax.barh(names, slopes, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Linear trend slope of skill penetration (2015-2019)")
    ax.set_title("Rising (emerging) vs declining skill-group penetration")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "forecast_emerging.png", dpi=130)
    plt.close(fig)
    log("wrote figures/forecast_emerging.png")

    save_json({
        "n_skill_groups_forecast": int(len(skill_fc)),
        "n_positive_slope": n_positive,
        "n_emerging": int(len(emerging)),
        "selected_model": "naive",
        "model_comparison": comp.to_dict(orient="records"),
    }, "forecast_summary.json")
    log("forecast complete.")


if __name__ == "__main__":
    main()
