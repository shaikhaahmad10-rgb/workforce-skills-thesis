"""06_bias_gaps.py — RQ4 (bias/limitations) + RQ5 (skill-gap index).

RQ5: uses a manual crosswalk to WBG skill groups (no loose substring matching),
and normalizes demand/supply to relative shares so the gap index is meaningful.

Inputs:  data/postings_enriched.pkl, data/synthetic_50k.csv,
         data/public_use-skill-penetration.xlsx, results/skill_freq.csv
Outputs: results/rq4_*.csv, results/rq5_skill_gap.csv, results/rq5_skill_gap.json
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from common import (
    SYNTHETIC, SKILL_PENETRATION, RESULTS_DIR, save_csv, save_json, log, set_seed,
)

set_seed()

# Verified crosswalk: normalized posting skill -> WBG skill_group_name (supply).
# Only skills with a clean, defensible match are included. Tech skills with no WBG
# counterpart (Python, ML, cloud, AWS, SQL) are excluded here and disclosed separately.
VERIFIED_CROSSWALK = {
    "communication": "Communication",
    "customer service": "Customer Experience",
    "problem solving": "Problem Solving",
    "team collaboration": "Teamwork",
    "leadership": "Leadership",
    "time management": "Time Management",
    "project management": "Project Management",
    "nursing": "Nursing",
    "data analysis": "Data Science",
    "data science": "Data Science",
    "artificial intelligence": "Artificial Intelligence (AI)",
    "cybersecurity": "Cybersecurity",
    "research": "Research",
    "negotiation": "Negotiation",
    "sales": "Inside Sales",
    "accounting": "Financial Accounting",
}


def load_supply() -> tuple[pd.DataFrame, int]:
    xl = pd.ExcelFile(SKILL_PENETRATION)
    sheet = next(s for s in xl.sheet_names if "Skill Penetration" in s)
    sp = pd.read_excel(SKILL_PENETRATION, sheet_name=sheet)
    sp.columns = [str(c).strip() for c in sp.columns]
    sp["skill_group_penetration_rate"] = pd.to_numeric(
        sp["skill_group_penetration_rate"], errors="coerce"
    )
    latest = int(sp["year"].max())
    sub = sp[sp["year"] == latest]
    supply = (
        sub.groupby("skill_group_name")["skill_group_penetration_rate"]
        .mean().reset_index().rename(columns={"skill_group_penetration_rate": "supply_share"})
    )
    log(f"supply: WBG skill-penetration, latest year={latest}, {len(supply)} skill groups")
    return supply, latest


def main() -> None:
    log("loading data ...")
    postings = pd.read_pickle("data/postings_enriched.pkl")
    freq = pd.read_csv(RESULTS_DIR / "skill_freq.csv")
    syn = pd.read_csv(SYNTHETIC)

    # ---------- RQ4: real vs synthetic -----------------------------------
    real_exp = pd.to_numeric(postings["experience_years_proxy"], errors="coerce").dropna()
    syn_exp = pd.to_numeric(syn["Experience_Years"], errors="coerce").dropna()
    ks = ks_2samp(real_exp, syn_exp)

    real_ind = postings["industry_section_name"].value_counts(normalize=True)
    syn_ind = syn["Industry"].value_counts(normalize=True)
    ind_compare = pd.DataFrame({"real": real_ind, "synthetic": syn_ind}).fillna(0)
    ind_compare["diff"] = (ind_compare["real"] - ind_compare["synthetic"]).abs()

    rq4 = pd.DataFrame([
        ("n_real", int(len(real_exp))),
        ("n_synthetic", int(len(syn_exp))),
        ("experience_mean_real", round(float(real_exp.mean()), 2)),
        ("experience_mean_synthetic", round(float(syn_exp.mean()), 2)),
        ("ks_statistic", round(float(ks.statistic), 4)),
        ("ks_pvalue", round(float(ks.pvalue), 4)),
    ], columns=["metric", "value"])
    save_csv(rq4, "rq4_real_vs_synthetic.csv")
    save_csv(ind_compare.reset_index(), "rq4_industry_compare.csv")

    by_ind = postings.groupby("industry_section_name").agg(
        postings=("job_link", "nunique"),
        unknown_country=("search_country", lambda s: (s == "").sum()),
    ).reset_index()
    by_ind["pct"] = (100 * by_ind["postings"] / by_ind["postings"].sum()).round(2)
    by_ind = by_ind.sort_values("postings", ascending=False)
    save_csv(by_ind, "rq4_representativeness.csv")

    # ---------- RQ5: skill gap index (relative shares) -------------------
    supply, latest_year = load_supply()
    supply_lookup = dict(zip(supply["skill_group_name"], supply["supply_share"]))
    n_postings = int(postings["job_link"].nunique())

    rows = []
    for skill, group in VERIFIED_CROSSWALK.items():
        if group not in supply_lookup:
            continue
        d = freq.loc[freq["skill"] == skill, "postings"].values
        if len(d) == 0:
            continue
        demand = 100.0 * d[0] / n_postings
        supp = 100.0 * supply_lookup[group]
        rows.append({"skill": skill, "supply_group": group,
                     "demand_share_pct": demand, "supply_share_pct": supp})

    gap = pd.DataFrame(rows)
    # normalize to relative shares so demand and supply are on the same scale
    gap["demand_rel"] = 100.0 * gap["demand_share_pct"] / gap["demand_share_pct"].sum()
    gap["supply_rel"] = 100.0 * gap["supply_share_pct"] / gap["supply_share_pct"].sum()
    gap["gap_index"] = (gap["demand_rel"] - gap["supply_rel"]).round(2)

    # Indicative direction only: the index compares non-contemporaneous sources,
    # so it does not establish actual shortages or surpluses (see Section 4.5).
    def status(x):
        if x > 1.0:
            return "Demand > supply"
        if x < -1.0:
            return "Supply > demand"
        return "Similar"

    gap["status"] = gap["gap_index"].map(status)
    gap = gap.sort_values("gap_index", ascending=False)
    gap = gap[["skill", "supply_group", "demand_share_pct", "supply_share_pct",
               "gap_index", "status"]].round(3)
    save_csv(gap, "rq5_skill_gap.csv")

    # also report tech skills that lack a WBG supply counterpart (disclosed limitation)
    no_match = ["machine learning", "cloud computing", "python", "sql", "aws", "azure"]
    tech_rows = []
    for skill in no_match:
        d = freq.loc[freq["skill"] == skill, "postings"].values
        if len(d):
            tech_rows.append({"skill": skill, "demand_share_pct": round(100.0 * d[0] / n_postings, 3),
                              "supply_group": None, "note": "no WBG supply counterpart"})
    save_csv(pd.DataFrame(tech_rows), "rq5_tech_no_supply.csv")

    save_json(
        {"supply_latest_year": latest_year, "n_postings": n_postings,
         "gap_table": gap.to_dict(orient="records"),
         "tech_without_supply": tech_rows},
        "rq5_skill_gap.json",
    )
    log("RQ4 + RQ5 complete.")


if __name__ == "__main__":
    main()
