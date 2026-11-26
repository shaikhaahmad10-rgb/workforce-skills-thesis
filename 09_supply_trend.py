"""09_supply_trend.py — WBG skill-penetration growth (2015-2019) + emerging candidates.

Provides the temporal supply-side signal: a skill is treated as "emerging in supply" when its
World Bank LinkedIn skill-penetration rate rises over 2015-2019. Combined with 2024 demand,
this yields emerging-skill candidates (rising supply adoption + high demand).

Inputs:  data/public_use-skill-penetration.xlsx, results/skill_freq.csv,
         data/postings_enriched.pkl
Outputs: results/rq5_supply_trend.csv, results/rq5_emerging_candidates.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import SKILL_PENETRATION, RESULTS_DIR, save_csv, log, set_seed

set_seed()

# Same crosswalk as 06 (posting skill -> WBG skill group).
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


def main() -> None:
    xl = pd.ExcelFile(SKILL_PENETRATION)
    sheet = next(s for s in xl.sheet_names if "Skill Penetration" in s)
    sp = pd.read_excel(SKILL_PENETRATION, sheet_name=sheet)
    sp.columns = [str(c).strip() for c in sp.columns]
    sp["skill_group_penetration_rate"] = pd.to_numeric(
        sp["skill_group_penetration_rate"], errors="coerce"
    )

    freq = pd.read_csv(RESULTS_DIR / "skill_freq.csv")
    postings = pd.read_pickle("data/postings_enriched.pkl")
    n_postings = int(postings["job_link"].nunique())

    rows = []
    for skill, group in VERIFIED_CROSSWALK.items():
        sub = sp[sp["skill_group_name"] == group]
        yearly = sub.groupby("year")["skill_group_penetration_rate"].mean()
        if 2015 not in yearly.index or 2019 not in yearly.index:
            continue
        p15 = float(yearly.loc[2015])
        p19 = float(yearly.loc[2019])
        growth_pct = 100.0 * (p19 - p15) / p15 if p15 > 0 else 0.0
        direction = "rising" if growth_pct > 0.5 else ("declining" if growth_pct < -0.5 else "flat")

        d = freq.loc[freq["skill"] == skill, "postings"].values
        demand = 100.0 * d[0] / n_postings if len(d) else 0.0

        rows.append({
            "skill": skill, "supply_group": group,
            "penetration_2015": round(p15, 4), "penetration_2019": round(p19, 4),
            "growth_pct_2015_2019": round(growth_pct, 2), "direction": direction,
            "demand_share_pct_2024": round(demand, 3),
        })

    trend = pd.DataFrame(rows).sort_values("growth_pct_2015_2019", ascending=False)
    save_csv(trend, "rq5_supply_trend.csv")

    # emerging candidates = rising supply adoption + meaningful 2024 demand (>= 2% of postings)
    cand = trend[(trend["direction"] == "rising") & (trend["demand_share_pct_2024"] >= 2.0)].copy()
    cand = cand.sort_values("demand_share_pct_2024", ascending=False)
    save_csv(cand, "rq5_emerging_candidates.csv")

    log("supply trend (2015-2019 penetration growth):")
    for _, r in trend.iterrows():
        log(f"  {r['skill']:<22} {r['direction']:<9} growth {r['growth_pct_2015_2019']:+6.1f}%  demand {r['demand_share_pct_2024']:.2f}%")
    log(f"emerging candidates: {len(cand)}")


if __name__ == "__main__":
    main()
