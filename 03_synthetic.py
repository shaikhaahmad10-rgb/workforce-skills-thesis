"""03_synthetic.py — Generate 50,000 synthetic records for controlled validation.

Derives marginal distributions (job titles, locations, industries, skills, dates)
from the real data, then samples them with documented correlation rules
(technical bands get higher digital-skill probability). Seeded for reproducibility.

Inputs:  data/postings_enriched.pkl, results/skill_freq.csv
Outputs: data/synthetic_50k.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import SYNTHETIC, RNG, set_seed, log, TECH_SKILLS, SEED

set_seed(SEED)

N = 50_000


def main() -> None:
    log("loading real data to derive distributions ...")
    df = pd.read_pickle("data/postings_enriched.pkl")
    freq = pd.read_csv("results/skill_freq.csv")

    # --- date range from real postings -----------------------------------
    df["date"] = pd.to_datetime(df["date"], utc=True)
    dmin, dmax = df["date"].min(), df["date"].max()
    log(f"real date range: {dmin.date()} .. {dmax.date()}")

    # --- distribution pools ----------------------------------------------
    titles = df["job_title"].dropna().astype(str)
    titles = titles[titles.str.len() > 0].value_counts(normalize=True)
    countries = df["search_country"].replace("", np.nan).dropna().value_counts(normalize=True)
    sections = df["industry_section_name"].value_counts(normalize=True)

    # experience bands (from job_level proxy), with target strata
    bands = df["experience_band"].dropna().value_counts(normalize=True)
    if bands.empty:
        bands = pd.Series({"5-10": 0.4, "2-5": 0.25, "0-2": 0.2, "10-15": 0.1, "15+": 0.05})

    all_skills = freq["skill"].head(3000).tolist()
    skill_weights = freq["postings"].head(3000).astype(float).values
    skill_weights = skill_weights / skill_weights.sum()
    tech_mask = freq["skill"].head(3000).isin(TECH_SKILLS).values

    # --- generate ---------------------------------------------------------
    rng = np.random.default_rng(SEED)
    n_skills_per_person = rng.integers(3, 12, size=N)

    syn = pd.DataFrame(index=range(N))
    syn["profile_ID"] = [f"SYN{i:06d}" for i in range(N)]
    syn["Job_Title"] = rng.choice(titles.index, size=N, p=titles.values)
    syn["Location"] = rng.choice(countries.index, size=N, p=countries.values)
    syn["Industry"] = rng.choice(sections.index, size=N, p=sections.values)
    syn["Experience_Years"] = np.nan

    band_pool = bands.index.tolist()
    band_p = bands.values
    bands_drawn = rng.choice(band_pool, size=N, p=band_p)
    syn["Experience_Years"] = _band_to_years(bands_drawn, rng)
    syn["experience_band"] = bands_drawn

    # skills: technical bands get a higher chance of digital/tech skills
    technical_band = syn["experience_band"].isin(["5-10", "10-15", "15+"])
    skill_rows = []
    for i in range(N):
        boost = 1.6 if technical_band.iloc[i] else 0.7
        w = skill_weights * np.where(tech_mask, boost, 1.0)
        w = w / w.sum()
        ks = rng.choice(all_skills, size=n_skills_per_person[i], replace=False, p=w)
        skill_rows.append(", ".join(ks))
    syn["Skills"] = skill_rows
    syn["Job_Posting_Skills"] = skill_rows

    # dates sampled uniformly over the observed window
    days = (dmax - dmin).days
    syn["Date_Posted"] = [
        (dmin + pd.Timedelta(days=int(rng.integers(0, days + 1)))).strftime("%Y-%m-%d")
        for _ in range(N)
    ]

    # reorder to match the 8-variable dictionary
    cols = [
        "profile_ID", "Job_Title", "Skills", "Industry", "Experience_Years",
        "Location", "Job_Posting_Skills", "Date_Posted",
    ]
    syn = syn[cols]
    syn.to_csv(SYNTHETIC, index=False)
    log(f"wrote {SYNTHETIC} ({len(syn):,} rows)")

    # summary of strata (bin the numeric Experience_Years)
    tab = pd.crosstab(syn["Industry"], pd.cut(syn["Experience_Years"], bins=[0, 2, 5, 10, 15, 31]))
    log("synthetic industry x experience strata (rows):")
    log("\n" + str(tab.head(20)))


def _band_to_years(bands_drawn, rng) -> np.ndarray:
    lo_hi = {
        "0-1": (0, 1), "0-2": (0, 2), "2-5": (2, 5), "5-10": (5, 10),
        "10-15": (10, 15), "15+": (15, 30),
    }
    out = []
    for b in bands_drawn:
        lo, hi = lo_hi.get(b, (2, 10))
        out.append(float(rng.uniform(lo, hi)))
    return np.round(out, 1)


if __name__ == "__main__":
    main()
