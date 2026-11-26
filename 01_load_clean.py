"""01_load_clean.py — Load, join, deduplicate, clean, and report data quality.

Computes the raw, duplicate, excluded and retained counts from the source CSVs.

Inputs:  data/linkedin_job_postings.csv, data/job_skills.csv
Outputs: data/merged_clean.pkl, results/data_quality.csv, results/missingness.csv
"""
from __future__ import annotations

import pandas as pd

from common import (
    RAW_POSTINGS, RAW_SKILLS, MERGED_CLEAN, save_csv, log, set_seed,
)

set_seed()

# Experience-band proxy: postings carry job_level, not years. Map to bands + numeric
# midpoint (documented deviation from the Ch.3 data dictionary).
JOB_LEVEL_BAND = {
    "internship": ("0-1", 0.5),
    "entry level": ("0-2", 1.0),
    "associate": ("2-5", 3.5),
    "mid senior": ("5-10", 7.5),
    "mid-senior level": ("5-10", 7.5),
    "director": ("10-15", 12.5),
    "executive": ("15+", 17.5),
    "not applicable": (None, None),
    "other": (None, None),
    "": (None, None),
}


def main() -> None:
    log("loading postings ...")
    postings = pd.read_csv(RAW_POSTINGS, dtype=str, keep_default_na=False)
    log(f"postings raw rows: {len(postings):,}")

    log("loading skills ...")
    skills = pd.read_csv(RAW_SKILLS, dtype=str, keep_default_na=False)
    log(f"skills raw rows: {len(skills):,}")

    raw_postings = len(postings)
    raw_skills = len(skills)
    raw_total = raw_postings + raw_skills

    # --- duplicates -------------------------------------------------------
    dup_postings = postings.duplicated(subset="job_link").sum()
    postings = postings.drop_duplicates(subset="job_link")
    dup_skills = skills.duplicated(subset="job_link").sum()
    skills = skills.drop_duplicates(subset="job_link")
    log(f"duplicate postings removed: {dup_postings:,}")
    log(f"duplicate skills removed: {dup_skills:,}")

    # --- join -------------------------------------------------------------
    merged = postings.merge(skills, on="job_link", how="inner")
    log(f"inner-joined rows: {len(merged):,}")

    orphan_skills = len(skills) - merged["job_link"].nunique()
    postings_no_skills = raw_postings - dup_postings - merged["job_link"].nunique()
    log(f"postings with no skills row (excluded): {postings_no_skills:,}")
    log(f"orphan skills rows (no posting): {orphan_skills:,}")

    # --- exclusion rules --------------------------------------------------
    # Missing critical data: blank job_title, or blank/empty skills string.
    merged["job_title"] = merged["job_title"].str.strip()
    merged["job_skills"] = merged["job_skills"].str.strip()
    n_before = len(merged)

    missing_title = merged["job_title"].eq("")
    empty_skills = merged["job_skills"].eq("")
    merged = merged[~(missing_title | empty_skills)]
    excluded_title = int(missing_title.sum())
    excluded_skills = int(empty_skills.sum())
    log(f"excluded missing job_title: {excluded_title:,}")
    log(f"excluded missing/empty skills: {excluded_skills:,}")

    # --- dates ------------------------------------------------------------
    merged["date"] = pd.to_datetime(merged["first_seen"], errors="coerce", utc=True)
    bad_dates = merged["date"].isna()
    n_bad = int(bad_dates.sum())
    merged = merged[~bad_dates]
    merged["year"] = merged["date"].dt.year
    merged["month"] = merged["date"].dt.to_period("M").astype(str)
    log(f"excluded invalid first_seen dates: {n_bad:,}")

    # --- experience proxy -------------------------------------------------
    lvl = merged["job_level"].str.strip().str.lower()
    merged["experience_band"] = lvl.map(lambda v: JOB_LEVEL_BAND.get(v, (None, None))[0])
    merged["experience_years_proxy"] = lvl.map(
        lambda v: JOB_LEVEL_BAND.get(v, (None, None))[1]
    )
    # median-impute the proxy (methodology: median imputation, counts documented)
    n_imputed = int(merged["experience_years_proxy"].isna().sum())
    med = merged["experience_years_proxy"].median()
    merged["experience_years_proxy"] = merged["experience_years_proxy"].fillna(med)
    log(f"experience proxy median-imputed: {n_imputed:,} (median={med:.1f})")

    retained = len(merged)
    # retention rate = retained postings / raw postings (reported in Table 4.1 and Section 4.2.2)
    retention_rate = 100.0 * retained / raw_postings
    log(f"RETAINED: {retained:,}")
    log(f"RETENTION RATE (retained / raw_postings): {retention_rate:.2f}%")

    # --- persist ----------------------------------------------------------
    merged.to_pickle(MERGED_CLEAN)
    log(f"wrote {MERGED_CLEAN} ({retained:,} rows)")

    quality = pd.DataFrame(
        [
            ("raw_postings", raw_postings),
            ("raw_skills_rows", raw_skills),
            ("raw_all_sources", raw_total),
            ("duplicate_postings_removed", int(dup_postings)),
            ("duplicate_skills_removed", int(dup_skills)),
            ("postings_without_skills_row", int(postings_no_skills)),
            ("orphan_skills_rows", int(orphan_skills)),
            ("excluded_missing_job_title", excluded_title),
            ("excluded_missing_skills", excluded_skills),
            ("excluded_invalid_date", n_bad),
            ("experience_proxy_imputed", n_imputed),
            ("retained_postings", retained),
            ("retention_rate_pct", round(retention_rate, 2)),
        ],
        columns=["metric", "value"],
    )
    save_csv(quality, "data_quality.csv")

    # per-column missingness (before imputation of experience proxy)
    miss = pd.DataFrame(
        {
            "column": merged.columns,
            "missing": merged.isna().sum().values,
            "missing_pct": (100.0 * merged.isna().mean()).round(3).values,
        }
    )
    save_csv(miss, "missingness.csv")


if __name__ == "__main__":
    main()
