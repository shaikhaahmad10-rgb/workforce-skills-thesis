"""02_skills_nlp.py — Skill normalization, industry inference, TF-IDF, frequencies.

Inputs:  data/merged_clean.pkl, data/linkedin_to_isic_rev_4_industry_mapping_0.csv
Outputs: data/postings_enriched.pkl, data/skills_long.csv,
         results/skill_freq.csv, results/skill_monthly.csv
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings("ignore")

from common import (
    MERGED_CLEAN, ISIC_MAPPING, SKILLS_LONG, save_csv, log, set_seed,
    normalize_skill, SYNONYMS, TECH_SKILLS,
)

set_seed()

POSTINGS_ENRICHED = MERGED_CLEAN.parent / "postings_enriched.pkl"

# Ordered keyword rules: (regex, isic_section, isic_section_name). Earlier wins.
INDUSTRY_RULES = [
    (r"\b(software|backend|frontend|full.?stack|devops|data engineer|data scien|machine learning|cloud|cyber|it |information technol|web devel|mobile devel|programmer|database|network engin|systems engin|sre|site reliab)", "J", "Information and communication"),
    (r"\b(civil engineer|construction|contractor|masonry|carpentr|electrician|plumb|building inspector|architectural)", "F", "Construction"),
    (r"\b(mechanical engineer|manufactur|production|assembly|machin|fabrication|factory|industrial engineer|quality engineer|process engineer|chemical engineer|automotive)", "C", "Manufacturing"),
    (r"\b(nurse|physician|doctor|medical|clinical|pharmac|dental|therap|healthcare|health |caregiver|hospital|patient|surg|mental health|social work|veterinar|psycholog)", "Q", "Human health and social work"),
    (r"\b(financ|bank|accountant|accounting|audit|insurance|investment|tax |credit|mortgage|actuar|treasur|underwrit|compliance|wealth)", "K", "Financial and insurance activities"),
    (r"\b(teacher|teaching|professor|educat|school|university|tutor|academ|curriculum|instructor|dean|student|campus|learning)", "P", "Education"),
    (r"\b(legal|lawyer|attorney|paralegal|law |litigat|counsel|legal)", "M", "Professional, scientific and technical"),
    (r"\b(retail|store |merchandis|cashier|wholesale|e-?commerce|shop|sales associate|grocery|supermarket)", "G", "Wholesale and retail trade"),
    (r"\b(hotel|restaurant|chef|cook|hospitality|catering|food service|tourism|barista|waitstaff|server|hostess|kitchen)", "I", "Accommodation and food service"),
    (r"\b(transport|logistic|truck|driver|delivery|supply chain|warehouse|fleet|shipping|freight|dispatch|distribution|forklift)", "H", "Transportation and storage"),
    (r"\b(mining|mine |oil|gas|petroleum|geolog|drilling|refinery|energy engineer|power plant|solar|wind energy|renewable)", "B", "Mining and quarrying"),
    (r"\b(farm|agricultur|ranch|crop|livestock|forestry|fishing|agronom|veterinar)", "A", "Agriculture, forestry and fishing"),
    (r"\b(real estate|property|leasing|realtor|property manager)", "L", "Real estate activities"),
    (r"\b(recruit|human resources|hr |talent|consult|market(ing)?|advertis|public relation|designer|architect|research|analyst|account manager)", "M", "Professional, scientific and technical"),
    (r"\b(administrat|office |clerk|reception|secretary|assistant|call center|customer service|data entry|front desk)", "N", "Administrative and support service"),
    (r"\b(government|public administration|defense|military|policy|civic|federal|state agency)", "O", "Public administration and defence"),
    (r"\b(repair|maintenance|beauty|salon|personal service|laundry|funeral|automotive service|janitor|cleaner|custod)", "S", "Other service activities"),
    (r"\b(media|entertainment|music|film|sports|recreation|fashion|gaming|video|broadcast|journalis)", "R", "Arts, entertainment and recreation"),
    (r"\b(telecom|telecommunication|internet service|wireless|isp)", "J", "Information and communication"),
]


def infer_industry(series: pd.Series) -> pd.DataFrame:
    """Return a DataFrame with isic_section + industry_section_name per row."""
    text = series.astype(str).str.lower()
    sec = pd.Series("U", index=series.index, dtype="object")
    name = pd.Series("Unknown", index=series.index, dtype="object")
    for pat, code, label in INDUSTRY_RULES:
        mask = sec.eq("U") & text.str.contains(pat, regex=True, na=False)
        sec[mask] = code
        name[mask] = label
    return pd.DataFrame({"isic_section": sec, "industry_section_name": name}, index=series.index)


def main() -> None:
    log("loading merged_clean ...")
    df = pd.read_pickle(MERGED_CLEAN)
    log(f"rows: {len(df):,}")

    # --- industry inference ----------------------------------------------
    searchable = df["job_title"] + " " + df["company"] + " " + df["search_position"]
    ind = infer_industry(searchable)
    df["isic_section"] = ind["isic_section"].values
    df["industry_section_name"] = ind["industry_section_name"].values
    covered = (df["isic_section"] != "U").mean() * 100
    log(f"industry inferred for {covered:.1f}% of postings (rest = Unknown/U)")

    # --- skill normalization ---------------------------------------------
    def split_skills(s):
        if not isinstance(s, str) or not s.strip():
            return []
        return [x.strip() for x in s.split(",") if x.strip()]

    df["skill_list_norm"] = df["job_skills"].map(
        lambda s: [normalize_skill(x) for x in split_skills(s) if normalize_skill(x)]
    )
    # free heavy columns we no longer need
    df = df.drop(columns=[
        "job_skills", "last_processed_time", "got_summary", "got_ner",
        "is_being_worked", "first_seen",
    ])

    # --- persist enriched postings (without list columns) -----------------
    postings_cols = [
        "job_link", "job_title", "company", "job_location", "search_country",
        "search_city", "search_position", "job_level", "job_type", "date",
        "year", "month", "experience_band", "experience_years_proxy",
        "isic_section", "industry_section_name",
    ]
    df[postings_cols].to_pickle(POSTINGS_ENRICHED)
    log(f"wrote {POSTINGS_ENRICHED}")

    # --- explode to a MINIMAL skill-level long table ----------------------
    sub = df[[
        "job_link", "skill_list_norm", "month", "year", "isic_section",
        "industry_section_name", "search_country", "experience_years_proxy",
    ]].rename(columns={"skill_list_norm": "skill"})
    long = sub.explode("skill")
    long = long[long["skill"].astype(bool)]
    del sub
    long.to_pickle(SKILLS_LONG)
    log(f"wrote {SKILLS_LONG} ({len(long):,} skill mentions)")

    # --- skill frequency ---------------------------------------------------
    n_postings = df["job_link"].nunique()
    freq = (
        long.groupby("skill")
        .agg(postings=("job_link", "nunique"))
        .reset_index()
        .sort_values("postings", ascending=False)
    )
    freq["share_pct"] = (100.0 * freq["postings"] / n_postings).round(3)
    freq["rank"] = range(1, len(freq) + 1)
    freq["is_tech"] = freq["skill"].isin(TECH_SKILLS)

    # --- TF-IDF weighting ---------------------------------------------------
    vocab = freq[freq["postings"] >= 50]["skill"].tolist()
    log(f"TF-IDF vocabulary size: {len(vocab):,} (skills with >=50 postings)")
    docs = df["skill_list_norm"].map(lambda xs: " | ".join(xs))
    tfidf = TfidfVectorizer(
        vocabulary=vocab, lowercase=False,
        tokenizer=lambda x: x.split(" | "), token_pattern=None,
    )
    X = tfidf.fit_transform(docs)
    mean_tfidf = np.asarray(X.mean(axis=0)).ravel()
    tfidf_weight = dict(zip(tfidf.get_feature_names_out(), mean_tfidf))
    freq["tfidf_mean"] = freq["skill"].map(tfidf_weight)
    save_csv(freq, "skill_freq.csv")
    del docs, X, df

    # --- monthly frequency per skill (for time series + emerging label) ----
    monthly = (
        long.groupby(["skill", "month"])
        .agg(postings=("job_link", "nunique"))
        .reset_index()
    )
    monthly["year"] = monthly["month"].str[:4].astype(int)
    save_csv(monthly, "skill_monthly.csv")

    # quick summary
    log(f"unique normalized skills: {len(freq):,}")
    log("top 10 skills:")
    for _, r in freq.head(10).iterrows():
        log(f"  {r['rank']:>2}. {r['skill']:<25} {r['postings']:>9,}  {r['share_pct']:>6.2f}%")


if __name__ == "__main__":
    main()
