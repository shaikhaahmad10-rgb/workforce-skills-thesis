"""Shared paths, seeds, and helpers for the workforce-skills analysis pipeline.

All scripts import from here so paths and settings stay in one place.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Works whether the scripts sit in a src/ folder or directly in the project folder
ROOT = Path(__file__).resolve().parent
if ROOT.name == "src":
    ROOT = ROOT.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
SRC_DIR = Path(__file__).resolve().parent

for _d in (RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RAW_POSTINGS = DATA_DIR / "linkedin_job_postings.csv"
RAW_SKILLS = DATA_DIR / "job_skills.csv"
ISIC_MAPPING = DATA_DIR / "linkedin_to_isic_rev_4_industry_mapping_0.csv"
SKILL_PENETRATION = DATA_DIR / "public_use-skill-penetration.xlsx"

MERGED_CLEAN = DATA_DIR / "merged_clean.pkl"
SKILLS_LONG = DATA_DIR / "skills_long.pkl"
SYNTHETIC = DATA_DIR / "synthetic_50k.csv"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 20240917
RNG = np.random.default_rng(SEED)


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    try:
        import random
        random.seed(seed)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Logging helper
# ---------------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[pipeline] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Result-writing helpers (CSV + JSON, deterministic formatting)
# ---------------------------------------------------------------------------
def save_csv(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    path = RESULTS_DIR / name
    df.to_csv(path, index=index)
    log(f"wrote {path} ({len(df)} rows)")
    return path


def save_json(obj: dict, name: str) -> Path:
    path = RESULTS_DIR / name

    class NpEncoder(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return super().default(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, cls=NpEncoder)
    log(f"wrote {path}")
    return path


# ---------------------------------------------------------------------------
# Controlled skill vocabulary + synonym map (Ch.3 §3.6 step 4)
# ---------------------------------------------------------------------------
SYNONYMS = {
    "ml": "machine learning",
    "machine-learning": "machine learning",
    "deep learning": "deep learning",
    "artificial intelligence": "artificial intelligence",
    "ai": "artificial intelligence",
    "data analysis": "data analysis",
    "data analytics": "data analysis",
    "data analyst": "data analysis",
    "data science": "data science",
    "cloud computing": "cloud computing",
    "cloud": "cloud computing",
    "aws": "aws",
    "amazon web services": "aws",
    "azure": "azure",
    "gcp": "google cloud",
    "google cloud platform": "google cloud",
    "sql": "sql",
    "python": "python",
    "java": "java",
    "javascript": "javascript",
    "js": "javascript",
    "communication": "communication",
    "communication skills": "communication",
    "problem solving": "problem solving",
    "problem-solving": "problem solving",
    "problemsolving": "problem solving",
    "critical thinking": "critical thinking",
    "leadership": "leadership",
    "project management": "project management",
    "customer service": "customer service",
    "customerservice": "customer service",
    "team collaboration": "team collaboration",
    "teamwork": "team collaboration",
    "team work": "team collaboration",
    "interpersonal skills": "interpersonal skills",
    "time management": "time management",
    "attention to detail": "attention to detail",
    "excel": "excel",
    "tableau": "tableau",
    "power bi": "power bi",
    "business analysis": "business analysis",
    "data engineering": "data engineering",
    "devops": "devops",
    "cybersecurity": "cybersecurity",
    "cyber security": "cybersecurity",
    "database management": "database management",
    "statistics": "statistics",
    "statistical analysis": "statistics",
}

# The "emerging / future" skill family used for the label definition in RQ3.
TECH_SKILLS = {
    "machine learning", "deep learning", "artificial intelligence", "data science",
    "data analysis", "cloud computing", "aws", "azure", "google cloud", "python",
    "sql", "data engineering", "devops", "cybersecurity", "tableau", "power bi",
}


def normalize_skill(s: str) -> str:
    """Lowercase, strip, collapse hyphens/whitespace, and map synonyms to a controlled term."""
    if not isinstance(s, str):
        return ""
    t = s.strip().lower()
    t = t.replace("-", " ")  # "problem-solving" -> "problem solving"
    t = " ".join(t.split())
    return SYNONYMS.get(t, t)


def make_date_col(df: pd.DataFrame, col: str = "first_seen") -> pd.DataFrame:
    """Parse a date-ish column into a normalized datetime, coercing errors to NaT."""
    df = df.copy()
    df["date"] = pd.to_datetime(df[col], errors="coerce", utc=True)
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.to_period("M").astype(str)
    return df


if __name__ == "__main__":
    log(f"ROOT = {ROOT}")
    log(f"DATA_DIR = {DATA_DIR}")
    log(f"python = {sys.version}")
    log(f"pandas = {pd.__version__}")
    log(f"numpy = {np.__version__}")
