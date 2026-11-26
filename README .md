# Predicting Emerging Workforce Skills Using LinkedIn Data

Analysis code for the MS thesis by Shaikha Ahmed Alsaadi Aldarmaki, Rochester Institute of Technology Dubai (2026).

## Data (not included, download from the sources)
Put these files in a `data/` folder inside this project folder:

| File | Source |
|---|---|
| `linkedin_job_postings.csv`, `job_skills.csv` | Kaggle: 1.3M LinkedIn Jobs & Skills (2024), https://www.kaggle.com/datasets/asaniczka/1-3m-linkedin-jobs-and-skills-2024 |
| `public_use-skill-penetration.xlsx`, `public_use-industry-employment-growth.xlsx`, `linkedin_to_isic_rev_4_industry_mapping_0.csv` | Kaggle: LinkedIn Digital Data (World Bank Group), https://www.kaggle.com/datasets/salehahmedrony/linkedin-digital-data |

## Run order
```
pip install -r requirements.txt
python 00_setup.py         # environment check
python 01_load_clean.py    # load, join, clean, data-quality report (Table 4.1)
python 02_skills_nlp.py    # skill normalisation, industry inference, TF-IDF, frequencies (Table 4.2)
python 03_synthetic.py     # 50,000 synthetic records for pipeline validation only
python 04_eda_clusters.py  # skill frequency and K-means co-occurrence clusters (Table 4.3, Figures 4.1-4.3)
python 06_bias_gaps.py     # RQ4 bias checks (KS test) and RQ5 indicative skill-gap index (Table 4.6)
python 09_supply_trend.py   # World Bank supply-side trend summary
python 10_forecast.py      # naive / drift / ETS / ARIMA comparison and forecasts (Tables 4.4-4.5, Figure 4.4)
python 20_charts.py        # Figures 4.1, 4.5, 4.6
```
`results/skill_freq.csv` and `results/skill_monthly.csv` (over 100 MB) are not included; `02_skills_nlp.py` recreates them.

The result files and charts from the thesis run are included in this repository. Re-running the scripts writes new outputs to `results/` (CSV/JSON) and `figures/` (PNG). A fixed random seed (`common.py`) makes runs reproducible.

`05_models.py` and `08_save_models.py` contain an exploratory Random Forest classifier and linear regression. These were not reported in the thesis because the posting data lack the temporal ground truth needed to validate them (see `manifest.json`).
