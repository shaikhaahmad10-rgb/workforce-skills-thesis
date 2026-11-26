"""04_eda_clusters.py — RQ2: cross-sectional skill analysis + K-means clustering.

The postings data is a single snapshot (no dates), so "temporal trends" are reported via
the WBG LinkedIn Digital Data time series in 05/06 instead. Here we do the real
cross-sectional work: top-skill frequency, industry/geography breakdowns, and K-means
clustering on skill co-occurrence (elbow + silhouette).

Inputs:  data/skills_long.pkl, results/skill_freq.csv
Outputs: results/rq2_*.csv, figures/rq2_elbow_silhouette.png
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples

from common import SKILLS_LONG, RESULTS_DIR, FIGURES_DIR, save_csv, save_json, log, set_seed

set_seed()

TOP_N_FREQ = 15
TOP_N_CLUSTER = 300
K_RANGE = range(2, 13)


def main() -> None:
    log("loading skill-level data ...")
    long = pd.read_pickle(SKILLS_LONG)
    freq = pd.read_csv(RESULTS_DIR / "skill_freq.csv")

    n_postings = long["job_link"].nunique()
    log(f"skill mentions: {len(long):,}; unique postings: {n_postings:,}")

    # --- 4.3.1 frequency --------------------------------------------------
    top = freq.head(TOP_N_FREQ)[["rank", "skill", "postings", "share_pct", "tfidf_mean"]].copy()
    save_csv(top, "rq2_skill_freq_top15.csv")

    # --- industry-level top skills ---------------------------------------
    ind_top = (
        long.groupby(["industry_section_name", "skill"])["job_link"]
        .nunique().reset_index(name="postings")
    )
    ind_top["rank"] = ind_top.groupby("industry_section_name")["postings"].rank(
        ascending=False, method="first"
    )
    ind_top = ind_top[ind_top["rank"] <= 5].sort_values(["industry_section_name", "rank"])
    save_csv(ind_top, "rq2_industry_top_skills.csv")

    # --- geography-level top skills --------------------------------------
    geo_top = (
        long.groupby(["search_country", "skill"])["job_link"]
        .nunique().reset_index(name="postings")
    )
    geo_top["rank"] = geo_top.groupby("search_country")["postings"].rank(
        ascending=False, method="first"
    )
    geo_top = geo_top[geo_top["rank"] <= 5].sort_values(["search_country", "rank"])
    save_csv(geo_top, "rq2_country_top_skills.csv")

    # --- K-means clustering on skill co-occurrence ------------------------
    log(f"building co-occurrence matrix for top {TOP_N_CLUSTER} skills ...")
    top_skills = freq.head(TOP_N_CLUSTER)["skill"].tolist()
    sub = long[long["skill"].isin(top_skills)]
    rows = sub["skill"].astype("category").cat.codes.values
    cols = sub["job_link"].astype("category").cat.codes.values
    X = sp.csr_matrix((np.ones(len(sub)), (rows, cols)))
    cooc = (X @ X.T).toarray().astype(float)
    norms = np.sqrt(np.diag(cooc)) + 1e-12
    sim = cooc / np.outer(norms, norms)

    inertias, sils = [], []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=0, n_init=10)
        labels = km.fit_predict(sim)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(sim, labels, metric="euclidean"))

    best_k = list(K_RANGE)[int(np.argmax(sils))]
    log(f"best k by silhouette = {best_k} (silhouette = {max(sils):.3f})")

    km = KMeans(n_clusters=best_k, random_state=0, n_init=10)
    labels = km.fit_predict(sim)
    sil_vals = silhouette_samples(sim, labels)

    sk = pd.DataFrame({"skill": top_skills, "cluster": labels, "silhouette": sil_vals})
    sk["freq"] = sk["skill"].map(dict(zip(freq["skill"], freq["postings"])))
    cl_summary = []
    for c in range(best_k):
        members = sk[sk["cluster"] == c]
        dominant = ", ".join(members.sort_values("freq", ascending=False)["skill"].head(5))
        cl_summary.append({
            "cluster": c,
            "size": len(members),
            "silhouette_mean": round(float(members["silhouette"].mean()), 3),
            "dominant_skills": dominant,
        })
    cl_summary = pd.DataFrame(cl_summary)
    save_csv(sk.sort_values(["cluster", "freq"], ascending=[True, False]), "rq2_clusters.csv")
    save_csv(cl_summary, "rq2_cluster_summary.csv")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(list(K_RANGE), inertias, marker="o")
    ax[0].set_title("Elbow (inertia)"); ax[0].set_xlabel("k"); ax[0].grid(alpha=0.3)
    ax[1].plot(list(K_RANGE), sils, marker="o", color="tab:orange")
    ax[1].axvline(best_k, color="r", ls="--", alpha=0.7)
    ax[1].set_title("Silhouette score"); ax[1].set_xlabel("k"); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "rq2_elbow_silhouette.png", dpi=130)
    plt.close(fig)
    log("wrote figures/rq2_elbow_silhouette.png")

    save_json({
        "n_postings": int(n_postings),
        "best_k": int(best_k),
        "best_silhouette": round(float(max(sils)), 4),
        "silhouettes": {str(k): round(float(s), 4) for k, s in zip(K_RANGE, sils)},
        "cluster_summary": cl_summary.to_dict(orient="records"),
    }, "rq2_clusters.json")
    log("RQ2 complete.")


if __name__ == "__main__":
    main()
