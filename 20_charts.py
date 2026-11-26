"""20_charts.py — Generate four result figures from real data.

1. fig_top_skills.png       - Top-15 skills by posting frequency (horizontal bar).
2. fig_skill_gap.png        - Skill-gap index diverging bar (shortage vs surplus).
3. fig_forecast_series.png  - 2019 actual + naive forecast 2020-2021 for top emerging groups.
4. fig_cooccurrence.png     - Jaccard co-occurrence heatmap of the top-15 skills.

All inputs come from results/*.csv and data/public_use-skill-penetration.xlsx.
"""
from __future__ import annotations

import ast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import scipy.sparse as sp

from common import (
    SKILL_PENETRATION,
    SKILLS_LONG,
    RESULTS_DIR,
    FIGURES_DIR,
    log,
    set_seed,
)

set_seed()

DPI = 130


def fig_top_skills() -> None:
    df = pd.read_csv(RESULTS_DIR / "rq2_skill_freq_top15.csv")
    df = df.sort_values("share_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(df["skill"], df["share_pct"], color="tab:blue", alpha=0.85)
    ax.set_xlabel("Share of postings mentioning the skill (%)")
    ax.set_title("Top 15 skills by posting frequency")
    ax.xaxis.set_major_formatter(mtick.FormatStrFormatter("%.0f%%"))
    for b, v in zip(bars, df["share_pct"]):
        ax.text(v + 0.3, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, df["share_pct"].max() * 1.12)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_top_skills.png", dpi=DPI)
    plt.close(fig)
    log("wrote figures/fig_top_skills.png")


def fig_skill_gap() -> None:
    df = pd.read_csv(RESULTS_DIR / "rq5_skill_gap.csv")
    df = df.sort_values("gap_index", ascending=True)
    colors = ["#e08a1e" if g < 0 else "#2f6fc4" for g in df["gap_index"]]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(df["skill"], df["gap_index"], color=colors, alpha=0.85)
    ax.axvline(0, color="black", lw=0.9)
    ax.set_xlabel("Index (normalised demand share - normalised supply share, percentage points)")
    ax.set_title("Indicative skill-gap index: relative demand vs supply share")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2f6fc4", label="Demand share > supply share"),
                       Patch(color="#e08a1e", label="Supply share > demand share")], fontsize=8, loc="lower right")
    for y, v in zip(range(len(df)), df["gap_index"]):
        ax.text(v + (0.3 if v >= 0 else -0.3), y, f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_skill_gap.png", dpi=DPI)
    plt.close(fig)
    log("wrote figures/fig_skill_gap.png")


def _load_skill_series() -> pd.DataFrame:
    xl = pd.ExcelFile(SKILL_PENETRATION)
    sheet = next(s for s in xl.sheet_names if "Skill Penetration" in s)
    sp = pd.read_excel(SKILL_PENETRATION, sheet_name=sheet)
    sp.columns = [str(c).strip() for c in sp.columns]
    sp["skill_group_penetration_rate"] = pd.to_numeric(sp["skill_group_penetration_rate"], errors="coerce")
    return sp.groupby(["skill_group_name", "year"])["skill_group_penetration_rate"].mean().reset_index()


def fig_forecast_series() -> None:
    """Figure 4.5: 2019 actual penetration and the selected naive forecasts for 2020-2021."""
    emerging = pd.read_csv(RESULTS_DIR / "forecast_emerging.csv")
    top = emerging.head(6)
    fig, ax = plt.subplots(figsize=(9, 5))
    cmap = plt.colormaps["tab10"]
    for i, (_, row) in enumerate(top.iterrows()):
        v = row["last_2019"]
        ax.plot([2019, 2020, 2021], [v, row["naive_forecast_2021"], row["naive_forecast_2021"]],
                marker="o", color=cmap(i), label=row["skill_group"])
    ax.axvline(2019.5, color="grey", lw=0.8, alpha=0.6)
    ax.set_xticks([2019, 2020, 2021])
    ax.set_ylabel("Skill-group penetration")
    ax.set_xlabel("Year")
    ax.set_title("2019 actual penetration and naive forecasts (2020-2021)")
    ax.legend(fontsize=8, loc="center right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_forecast_series.png", dpi=DPI)
    plt.close(fig)
    log("wrote figures/fig_forecast_series.png")


def fig_cooccurrence() -> None:
    freq = pd.read_csv(RESULTS_DIR / "skill_freq.csv")
    top = freq.head(15)["skill"].tolist()

    log("loading skills_long.pkl for co-occurrence (this is large) ...")
    long = pd.read_pickle(SKILLS_LONG)
    sub = long[long["skill"].isin(top)][["skill", "job_link"]]

    # unique posting -> index
    post_ids = sub["job_link"].astype("category")
    skill_ids = sub["skill"].astype("category")
    rows = skill_ids.cat.codes.values
    cols = post_ids.cat.codes.values
    X = sp.csr_matrix((np.ones(len(sub)), (rows, cols)))
    cooc = (X @ X.T).toarray().astype(float)          # count of postings containing both
    diag = np.diag(cooc)
    # Jaccard similarity
    denom = diag[:, None] + diag[None, :] - cooc
    jac = cooc / np.where(denom == 0, 1e-12, denom)
    np.fill_diagonal(jac, 0.0)

    order = list(skill_ids.cat.categories)
    jac_df = pd.DataFrame(jac, index=order, columns=order)

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(jac_df.values, cmap="viridis", vmin=0, vmax=float(np.nanmax(jac_df.values)))
    ax.set_xticks(range(len(order)))
    ax.set_yticks(range(len(order)))
    ax.set_xticklabels(order, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(order, fontsize=8)
    ax.set_title("Skill co-occurrence (Jaccard similarity) among the top 15 skills")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Jaccard similarity")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_cooccurrence.png", dpi=DPI)
    plt.close(fig)
    log("wrote figures/fig_cooccurrence.png")


def main() -> None:
    fig_top_skills()
    fig_skill_gap()
    fig_forecast_series()
    fig_cooccurrence()
    log("all four figures generated.")


if __name__ == "__main__":
    main()
