#!/usr/bin/env python3
"""
NSCH ADHD Trends analysis

Loads NSCH .dta topical files for years 2019,2020,2021,2022,2024 and computes
ADHD, anxiety, depression prevalence by year and age group. Tests whether
ADHD prevalence increased more steeply 2020-2024 versus 2019-2020 by
comparing slopes, and examines association between screentime and ADHD by year.

Saves outputs (tables) to analysis/outputs/adhd_trends/ and figures to
analysis/figures/adhd_trends/ and prints results.

This script is intended to be run in a non-interactive pipeline.
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns


DATA_DIR = Path("/home/salomounp/private/AI/science/screentime/data/raw/nsch/")
OUT_DIR = Path("/home/salomounp/private/AI/science/screentime/analysis/outputs/adhd_trends/")
FIG_DIR = Path("/home/salomounp/private/AI/science/screentime/analysis/figures/adhd_trends/")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def find_files():
    files = sorted(DATA_DIR.glob("*.dta"))
    return files


def extract_year(path: Path):
    m = re.search(r"(19|20)\d{2}", path.name)
    if m:
        return int(m.group(0))
    # fallback: look for 4-digit number
    m = re.search(r"(\d{4})", path.name)
    return int(m.group(1)) if m else None


def safe_col(df, candidates):
    """Return first matching column name in df from candidates (list).
    If none found, return None."""
    cols = set(df.columns.str.lower())
    for c in candidates:
        if c.lower() in cols:
            # return the actual column name with that lowercased name
            for real in df.columns:
                if real.lower() == c.lower():
                    return real
    return None


def load_and_standardize(path: Path):
    year = extract_year(path)
    df = pd.read_stata(str(path))
    # lower-case column names for easier matching
    df.columns = [c.lower() for c in df.columns]

    # key variables candidates
    var_map = {
        "age": ["sc_age_years", "age_years", "age"],
        "anx_ever": ["k2q31a", "k2q31_a", "anx_ever", "anxiety_ever"],
        "anx_curr": ["k2q31b", "k2q31_b", "anx_curr", "anxiety_currently"],
        "dep_ever": ["k2q32a", "k2q32_a", "dep_ever", "depression_ever"],
        "dep_curr": ["k2q32b", "k2q32_b", "dep_curr", "depression_currently"],
        "behav_ever": ["k2q33a", "k2q33_a", "behavioral_ever"],
        "adhd_ever": ["k2q34a", "k2q34_a", "adhd_ever", "ksad_ever"],
        "adhd_curr": ["k2q34b", "k2q34_b", "adhd_curr", "adhd_currently"],
        "screentime": ["screentime", "screen_time", "screen_time_hours", "screen_time_hrs"],
    }

    std = {"year": year}
    for key, candidates in var_map.items():
        col = safe_col(df, candidates)
        std[key] = df[col] if col is not None else pd.Series([pd.NA] * len(df))

    out = pd.DataFrame(std)
    # ensure numeric types where appropriate
    out["age"] = pd.to_numeric(out["age"], errors="coerce")
    out["screentime"] = pd.to_numeric(out["screentime"], errors="coerce")
    # standardize ADHD current indicator: treat 1 as yes, else 0 (handle missing)
    for col in ["adhd_curr", "anx_curr", "dep_curr", "adhd_ever", "anx_ever", "dep_ever", "behav_ever"]:
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    # create age_group
    out["age_group"] = pd.cut(out["age"], bins=[0, 5, 11, 17, 100], labels=["0-5", "6-11", "12-17", "18+"], right=True)
    return out


def compute_prevalence(df):
    # for each year and age_group, compute prevalence (proportion where adhd_curr==1)
    def prop(series):
        s = series.dropna()
        if len(s) == 0:
            return np.nan
        return (s == 1).sum() / len(s)

    grp = df.groupby(["year", "age_group"])
    results = []
    for (year, ageg), sub in grp:
        res = {
            "year": int(year),
            "age_group": str(ageg),
            "n": len(sub),
            "adhd_prev": prop(sub["adhd_curr"]),
            "anx_prev": prop(sub["anx_curr"]),
            "dep_prev": prop(sub["dep_curr"]),
        }
        results.append(res)
    return pd.DataFrame(results)


def slope_test(prevalence_df, age_group="6-11"):
    # Compare slope 2019-2020 and 2020-2024
    sub = prevalence_df[prevalence_df["age_group"] == age_group].dropna(subset=["adhd_prev"]).sort_values("year")
    # Fit linear slopes for the two intervals
    s1 = sub[sub["year"].between(2019, 2020)]
    s2 = sub[sub["year"].between(2020, 2024)]
    out = {}
    for label, s in [("2019_2020", s1), ("2020_2024", s2)]:
        if len(s) < 2:
            out[f"slope_{label}"] = np.nan
            out[f"se_{label}"] = np.nan
            out[f"n_{label}"] = len(s)
            continue
        model = sm.OLS(s["adhd_prev"], sm.add_constant(s["year"])).fit()
        out[f"slope_{label}"] = float(model.params["year"])
        out[f"se_{label}"] = float(model.bse["year"])
        out[f"n_{label}"] = int(len(s))
    # compute z-test for difference in slopes
    if not np.isnan(out.get("slope_2019_2020", np.nan)) and not np.isnan(out.get("slope_2020_2024", np.nan)):
        diff = out["slope_2020_2024"] - out["slope_2019_2020"]
        se_diff = np.sqrt(out["se_2019_2020"] ** 2 + out["se_2020_2024"] ** 2)
        z = diff / se_diff if se_diff > 0 else np.nan
        from scipy import stats

        p = 2 * (1 - stats.norm.cdf(abs(z))) if not np.isnan(z) else np.nan
        out.update({"slope_diff": diff, "se_diff": se_diff, "z": z, "p": p})
    else:
        out.update({"slope_diff": np.nan, "se_diff": np.nan, "z": np.nan, "p": np.nan})
    return out


def screentime_association(df):
    # For each year, fit logistic regression: adhd_curr ~ screentime + age (continuous)
    years = sorted(df["year"].unique())
    results = []
    for y in years:
        sub = df[df["year"] == y].dropna(subset=["adhd_curr", "screentime", "age"])
        if len(sub) < 20:
            results.append({"year": y, "n": len(sub), "coef": np.nan, "se": np.nan, "p": np.nan})
            continue
        # logistic regression using statsmodels
        sub = sub.copy()
        sub["adhd_bin"] = (sub["adhd_curr"] == 1).astype(int)
        try:
            model = smf.logit("adhd_bin ~ screentime + age", data=sub).fit(disp=False)
            coef = float(model.params["screentime"]) if "screentime" in model.params else np.nan
            se = float(model.bse["screentime"]) if "screentime" in model.bse else np.nan
            p = float(model.pvalues["screentime"]) if "screentime" in model.pvalues else np.nan
        except Exception as e:
            coef = se = p = np.nan
        results.append({"year": y, "n": len(sub), "coef": coef, "se": se, "p": p})
    return pd.DataFrame(results)


def make_plots(prev_df, assoc_df):
    sns.set(style="whitegrid")
    # line plot of adhd prevalence by year and age group
    plt.figure(figsize=(8, 5))
    plotdata = prev_df.copy()
    # filter age groups 6-11 and 12-17
    plotdata = plotdata[plotdata["age_group"].isin(["6-11", "12-17"])]
    sns.lineplot(data=plotdata, x="year", y="adhd_prev", hue="age_group", marker="o")
    plt.title("ADHD prevalence by year and age group")
    plt.ylabel("Prevalence (proportion)")
    plt.tight_layout()
    p1 = FIG_DIR / "adhd_prevalence_by_year_agegroup.png"
    plt.savefig(p1)
    plt.close()

    # bar chart of screentime-ADHD association by year (coef with errorbars)
    plt.figure(figsize=(8, 5))
    ad = assoc_df.dropna(subset=["coef"]).copy()
    if not ad.empty:
        plt.bar(ad["year"].astype(str), ad["coef"], yerr=ad["se"].fillna(0))
        plt.axhline(0, color="k", linewidth=0.6)
        plt.title("Screentime association with ADHD (logit coef) by year")
        plt.ylabel("Log-odds coef for screentime")
        plt.xlabel("Year")
        plt.tight_layout()
        p2 = FIG_DIR / "screentime_adhd_assoc_by_year.png"
        plt.savefig(p2)
        plt.close()
    else:
        print("No screentime association estimates to plot")
    return p1, (p2 if not ad.empty else None)


def main():
    files = find_files()
    print(f"Found files: {[str(f) for f in files]}")
    dfs = []
    for f in files:
        try:
            d = load_and_standardize(f)
            dfs.append(d)
            print(f"Loaded {f.name} with {len(d)} rows")
        except Exception as e:
            print(f"Failed to load {f}: {e}")

    if not dfs:
        print("No data loaded, exiting.")
        return

    all_df = pd.concat(dfs, ignore_index=True)
    # filter ages 6-17
    all_df = all_df[all_df["age"].between(6, 17, inclusive="both")]

    prev = compute_prevalence(all_df)
    prev.to_csv(OUT_DIR / "adhd_prevalence_by_year_agegroup.csv", index=False)
    print("Prevalence table:")
    print(prev.to_string(index=False))

    # slope test for age groups 6-11 and 12-17
    for ag in ["6-11", "12-17"]:
        st = slope_test(prev, age_group=ag)
        print(f"Slope test for age group {ag}:")
        print(st)
        # save
        pd.Series(st).to_csv(OUT_DIR / f"slope_test_{ag.replace('-', '_')}.csv")

    assoc = screentime_association(all_df)
    assoc.to_csv(OUT_DIR / "screentime_adhd_assoc_by_year.csv", index=False)
    print("Screentime-ADHD association by year:")
    print(assoc.to_string(index=False))

    # make plots
    fig1, fig2 = make_plots(prev, assoc)
    print(f"Saved figures: {fig1}, {fig2}")


if __name__ == "__main__":
    main()
