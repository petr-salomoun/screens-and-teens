"""
ATUS 2003-2023: Time Displacement Analysis
============================================
Tests H3: Has screen time displaced sleep, exercise, reading, and socializing?
Examines era-based trends: pre-smartphone (2003-2007), early smartphone (2008-2012),
mature smartphone (2013-2017), short-video/TikTok era (2018-2023).

Key activity codes (minutes/day):
- t120301: TV watching
- t120307: Computer use for leisure (excl games)
- t120308: Playing games (video/computer)
- t120312: Social media (available 2010+)
- t0101xx: Sleep
- t1301xx: Sports/exercise/recreation
- t1202xx: Reading for personal interest
- t120101: Socializing and communicating
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path

# Paths
DATA_PATH = Path("/home/salomounp/private/AI/science/screentime/data/raw/atus/atussum/atussum_0323.dat")
OUTPUT_DIR = Path("/home/salomounp/private/AI/science/screentime/analysis/outputs/atus")
FIGURE_DIR = Path("/home/salomounp/private/AI/science/screentime/analysis/figures/atus")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("Loading ATUS data...")
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df):,} respondents, {len(df.columns)} variables")
print(f"Years: {sorted(df['TUYEAR'].unique())}")

# Derive key time-use variables (all in minutes/day)
# Screen time
df['tv_min'] = df['t120301']
df['computer_leisure_min'] = df['t120307'] if 't120307' in df.columns else 0
df['games_min'] = df['t120308'] if 't120308' in df.columns else 0

# Social media (may not be available all years)
if 't120312' in df.columns:
    df['social_media_min'] = df['t120312']
else:
    df['social_media_min'] = 0

# Total screen leisure
df['total_screen_min'] = df['tv_min'] + df['computer_leisure_min'] + df['games_min'] + df['social_media_min']

# Sleep: sum of all t0101xx codes
sleep_cols = [c for c in df.columns if c.startswith('t0101')]
df['sleep_min'] = df[sleep_cols].sum(axis=1)

# Exercise: sum of all t1301xx codes
exercise_cols = [c for c in df.columns if c.startswith('t1301')]
df['exercise_min'] = df[exercise_cols].sum(axis=1)

# Reading for personal interest: sum of t1202xx codes
reading_cols = [c for c in df.columns if c.startswith('t1202')]
df['reading_min'] = df[reading_cols].sum(axis=1)

# Socializing: t120101 (socializing/communicating with others)
if 't120101' in df.columns:
    df['socializing_min'] = df['t120101']
else:
    df['socializing_min'] = 0

# Define eras
def assign_era(year):
    if year <= 2007:
        return '1_Pre-smartphone (2003-2007)'
    elif year <= 2012:
        return '2_Early smartphone (2008-2012)'
    elif year <= 2017:
        return '3_Mature smartphone (2013-2017)'
    else:
        return '4_TikTok era (2018-2023)'

df['era'] = df['TUYEAR'].apply(assign_era)

# Demographics
df['age'] = df['TEAGE']
df['female'] = (df['TESEX'] == 2).astype(int)
df['youth'] = ((df['age'] >= 15) & (df['age'] <= 24)).astype(int)

# Weight
df['weight'] = df['TUFNWGTP']

# ============================================================
# ANALYSIS 1: Yearly weighted means for all ages
# ============================================================
print("\n=== YEARLY TRENDS (ALL AGES) ===")

activities = ['tv_min', 'computer_leisure_min', 'games_min', 'social_media_min', 
              'total_screen_min', 'sleep_min', 'exercise_min', 'reading_min', 'socializing_min']

yearly_all = []
for year, grp in df.groupby('TUYEAR'):
    row = {'year': year, 'n': len(grp)}
    for act in activities:
        weighted_mean = np.average(grp[act], weights=grp['weight'])
        row[act] = round(weighted_mean, 1)
    yearly_all.append(row)

yearly_all_df = pd.DataFrame(yearly_all)
print(yearly_all_df.to_string(index=False))
yearly_all_df.to_csv(OUTPUT_DIR / 'yearly_trends_all_ages.csv', index=False)

# ============================================================
# ANALYSIS 2: Yearly weighted means for YOUTH (15-24)
# ============================================================
print("\n=== YEARLY TRENDS (YOUTH 15-24) ===")

youth_df = df[df['youth'] == 1]
yearly_youth = []
for year, grp in youth_df.groupby('TUYEAR'):
    row = {'year': year, 'n': len(grp)}
    for act in activities:
        weighted_mean = np.average(grp[act], weights=grp['weight'])
        row[act] = round(weighted_mean, 1)
    yearly_youth.append(row)

yearly_youth_df = pd.DataFrame(yearly_youth)
print(yearly_youth_df.to_string(index=False))
yearly_youth_df.to_csv(OUTPUT_DIR / 'yearly_trends_youth.csv', index=False)

# ============================================================
# ANALYSIS 3: Era comparisons (all ages)
# ============================================================
print("\n=== ERA COMPARISONS (ALL AGES) ===")

era_all = []
for era, grp in df.groupby('era'):
    row = {'era': era, 'n': len(grp)}
    for act in activities:
        weighted_mean = np.average(grp[act], weights=grp['weight'])
        row[act] = round(weighted_mean, 1)
    era_all.append(row)

era_all_df = pd.DataFrame(era_all)
print(era_all_df.to_string(index=False))
era_all_df.to_csv(OUTPUT_DIR / 'era_comparisons_all.csv', index=False)

# ============================================================
# ANALYSIS 4: Era comparisons (YOUTH 15-24)
# ============================================================
print("\n=== ERA COMPARISONS (YOUTH 15-24) ===")

era_youth = []
for era, grp in youth_df.groupby('era'):
    row = {'era': era, 'n': len(grp)}
    for act in activities:
        weighted_mean = np.average(grp[act], weights=grp['weight'])
        row[act] = round(weighted_mean, 1)
    era_youth.append(row)

era_youth_df = pd.DataFrame(era_youth)
print(era_youth_df.to_string(index=False))
era_youth_df.to_csv(OUTPUT_DIR / 'era_comparisons_youth.csv', index=False)

# ============================================================
# ANALYSIS 5: Displacement correlations by era
# Within each era, correlate total screen time with other activities
# ============================================================
print("\n=== DISPLACEMENT CORRELATIONS (YOUTH 15-24) ===")
print("Correlation of total_screen_min with other activities:")

displacement_targets = ['sleep_min', 'exercise_min', 'reading_min', 'socializing_min']

corr_results = []
for era, grp in youth_df.groupby('era'):
    row = {'era': era, 'n': len(grp)}
    for target in displacement_targets:
        r = grp['total_screen_min'].corr(grp[target])
        row[f'r_{target}'] = round(r, 3)
    corr_results.append(row)

corr_df = pd.DataFrame(corr_results)
print(corr_df.to_string(index=False))
corr_df.to_csv(OUTPUT_DIR / 'displacement_correlations_youth.csv', index=False)

# ============================================================
# ANALYSIS 6: Change from baseline (pre-smartphone era)
# ============================================================
print("\n=== CHANGE FROM PRE-SMARTPHONE BASELINE (YOUTH 15-24) ===")

baseline = era_youth_df[era_youth_df['era'].str.startswith('1_')].iloc[0]
change_df = era_youth_df.copy()
for act in activities:
    change_df[f'{act}_change'] = change_df[act] - baseline[act]
    change_df[f'{act}_pct_change'] = round((change_df[act] - baseline[act]) / baseline[act] * 100, 1)

print("\nAbsolute change in minutes/day from pre-smartphone era (youth 15-24):")
change_cols = ['era'] + [f'{act}_change' for act in activities]
print(change_df[change_cols].to_string(index=False))

print("\nPercent change from pre-smartphone era (youth 15-24):")
pct_cols = ['era'] + [f'{act}_pct_change' for act in activities]
print(change_df[pct_cols].to_string(index=False))

change_df.to_csv(OUTPUT_DIR / 'era_change_from_baseline_youth.csv', index=False)

# ============================================================
# ANALYSIS 7: Statistical tests - OLS regression of time trends
# ============================================================
print("\n=== TIME TREND REGRESSIONS (YOUTH 15-24) ===")
from scipy import stats

for act in ['total_screen_min', 'sleep_min', 'exercise_min', 'reading_min', 'socializing_min', 'tv_min']:
    yearly_vals = yearly_youth_df[['year', act]].dropna()
    slope, intercept, r, p, se = stats.linregress(yearly_vals['year'], yearly_vals[act])
    print(f"{act:25s}: slope={slope:+.2f} min/year, R²={r**2:.3f}, p={p:.4f}")

# ============================================================
# ANALYSIS 8: Generate figures
# ============================================================
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('ATUS 2003-2023: Time Use Trends (Youth 15-24)', fontsize=14, fontweight='bold')

    # Panel A: Screen time components
    ax = axes[0, 0]
    ax.plot(yearly_youth_df['year'], yearly_youth_df['tv_min'], 'r-o', label='TV', markersize=3)
    ax.plot(yearly_youth_df['year'], yearly_youth_df['computer_leisure_min'], 'b-s', label='Computer leisure', markersize=3)
    ax.plot(yearly_youth_df['year'], yearly_youth_df['games_min'], 'g-^', label='Games', markersize=3)
    ax.plot(yearly_youth_df['year'], yearly_youth_df['social_media_min'], 'm-d', label='Social media', markersize=3)
    ax.set_title('A) Screen Time Components')
    ax.set_ylabel('Minutes/day')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel B: Total screen vs displaced activities
    ax = axes[0, 1]
    ax.plot(yearly_youth_df['year'], yearly_youth_df['total_screen_min'], 'r-o', label='Total screen', markersize=3)
    ax.plot(yearly_youth_df['year'], yearly_youth_df['sleep_min'], 'b-s', label='Sleep', markersize=3)
    ax.plot(yearly_youth_df['year'], yearly_youth_df['reading_min'], 'g-^', label='Reading', markersize=3)
    ax.plot(yearly_youth_df['year'], yearly_youth_df['exercise_min'], 'purple', marker='d', label='Exercise', markersize=3)
    ax.set_title('B) Screen Time vs Displaced Activities')
    ax.set_ylabel('Minutes/day')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel C: Era comparison bars (youth)
    ax = axes[1, 0]
    era_labels = ['Pre-smart\n(03-07)', 'Early smart\n(08-12)', 'Mature smart\n(13-17)', 'TikTok\n(18-23)']
    x = np.arange(len(era_labels))
    width = 0.18
    ax.bar(x - 1.5*width, era_youth_df['total_screen_min'], width, label='Screen', color='red', alpha=0.7)
    ax.bar(x - 0.5*width, era_youth_df['sleep_min'], width, label='Sleep', color='blue', alpha=0.7)
    ax.bar(x + 0.5*width, era_youth_df['reading_min']*10, width, label='Reading (x10)', color='green', alpha=0.7)
    ax.bar(x + 1.5*width, era_youth_df['exercise_min'], width, label='Exercise', color='purple', alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(era_labels, fontsize=8)
    ax.set_title('C) Era Comparison (Youth 15-24)')
    ax.set_ylabel('Minutes/day')
    ax.legend(fontsize=8)

    # Panel D: Percent change from baseline
    ax = axes[1, 1]
    acts_for_plot = ['total_screen_min', 'sleep_min', 'exercise_min', 'reading_min']
    colors = ['red', 'blue', 'purple', 'green']
    labels = ['Total screen', 'Sleep', 'Exercise', 'Reading']
    for i, (act, color, label) in enumerate(zip(acts_for_plot, colors, labels)):
        pct_vals = change_df[f'{act}_pct_change'].values
        ax.bar(x + (i-1.5)*width, pct_vals, width, label=label, color=color, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(era_labels, fontsize=8)
    ax.set_title('D) % Change from Pre-Smartphone Baseline (Youth)')
    ax.set_ylabel('% change')
    ax.axhline(0, color='black', linewidth=0.5)
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'atus_time_displacement_trends.png', dpi=150, bbox_inches='tight')
    print(f"\nFigure saved to {FIGURE_DIR / 'atus_time_displacement_trends.png'}")

except ImportError:
    print("matplotlib not available, skipping figures")

print("\n=== ANALYSIS COMPLETE ===")
print(f"Outputs saved to: {OUTPUT_DIR}")
