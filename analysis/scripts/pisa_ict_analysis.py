"""
PISA 2022: ICT Use, Academic Performance, and Well-Being
=========================================================
Analyzes PISA 2022 student questionnaire data for:
- Screen time (IC178) and social media use (IC184) associations with academic performance
- Life satisfaction (LIFESAT) and school belonging (BELONG) as well-being outcomes
- Cross-national variation in ICT-performance associations
- Dose-response patterns

N=613,744 students across 80 countries
"""

import pandas as pd
import numpy as np
from scipy import stats
import os

OUTPUT_DIR = '/home/salomounp/private/AI/science/screentime/analysis/outputs/pisa'
FIGURE_DIR = '/home/salomounp/private/AI/science/screentime/analysis/figures/pisa'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

# Load pre-extracted data
print("Loading PISA 2022 data...")
df = pd.read_parquet('/home/salomounp/private/AI/science/screentime/data/raw/pisa/pisa2022_selected.parquet')
print(f"Loaded: {len(df)} students, {df['CNT'].nunique()} countries")

# ============================================================
# Variable coding (from PISA 2022 codebook)
# ============================================================
# IC178: How much time do you typically spend using digital devices for the following activities on a typical WEEKDAY?
#   1=No time, 2=<1hr, 3=1-3hrs, 4=3-5hrs, 5=5-7hrs, 6=7+hrs
# IC178Q01JA = Playing video/online games
# IC178Q02JA = Using social networks
# IC178Q03JA = Browsing the internet (e.g. for entertainment)
# IC178Q04JA = Reading news online
# IC178Q05JA = Watching online videos/streaming
# IC178Q06JA = Doing homework/study
# IC178Q07JA = Checking/writing email

# IC184: How often do you use social media to do the following?
#   1=Never/almost never, 2=~1-2x/year, 3=~1-2x/month, 4=~1-2x/week, 5=Every day/almost every day, 6=Does not apply
# IC184Q01JA = Interact with friends/family
# IC184Q02JA = Follow news/current events
# IC184Q03JA = Share own content (photos, videos, music, etc.)
# IC184Q04JA = Follow or interact with brands, companies, organisations

# LIFESAT: Derived life satisfaction scale (standardized, mean≈0)
# BELONG: School belonging index (standardized)
# ST260Q01-03JA: Feelings about life (1=agree, 2=neither, 3=disagree) - "My life has clear meaning"
# ST004D01T: Sex (1=Female, 2=Male)

# ============================================================
# DATA PREPARATION
# ============================================================
print("\n--- Data Preparation ---")

# Recode sex
df['female'] = (df['ST004D01T'] == 1).astype(int)

# IC178 screen time: recode 6 ("not available") as NaN for items
for col in [f'IC178Q0{i}JA' for i in range(1,8)]:
    # Values 1-6 where 6 = 7+ hours; no "not available" code for IC178
    pass

# Create total leisure screen time: sum of IC178Q01 (gaming), Q02 (social networks), Q03 (browsing), Q05 (video)
leisure_cols = ['IC178Q01JA', 'IC178Q02JA', 'IC178Q03JA', 'IC178Q05JA']
df['screen_leisure'] = df[leisure_cols].mean(axis=1)  # mean across activities

# Social media intensity: IC178Q02JA (social networks time)
df['sm_time'] = df['IC178Q02JA']

# Social media engagement: mean of IC184 items (excluding "does not apply" = 6)
sm_engage_cols = [f'IC184Q0{i}JA' for i in range(1,5)]
for col in sm_engage_cols:
    df.loc[df[col] == 6, col] = np.nan
df['sm_engagement'] = df[sm_engage_cols].mean(axis=1)

# IC184Q01JA: social media for interacting with friends/family
df['sm_social'] = df['IC184Q01JA'].replace(6, np.nan)

# Total screen time (all IC178 items)
all_screen_cols = [f'IC178Q0{i}JA' for i in range(1,8)]
df['screen_total'] = df[all_screen_cols].mean(axis=1)

# Life meaning (ST260): recode so higher = more meaning
# 1=agree, 2=neither, 3=disagree -> reverse: 3=agree, 1=disagree
for col in ['ST260Q01JA', 'ST260Q02JA', 'ST260Q03JA']:
    df[col + '_r'] = 4 - df[col]
df['life_meaning'] = df[['ST260Q01JA_r', 'ST260Q02JA_r', 'ST260Q03JA_r']].mean(axis=1)

# OECD dummy
df['oecd'] = df['OECD'].astype(int)

print(f"Screen leisure mean: {df['screen_leisure'].mean():.2f}")
print(f"SM time mean: {df['sm_time'].mean():.2f}")
print(f"Life satisfaction N: {df['LIFESAT'].notna().sum()}")
print(f"BELONG N: {df['BELONG'].notna().sum()}")

# ============================================================
# ANALYSIS 1: Screen time dose-response with academic performance
# ============================================================
print("\n" + "="*60)
print("ANALYSIS 1: Screen Time Dose-Response → Academic Performance")
print("="*60)

# Use IC178Q02JA (social media time) as main predictor
# 1=No time, 2=<1hr, 3=1-3hrs, 4=3-5hrs, 5=5-7hrs, 6=7+hrs
sm_labels = {1: 'None', 2: '<1hr', 3: '1-3hrs', 4: '3-5hrs', 5: '5-7hrs', 6: '7+hrs'}

dose_results = []
for outcome, label in [('PV1MATH', 'Math'), ('PV1READ', 'Reading'), ('PV1SCIE', 'Science')]:
    for level, lbl in sm_labels.items():
        subset = df[(df['sm_time'] == level) & df[outcome].notna()]
        if len(subset) > 100:
            wmean = np.average(subset[outcome], weights=subset['W_FSTUWT'])
            dose_results.append({
                'outcome': label,
                'sm_time_level': level,
                'sm_time_label': lbl,
                'weighted_mean': round(wmean, 1),
                'n': len(subset),
            })

dose_df = pd.DataFrame(dose_results)
print(dose_df.to_string(index=False))
dose_df.to_csv(f'{OUTPUT_DIR}/pisa_sm_dose_response.csv', index=False)

# ============================================================
# ANALYSIS 2: Screen time and well-being (life satisfaction, belonging)
# ============================================================
print("\n" + "="*60)
print("ANALYSIS 2: Screen Time → Well-Being")
print("="*60)

wb_results = []
for outcome, label in [('LIFESAT', 'Life Satisfaction'), ('BELONG', 'School Belonging'), ('life_meaning', 'Life Meaning')]:
    for level, lbl in sm_labels.items():
        subset = df[(df['sm_time'] == level) & df[outcome].notna()]
        if len(subset) > 100:
            wmean = np.average(subset[outcome], weights=subset['W_FSTUWT'])
            wb_results.append({
                'outcome': label,
                'sm_time_level': level,
                'sm_time_label': lbl,
                'weighted_mean': round(wmean, 3),
                'n': len(subset),
            })

wb_df = pd.DataFrame(wb_results)
print(wb_df.to_string(index=False))
wb_df.to_csv(f'{OUTPUT_DIR}/pisa_sm_wellbeing.csv', index=False)

# ============================================================
# ANALYSIS 3: Total leisure screen time correlations
# ============================================================
print("\n" + "="*60)
print("ANALYSIS 3: Correlations")
print("="*60)

corr_vars = [
    ('screen_leisure', 'Leisure Screen Time'),
    ('sm_time', 'Social Media Time'),
    ('screen_total', 'Total Screen Time'),
    ('sm_engagement', 'SM Engagement'),
]
corr_outcomes = [
    ('PV1MATH', 'Math Score'),
    ('PV1READ', 'Reading Score'),
    ('LIFESAT', 'Life Satisfaction'),
    ('BELONG', 'School Belonging'),
    ('life_meaning', 'Life Meaning'),
]

corr_results = []
for pred_col, pred_label in corr_vars:
    for out_col, out_label in corr_outcomes:
        valid = df[[pred_col, out_col]].dropna()
        if len(valid) > 100:
            r, p = stats.pearsonr(valid[pred_col], valid[out_col])
            corr_results.append({
                'predictor': pred_label,
                'outcome': out_label,
                'r': round(r, 4),
                'p_value': round(p, 6),
                'n': len(valid),
            })

corr_df = pd.DataFrame(corr_results)
print(corr_df.to_string(index=False))
corr_df.to_csv(f'{OUTPUT_DIR}/pisa_correlations.csv', index=False)

# ============================================================
# ANALYSIS 4: Cross-national variation (OECD vs non-OECD)
# ============================================================
print("\n" + "="*60)
print("ANALYSIS 4: OECD vs Non-OECD Patterns")
print("="*60)

for oecd_val, oecd_label in [(1, 'OECD'), (0, 'Non-OECD')]:
    sub = df[df['oecd'] == oecd_val]
    valid = sub[['sm_time', 'PV1READ']].dropna()
    if len(valid) > 100:
        r, p = stats.pearsonr(valid['sm_time'], valid['PV1READ'])
        print(f"{oecd_label}: SM time - Reading r={r:.4f}, p={p:.6f}, N={len(valid)}")

# ============================================================
# ANALYSIS 5: Country-level analysis
# ============================================================
print("\n" + "="*60)
print("ANALYSIS 5: Country-Level SM-Reading Associations")
print("="*60)

country_results = []
for cnt, grp in df.groupby('CNT'):
    valid = grp[['sm_time', 'PV1READ', 'LIFESAT', 'BELONG', 'W_FSTUWT']].dropna(subset=['sm_time', 'PV1READ'])
    if len(valid) > 200:
        r_read, p_read = stats.pearsonr(valid['sm_time'], valid['PV1READ'])
        mean_sm = valid['sm_time'].mean()
        mean_read = np.average(valid['PV1READ'], weights=valid['W_FSTUWT'])
        
        # Life satisfaction correlation (if available)
        valid_ls = grp[['sm_time', 'LIFESAT']].dropna()
        r_ls = np.nan
        if len(valid_ls) > 100:
            r_ls, _ = stats.pearsonr(valid_ls['sm_time'], valid_ls['LIFESAT'])
        
        country_results.append({
            'country': cnt,
            'n': len(valid),
            'mean_sm_time': round(mean_sm, 2),
            'mean_reading': round(mean_read, 1),
            'r_sm_reading': round(r_read, 4),
            'p_sm_reading': round(p_read, 6),
            'r_sm_lifesat': round(r_ls, 4) if not np.isnan(r_ls) else np.nan,
        })

country_df = pd.DataFrame(country_results).sort_values('r_sm_reading')
print(country_df.to_string(index=False))
country_df.to_csv(f'{OUTPUT_DIR}/pisa_country_associations.csv', index=False)

# Summary stats
print(f"\nCountries with data: {len(country_df)}")
print(f"Mean r(SM, Reading): {country_df['r_sm_reading'].mean():.4f}")
print(f"% negative: {(country_df['r_sm_reading'] < 0).mean()*100:.0f}%")
print(f"% significant (p<0.05): {(country_df['p_sm_reading'] < 0.05).mean()*100:.0f}%")

# ============================================================
# ANALYSIS 6: Sex differences
# ============================================================
print("\n" + "="*60)
print("ANALYSIS 6: Sex Differences in ICT Use and Outcomes")
print("="*60)

sex_results = []
for sex_val, sex_label in [(1, 'Female'), (0, 'Male')]:
    sub = df[df['female'] == sex_val]
    for var, label in [('sm_time', 'SM Time'), ('screen_leisure', 'Leisure Screen'), 
                        ('PV1READ', 'Reading'), ('PV1MATH', 'Math'), 
                        ('LIFESAT', 'Life Satisfaction'), ('BELONG', 'Belonging')]:
        valid = sub[var].dropna()
        if len(valid) > 100:
            sex_results.append({
                'sex': sex_label,
                'variable': label,
                'mean': round(valid.mean(), 3),
                'n': len(valid),
            })

sex_df = pd.DataFrame(sex_results)
print(sex_df.pivot(index='variable', columns='sex', values='mean').to_string())
sex_df.to_csv(f'{OUTPUT_DIR}/pisa_sex_differences.csv', index=False)

# Sex-specific SM-reading correlation
for sex_val, sex_label in [(1, 'Female'), (0, 'Male')]:
    sub = df[df['female'] == sex_val]
    valid = sub[['sm_time', 'PV1READ']].dropna()
    r, p = stats.pearsonr(valid['sm_time'], valid['PV1READ'])
    print(f"{sex_label}: SM-Reading r={r:.4f}, N={len(valid)}")

# ============================================================
# ANALYSIS 7: Activity-specific screen time patterns
# ============================================================
print("\n" + "="*60)
print("ANALYSIS 7: Activity-Specific Screen Time → Reading Score")
print("="*60)

activity_labels = {
    'IC178Q01JA': 'Gaming',
    'IC178Q02JA': 'Social Networks',
    'IC178Q03JA': 'Browsing (entertainment)',
    'IC178Q04JA': 'Reading News',
    'IC178Q05JA': 'Watching Videos/Streaming',
    'IC178Q06JA': 'Homework/Study',
    'IC178Q07JA': 'Email',
}

activity_corrs = []
for col, label in activity_labels.items():
    valid = df[[col, 'PV1READ', 'PV1MATH']].dropna()
    if len(valid) > 100:
        r_read, p_read = stats.pearsonr(valid[col], valid['PV1READ'])
        r_math, p_math = stats.pearsonr(valid[col], valid['PV1MATH'])
        activity_corrs.append({
            'activity': label,
            'r_reading': round(r_read, 4),
            'r_math': round(r_math, 4),
            'n': len(valid),
        })
        print(f"{label:30s}: Reading r={r_read:+.4f}, Math r={r_math:+.4f}, N={len(valid)}")

activity_df = pd.DataFrame(activity_corrs)
activity_df.to_csv(f'{OUTPUT_DIR}/pisa_activity_specific.csv', index=False)

# ============================================================
# ANALYSIS 8: Nonlinear pattern check — quadratic
# ============================================================
print("\n" + "="*60)
print("ANALYSIS 8: Nonlinear Dose-Response Check")
print("="*60)

from numpy.polynomial import polynomial as P

valid = df[['sm_time', 'PV1READ']].dropna()
# Fit linear and quadratic
x = valid['sm_time'].values
y = valid['PV1READ'].values

# Linear
slope, intercept, r, p, se = stats.linregress(x, y)
print(f"Linear: slope={slope:.2f}, r={r:.4f}, p={p:.2e}")

# Quadratic: fit y = a + bx + cx^2
coeffs = np.polyfit(x, y, 2)
y_pred_linear = intercept + slope * x
y_pred_quad = np.polyval(coeffs, x)
ss_res_lin = np.sum((y - y_pred_linear)**2)
ss_res_quad = np.sum((y - y_pred_quad)**2)
n = len(x)
f_stat = ((ss_res_lin - ss_res_quad) / 1) / (ss_res_quad / (n - 3))
p_quad = 1 - stats.f.cdf(f_stat, 1, n-3)
print(f"Quadratic term coefficient: {coeffs[0]:.2f}")
print(f"F-test for nonlinearity: F={f_stat:.1f}, p={p_quad:.2e}")
print(f"  -> {'Significant nonlinearity' if p_quad < 0.05 else 'Linear adequate'}")

# ============================================================
# Generate figures
# ============================================================
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('PISA 2022: ICT Use, Academic Performance, and Well-Being\n(N=613,744 students, 80 countries)', 
                 fontsize=13, fontweight='bold')

    # Panel A: SM dose-response for reading
    ax = axes[0, 0]
    read_dose = dose_df[dose_df['outcome'] == 'Reading']
    if len(read_dose) > 0:
        ax.bar(read_dose['sm_time_label'], read_dose['weighted_mean'], color='steelblue', alpha=0.8)
        ax.set_ylabel('Reading Score (weighted mean)')
        ax.set_xlabel('Social Media Time per Weekday')
        ax.set_title('A) SM Time → Reading Score')
        ax.tick_params(axis='x', rotation=30)
        for i, row in read_dose.iterrows():
            ax.annotate(f"n={row['n']:,}", (row['sm_time_label'], row['weighted_mean']),
                       ha='center', va='bottom', fontsize=7)

    # Panel B: Activity-specific correlations
    ax = axes[0, 1]
    if len(activity_df) > 0:
        colors = ['green' if r > 0 else 'red' for r in activity_df['r_reading']]
        ax.barh(activity_df['activity'], activity_df['r_reading'], color=colors, alpha=0.7)
        ax.set_xlabel('Correlation with Reading Score')
        ax.set_title('B) Activity-Specific Correlations')
        ax.axvline(0, color='black', linewidth=0.5)

    # Panel C: Country-level variation
    ax = axes[1, 0]
    if len(country_df) > 0:
        ax.hist(country_df['r_sm_reading'], bins=20, color='steelblue', alpha=0.8, edgecolor='white')
        ax.axvline(0, color='red', linewidth=1, linestyle='--')
        ax.axvline(country_df['r_sm_reading'].mean(), color='black', linewidth=2)
        ax.set_xlabel('r(SM Time, Reading Score)')
        ax.set_ylabel('Number of Countries')
        ax.set_title(f'C) Country-Level SM-Reading Correlations\n(mean r={country_df["r_sm_reading"].mean():.3f})')

    # Panel D: SM dose-response for well-being
    ax = axes[1, 1]
    ls_dose = wb_df[wb_df['outcome'] == 'Life Satisfaction']
    belong_dose = wb_df[wb_df['outcome'] == 'School Belonging']
    if len(ls_dose) > 0:
        x_pos = np.arange(len(sm_labels))
        width = 0.35
        ax.bar(x_pos - width/2, ls_dose['weighted_mean'].values, width, label='Life Satisfaction', color='coral', alpha=0.8)
        if len(belong_dose) == len(ls_dose):
            ax.bar(x_pos + width/2, belong_dose['weighted_mean'].values, width, label='School Belonging', color='lightblue', alpha=0.8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(list(sm_labels.values()), fontsize=8, rotation=30)
        ax.set_ylabel('Standardized Score')
        ax.set_xlabel('Social Media Time per Weekday')
        ax.set_title('D) SM Time → Well-Being')
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(f'{FIGURE_DIR}/pisa_ict_analysis.png', dpi=150, bbox_inches='tight')
    print(f'\nFigure saved to {FIGURE_DIR}/pisa_ict_analysis.png')

    # Second figure: Top/bottom countries
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    top_bottom = pd.concat([country_df.head(10), country_df.tail(10)])
    colors = ['red' if r < 0 else 'green' for r in top_bottom['r_sm_reading']]
    ax2.barh(top_bottom['country'], top_bottom['r_sm_reading'], color=colors, alpha=0.7)
    ax2.axvline(0, color='black', linewidth=0.5)
    ax2.set_xlabel('r(Social Media Time, Reading Score)')
    ax2.set_title('PISA 2022: Countries with Strongest/Weakest SM-Reading Associations')
    plt.tight_layout()
    plt.savefig(f'{FIGURE_DIR}/pisa_country_sm_reading.png', dpi=150, bbox_inches='tight')
    print(f'Figure saved to {FIGURE_DIR}/pisa_country_sm_reading.png')

except ImportError:
    print('matplotlib not available')

print('\n=== PISA 2022 ANALYSIS COMPLETE ===')
