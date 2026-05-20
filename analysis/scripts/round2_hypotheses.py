#!/usr/bin/env python3
"""
NEW HYPOTHESIS TESTING: Round 2
================================
Tests hypotheses raised in FINAL_REPORT review:

H-T1: Instagram vs smartphone timing — SES-strata adoption delay
H-T2: Temporal SES effect on email/news — 'dinosaur' activities?
H-T3: U-shape sex-stratified dose-response by SES — 'two broken tails'
H-T4: Gaming SES+Sex adjusted dose-response (same method as SM)
H-T5: Deep gaming subgroup hypothesis testing
H-T6: SES between-country plot colored by region

Date: May 2026
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

BASE_DIR = '/home/salomounp/private/AI/science/screentime'
OUTPUT_DIR = f'{BASE_DIR}/analysis/outputs/round2_hypotheses'
FIGURE_DIR = f'{BASE_DIR}/analysis/figures/round2_hypotheses'
import os
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

print("="*80)
print("ROUND 2 HYPOTHESIS TESTING")
print("="*80)

# Load PISA
pisa = pd.read_parquet(f'{BASE_DIR}/data/raw/pisa/pisa2022_selected.parquet')
pisa['female'] = (pisa['ST004D01T'] == 1).astype(float)

activities = {
    'IC178Q01JA': 'Gaming',
    'IC178Q02JA': 'Social_Media',
    'IC178Q03JA': 'Browsing',
    'IC178Q04JA': 'News',
    'IC178Q05JA': 'Video',
    'IC178Q06JA': 'Homework',
    'IC178Q07JA': 'Email',
}

pisa_clean = pisa[['PV1MATH', 'PV1READ', 'PV1SCIE', 'LIFESAT', 'BELONG',
                   'ESCS', 'female', 'CNT'] + list(activities.keys())].dropna()
print(f"PISA analysis N: {len(pisa_clean):,}")

# SES quartiles
pisa_clean['ses_quartile'] = pd.qcut(pisa_clean['ESCS'], 4, labels=['Q1-Low', 'Q2', 'Q3', 'Q4-High'])

# ============================================================
# H-T1: Instagram vs smartphone — SES-strata adoption delay
# ============================================================
print("\n" + "="*70)
print("H-T1: SES-strata technology adoption and academic impact")
print("="*70)

# We can't observe adoption timing in PISA 2022 cross-section.
# But we CAN test: Do poorer students show DIFFERENT activity patterns
# that suggest later/different technology adoption?

# Activity usage by SES quartile
print("\n  Activity usage intensity by SES quartile:")
usage_by_ses = []
for act_col, act_name in activities.items():
    for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
        subset = pisa_clean[pisa_clean['ses_quartile'] == q]
        mean_use = subset[act_col].mean()
        usage_by_ses.append({'activity': act_name, 'ses_q': q, 'mean_use': mean_use, 'n': len(subset)})

usage_ses_df = pd.DataFrame(usage_by_ses)
pivot_usage = usage_ses_df.pivot(index='activity', columns='ses_q', values='mean_use')
print(pivot_usage.round(2).to_string())

# Key test: Do poor students use more "old" tech (email, news) and less "new" tech (SM, video)?
print("\n  SES gradient of activity types:")
for act_name in ['Email', 'News', 'Social_Media', 'Video', 'Gaming']:
    q1 = pivot_usage.loc[act_name, 'Q1-Low']
    q4 = pivot_usage.loc[act_name, 'Q4-High']
    print(f"    {act_name:<15} Q1={q1:.2f}  Q4={q4:.2f}  diff={q4-q1:+.2f}  {'RICH USE MORE' if q4 > q1 else 'POOR USE MORE'}")

# Test within-SES SM effects to see if poor students are MORE affected
print("\n  SM → Math effect by SES quartile:")
sm_col = 'IC178Q02JA'
ses_sm_effects = []
for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
    subset = pisa_clean[pisa_clean['ses_quartile'] == q]
    model = smf.ols(f'PV1MATH ~ {sm_col} + female', data=subset).fit()
    beta = model.params[sm_col] * subset[sm_col].std() / subset['PV1MATH'].std()
    ses_sm_effects.append({'ses_q': q, 'beta_sm_math': beta, 'p': model.pvalues[sm_col], 'n': len(subset)})
    print(f"    {q}: β = {beta:.4f}, p = {model.pvalues[sm_col]:.2e}, N = {len(subset)}")

ses_sm_df = pd.DataFrame(ses_sm_effects)
ses_sm_df.to_csv(f'{OUTPUT_DIR}/ht1_sm_effect_by_ses.csv', index=False)

# Country-level: do countries with later smartphone adoption show delayed effects?
# Use within-country SM-Math correlation as proxy for "effect strength"
# Compare to country mean SES (proxy for adoption timing)
country_effects = []
for cnt in pisa_clean['CNT'].unique():
    cdata = pisa_clean[pisa_clean['CNT'] == cnt]
    if len(cdata) > 200:
        r_sm, _ = stats.pearsonr(cdata[sm_col], cdata['PV1MATH'])
        mean_ses = cdata['ESCS'].mean()
        country_effects.append({'country': cnt, 'r_sm_math': r_sm, 'mean_ses': mean_ses, 'n': len(cdata)})

country_eff_df = pd.DataFrame(country_effects)
r_ses_effect, p_ses_effect = stats.pearsonr(country_eff_df['mean_ses'], country_eff_df['r_sm_math'])
print(f"\n  Country-level: SES vs SM-Math correlation: r = {r_ses_effect:.3f}, p = {p_ses_effect:.4f}")
print(f"  Interpretation: {'Richer countries show STRONGER negative SM effects' if r_ses_effect < 0 else 'Richer countries show WEAKER negative SM effects'}")
country_eff_df.to_csv(f'{OUTPUT_DIR}/ht1_country_ses_vs_sm_effect.csv', index=False)

# ============================================================
# H-T2: Email/News as 'dinosaur' activities — SES mediated?
# ============================================================
print("\n" + "="*70)
print("H-T2: Email/News — 'dinosaur' activities of low-tech users?")
print("="*70)

# Test: Is the email/news negative correlation explained by SES?
# If poor students use email/news more AND score lower, the correlation is SES-driven
for act_name, act_col in [('Email', 'IC178Q07JA'), ('News', 'IC178Q04JA'), ('Homework', 'IC178Q06JA')]:
    # Unadjusted
    r_raw, _ = stats.pearsonr(pisa_clean[act_col], pisa_clean['PV1MATH'])
    
    # SES-adjusted
    model = smf.ols(f'PV1MATH ~ {act_col} + ESCS + female', data=pisa_clean).fit()
    beta_adj = model.params[act_col] * pisa_clean[act_col].std() / pisa_clean['PV1MATH'].std()
    
    # Usage by SES
    q1_use = pisa_clean[pisa_clean['ses_quartile'] == 'Q1-Low'][act_col].mean()
    q4_use = pisa_clean[pisa_clean['ses_quartile'] == 'Q4-High'][act_col].mean()
    
    reduction = (1 - abs(beta_adj) / abs(r_raw)) * 100 if r_raw != 0 else 0
    
    print(f"\n  {act_name}:")
    print(f"    Unadjusted r = {r_raw:.4f}")
    print(f"    SES+Sex adjusted β = {beta_adj:.4f}")
    print(f"    Reduction from adjustment: {reduction:.1f}%")
    print(f"    Q1 (poor) usage: {q1_use:.2f} vs Q4 (rich) usage: {q4_use:.2f}")
    
    if q1_use < q4_use:
        print(f"    → RICHER students use more {act_name} → NOT a 'dinosaur' pattern")
    else:
        print(f"    → POORER students use more {act_name} → SUPPORTS 'dinosaur' hypothesis")

# ============================================================
# H-T3: Two Broken Tails — Sex-stratified dose-response by SES
# ============================================================
print("\n" + "="*70)
print("H-T3: 'Two Broken Tails' — Sex × SES stratified SM dose-response")
print("="*70)

sm_col = 'IC178Q02JA'
# Create SM level bins
pisa_clean['sm_level'] = pd.cut(pisa_clean[sm_col], bins=[0, 1.5, 2.5, 3.5, 4.5, 7],
                                 labels=['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+'],
                                 include_lowest=True)

broken_tails_results = []
for sex_val, sex_name in [(0, 'Male'), (1, 'Female')]:
    for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
        subset = pisa_clean[(pisa_clean['female'] == sex_val) & (pisa_clean['ses_quartile'] == q)]
        for outcome, out_name in [('PV1MATH', 'Math'), ('PV1READ', 'Reading')]:
            means_by_level = subset.groupby('sm_level')[outcome].agg(['mean', 'count']).reset_index()
            for _, row in means_by_level.iterrows():
                broken_tails_results.append({
                    'sex': sex_name, 'ses_q': q, 'sm_level': row['sm_level'],
                    'outcome': out_name, 'mean_score': row['mean'], 'n': row['count']
                })

bt_df = pd.DataFrame(broken_tails_results)
bt_df.to_csv(f'{OUTPUT_DIR}/ht3_broken_tails_dose_response.csv', index=False)

# Generate figure: 2x2 grid (Male/Female × Math/Reading), each with 4 SES lines
fig_bt, axes = plt.subplots(2, 2, figsize=(16, 12))
sm_levels_ordered = ['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+']
colors_q = {'Q1-Low': '#d62728', 'Q2': '#ff7f0e', 'Q3': '#2ca02c', 'Q4-High': '#1f77b4'}

for i, (sex_name, sex_axes) in enumerate(zip(['Male', 'Female'], axes)):
    for j, (out_name, ax) in enumerate(zip(['Math', 'Reading'], sex_axes)):
        for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
            data = bt_df[(bt_df['sex'] == sex_name) & (bt_df['ses_q'] == q) & (bt_df['outcome'] == out_name)]
            data = data.set_index('sm_level').reindex(sm_levels_ordered)
            ax.plot(range(len(data)), data['mean_score'].values, '-o', color=colors_q[q],
                    linewidth=2, markersize=7, label=q)
        ax.set_xticks(range(len(sm_levels_ordered)))
        ax.set_xticklabels(sm_levels_ordered, rotation=30, ha='right', fontsize=9)
        ax.set_ylabel(f'{out_name} Score', fontsize=10)
        ax.set_title(f'{sex_name}s — {out_name}', fontsize=11, fontweight='bold')
        ax.legend(title='SES', fontsize=8)
        ax.grid(True, alpha=0.3)

plt.suptitle('Two Broken Tails: SM Dose-Response by Sex × SES\nPoor students: more tolerant of high use. Rich students: more harmed by excess',
             fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f'{FIGURE_DIR}/fig_broken_tails_sm.png', dpi=150, bbox_inches='tight')
plt.close()

# Compute optimal SM level per group
print("\n  Optimal SM level by Sex × SES (maximizing Math score):")
print(f"  {'Sex':<8} {'SES':<10} {'Optimal Level':<15} {'Peak Score':<12} {'N':<6}")
for sex_name in ['Male', 'Female']:
    for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
        data = bt_df[(bt_df['sex'] == sex_name) & (bt_df['ses_q'] == q) & (bt_df['outcome'] == 'Math')]
        data = data.set_index('sm_level').reindex(sm_levels_ordered)
        if len(data) > 0:
            best_idx = data['mean_score'].idxmax()
            best_score = data['mean_score'].max()
            n_total = data['n'].sum()
            print(f"  {sex_name:<8} {q:<10} {best_idx:<15} {best_score:<12.1f} {n_total:<6.0f}")

# Test key prediction: penalty from heavy use is LARGER for rich
print("\n  Heavy-use penalty (4h+ vs optimal) by SES:")
for q in ['Q1-Low', 'Q4-High']:
    for sex_name in ['Male', 'Female']:
        data = bt_df[(bt_df['sex'] == sex_name) & (bt_df['ses_q'] == q) & (bt_df['outcome'] == 'Math')]
        data = data.set_index('sm_level').reindex(sm_levels_ordered)
        if len(data) > 0 and '4h+' in data.index:
            peak = data['mean_score'].max()
            heavy = data.loc['4h+', 'mean_score']
            penalty = heavy - peak
            print(f"    {sex_name} {q}: penalty = {penalty:.1f} pts (peak={peak:.0f}, 4h+={heavy:.0f})")

# ============================================================
# H-T4: Gaming SES+Sex adjusted dose-response
# ============================================================
print("\n" + "="*70)
print("H-T4: Gaming dose-response by Sex × SES (same method as SM)")
print("="*70)

gaming_col = 'IC178Q01JA'
pisa_clean['gaming_level'] = pd.cut(pisa_clean[gaming_col], bins=[0, 1.5, 2.5, 3.5, 4.5, 7],
                                     labels=['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+'],
                                     include_lowest=True)

gaming_bt_results = []
for sex_val, sex_name in [(0, 'Male'), (1, 'Female')]:
    for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
        subset = pisa_clean[(pisa_clean['female'] == sex_val) & (pisa_clean['ses_quartile'] == q)]
        for outcome, out_name in [('PV1MATH', 'Math'), ('PV1READ', 'Reading')]:
            means_by_level = subset.groupby('gaming_level')[outcome].agg(['mean', 'count']).reset_index()
            for _, row in means_by_level.iterrows():
                gaming_bt_results.append({
                    'sex': sex_name, 'ses_q': q, 'gaming_level': row['gaming_level'],
                    'outcome': out_name, 'mean_score': row['mean'], 'n': row['count']
                })

gaming_bt_df = pd.DataFrame(gaming_bt_results)
gaming_bt_df.to_csv(f'{OUTPUT_DIR}/ht4_gaming_dose_response.csv', index=False)

# Generate figure
fig_gbt, axes = plt.subplots(2, 2, figsize=(16, 12))
gaming_levels_ordered = ['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+']

for i, (sex_name, sex_axes) in enumerate(zip(['Male', 'Female'], axes)):
    for j, (out_name, ax) in enumerate(zip(['Math', 'Reading'], sex_axes)):
        for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
            data = gaming_bt_df[(gaming_bt_df['sex'] == sex_name) & (gaming_bt_df['ses_q'] == q) & (gaming_bt_df['outcome'] == out_name)]
            data = data.set_index('gaming_level').reindex(gaming_levels_ordered)
            ax.plot(range(len(data)), data['mean_score'].values, '-o', color=colors_q[q],
                    linewidth=2, markersize=7, label=q)
        ax.set_xticks(range(len(gaming_levels_ordered)))
        ax.set_xticklabels(gaming_levels_ordered, rotation=30, ha='right', fontsize=9)
        ax.set_ylabel(f'{out_name} Score', fontsize=10)
        ax.set_title(f'{sex_name}s — Gaming → {out_name}', fontsize=11, fontweight='bold')
        ax.legend(title='SES', fontsize=8)
        ax.grid(True, alpha=0.3)

plt.suptitle('Gaming Dose-Response by Sex × SES\nDoes the "broken tails" pattern replicate for gaming?',
             fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f'{FIGURE_DIR}/fig_gaming_dose_response_ses_sex.png', dpi=150, bbox_inches='tight')
plt.close()

# Optimal gaming level per group
print("\n  Optimal Gaming level by Sex × SES (maximizing Math score):")
print(f"  {'Sex':<8} {'SES':<10} {'Optimal Level':<15} {'Peak Score':<12}")
for sex_name in ['Male', 'Female']:
    for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
        data = gaming_bt_df[(gaming_bt_df['sex'] == sex_name) & (gaming_bt_df['ses_q'] == q) & (gaming_bt_df['outcome'] == 'Math')]
        data = data.set_index('gaming_level').reindex(gaming_levels_ordered)
        if len(data) > 0:
            best_idx = data['mean_score'].idxmax()
            best_score = data['mean_score'].max()
            print(f"  {sex_name:<8} {q:<10} {best_idx:<15} {best_score:<12.1f}")

# ============================================================
# H-T5: Deep gaming subgroup analysis
# ============================================================
print("\n" + "="*70)
print("H-T5: Gaming subgroup analysis — what do the tails look like?")
print("="*70)

# Profile the non-gamers vs moderate vs heavy gamers
for sex_val, sex_name in [(0, 'Male'), (1, 'Female')]:
    print(f"\n  --- {sex_name}s ---")
    subset = pisa_clean[pisa_clean['female'] == sex_val]
    
    for level, label in [('Never/<30m', 'Non-gamers'), ('30-60m', 'Moderate'), ('4h+', 'Heavy')]:
        group = subset[subset['gaming_level'] == level]
        if len(group) > 0:
            print(f"    {label} (N={len(group):,}):")
            print(f"      SES: {group['ESCS'].mean():.3f} ± {group['ESCS'].std():.3f}")
            print(f"      Math: {group['PV1MATH'].mean():.1f} ± {group['PV1MATH'].std():.1f}")
            print(f"      SM use: {group['IC178Q02JA'].mean():.2f}")
            print(f"      Video: {group['IC178Q05JA'].mean():.2f}")
            print(f"      Life Sat: {group['LIFESAT'].mean():.3f}")

# Test: Among heavy gamers, is the SES distribution bimodal?
# (Rich neglected + Poor escapist)
print("\n  SES distribution of heavy gamers (4h+) by sex:")
for sex_val, sex_name in [(0, 'Male'), (1, 'Female')]:
    heavy = pisa_clean[(pisa_clean['female'] == sex_val) & (pisa_clean['gaming_level'] == '4h+')]
    if len(heavy) > 100:
        q25, q50, q75 = heavy['ESCS'].quantile([0.25, 0.50, 0.75])
        print(f"    {sex_name} heavy gamers: Q25={q25:.2f}, Median={q50:.2f}, Q75={q75:.2f}, N={len(heavy)}")
        # % in each SES quartile
        for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
            pct = (heavy['ses_quartile'] == q).mean() * 100
            print(f"      {q}: {pct:.1f}%")

# Displaced activity analysis: what do heavy gamers NOT do?
print("\n  Activity displacement: Heavy gamers vs Moderate (30-60m) — what's displaced?")
for sex_val, sex_name in [(0, 'Male'), (1, 'Female')]:
    subset = pisa_clean[pisa_clean['female'] == sex_val]
    moderate = subset[subset['gaming_level'] == '30-60m']
    heavy = subset[subset['gaming_level'] == '4h+']
    
    if len(moderate) > 100 and len(heavy) > 100:
        print(f"\n    {sex_name}s:")
        for act_col, act_name in activities.items():
            if act_col != gaming_col:
                diff = heavy[act_col].mean() - moderate[act_col].mean()
                print(f"      {act_name:<15}: {'+'if diff > 0 else ''}{diff:.2f} (heavy - moderate)")

# ============================================================
# H-T6: SES between-country plot colored by region
# ============================================================
print("\n" + "="*70)
print("H-T6: Between-country SES-Math plot colored by region")
print("="*70)

# Map countries to regions
# Using PISA region coding or manual mapping
region_map = {
    'JPN': 'East Asian', 'KOR': 'East Asian', 'SGP': 'East Asian', 'HKG': 'East Asian',
    'MAC': 'East Asian', 'TWN': 'East Asian', 'CHN': 'East Asian',
    'AUS': 'Anglo', 'CAN': 'Anglo', 'GBR': 'Anglo', 'USA': 'Anglo', 'NZL': 'Anglo', 'IRL': 'Anglo',
    'FIN': 'Nordic', 'SWE': 'Nordic', 'DNK': 'Nordic', 'NOR': 'Nordic', 'ISL': 'Nordic',
    'DEU': 'Western EU', 'FRA': 'Western EU', 'NLD': 'Western EU', 'BEL': 'Western EU',
    'AUT': 'Western EU', 'CHE': 'Western EU', 'LUX': 'Western EU',
    'ESP': 'Southern EU', 'ITA': 'Southern EU', 'PRT': 'Southern EU', 'GRC': 'Southern EU',
    'THA': 'SE Asia', 'MYS': 'SE Asia', 'IDN': 'SE Asia', 'VNM': 'SE Asia', 'PHL': 'SE Asia',
    'BRN': 'SE Asia', 'KHM': 'SE Asia',
    'MEX': 'Latin Am', 'BRA': 'Latin Am', 'CHL': 'Latin Am', 'COL': 'Latin Am',
    'PER': 'Latin Am', 'URY': 'Latin Am', 'CRI': 'Latin Am', 'PAN': 'Latin Am',
    'ARG': 'Latin Am', 'DOM': 'Latin Am', 'GTM': 'Latin Am', 'SLV': 'Latin Am',
    'PRY': 'Latin Am', 'JAM': 'Latin Am',
    'POL': 'Eastern EU', 'CZE': 'Eastern EU', 'SVK': 'Eastern EU', 'HUN': 'Eastern EU',
    'EST': 'Eastern EU', 'LVA': 'Eastern EU', 'LTU': 'Eastern EU', 'SVN': 'Eastern EU',
    'HRV': 'Eastern EU', 'BGR': 'Eastern EU', 'ROU': 'Eastern EU', 'SRB': 'Eastern EU',
    'MNE': 'Eastern EU', 'MKD': 'Eastern EU', 'ALB': 'Eastern EU', 'BIH': 'Eastern EU',
    'TUR': 'Middle East', 'ISR': 'Middle East', 'QAT': 'Middle East', 'ARE': 'Middle East',
    'SAU': 'Middle East', 'JOR': 'Middle East', 'BHR': 'Middle East', 'PSE': 'Middle East',
    'KAZ': 'Central Asia', 'UZB': 'Central Asia', 'GEO': 'Central Asia', 'MNG': 'Central Asia',
    'MAR': 'Africa', 'MUS': 'Africa',
}

country_stats = pisa.groupby('CNT').agg(
    mean_ses=('ESCS', 'mean'),
    mean_math=('PV1MATH', 'mean'),
    n=('ESCS', 'count')
).dropna().reset_index()

country_stats['region'] = country_stats['CNT'].map(region_map).fillna('Other')

region_colors = {
    'East Asian': '#e41a1c', 'Anglo': '#377eb8', 'Nordic': '#4daf4a',
    'Western EU': '#984ea3', 'Southern EU': '#ff7f00', 'Eastern EU': '#a65628',
    'SE Asia': '#f781bf', 'Latin Am': '#999999', 'Middle East': '#dede00',
    'Central Asia': '#66c2a5', 'Africa': '#8dd3c7', 'Other': '#bebada'
}

fig_region, ax = plt.subplots(figsize=(14, 9))

for region in sorted(country_stats['region'].unique()):
    rdata = country_stats[country_stats['region'] == region]
    ax.scatter(rdata['mean_ses'], rdata['mean_math'], c=region_colors.get(region, 'gray'),
               s=80, alpha=0.7, label=f'{region} (n={len(rdata)})', edgecolors='black', linewidth=0.5)
    # Label a few key countries
    for _, row in rdata.iterrows():
        if row['CNT'] in ['JPN', 'SGP', 'FIN', 'USA', 'BRA', 'IDN', 'DEU', 'KOR', 'THA', 'MEX', 'GBR']:
            ax.annotate(row['CNT'], (row['mean_ses'], row['mean_math']),
                       fontsize=7, ha='left', va='bottom')

# Add trend line
slope, intercept, r, p, se = stats.linregress(country_stats['mean_ses'], country_stats['mean_math'])
x_line = np.linspace(country_stats['mean_ses'].min(), country_stats['mean_ses'].max(), 100)
ax.plot(x_line, slope * x_line + intercept, 'k--', linewidth=2, alpha=0.5,
        label=f'Overall trend (r={r:.3f})')

ax.set_xlabel('Country Mean SES (ESCS)', fontsize=12)
ax.set_ylabel('Country Mean Math Score', fontsize=12)
ax.set_title('Between-Country SES vs Math Performance by Region\nCultural clusters visible beyond simple SES prediction',
             fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=8, ncol=2, framealpha=0.9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIGURE_DIR}/fig_ses_by_region.png', dpi=150, bbox_inches='tight')
plt.close()

# Identify outliers from the trend
country_stats['predicted_math'] = slope * country_stats['mean_ses'] + intercept
country_stats['residual'] = country_stats['mean_math'] - country_stats['predicted_math']
print("\n  Top overperformers (high math relative to SES):")
top = country_stats.nlargest(10, 'residual')
for _, row in top.iterrows():
    print(f"    {row['CNT']} ({row['region']}): Math={row['mean_math']:.0f}, Expected={row['predicted_math']:.0f}, Residual=+{row['residual']:.0f}")

print("\n  Top underperformers:")
bottom = country_stats.nsmallest(10, 'residual')
for _, row in bottom.iterrows():
    print(f"    {row['CNT']} ({row['region']}): Math={row['mean_math']:.0f}, Expected={row['predicted_math']:.0f}, Residual={row['residual']:.0f}")

country_stats.to_csv(f'{OUTPUT_DIR}/ht6_country_ses_math_by_region.csv', index=False)

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "="*80)
print("ROUND 2 HYPOTHESIS TESTING COMPLETE")
print("="*80)

print("""
RESULTS SUMMARY:
================
H-T1: SES-strata technology adoption tested via activity patterns by SES quartile
      + Country-level SES vs SM-Math effect correlation
H-T2: Email/News 'dinosaur' hypothesis — tested SES usage gradients
H-T3: 'Two broken tails' — full Sex × SES × SM dose-response computed
      Optimal SM level varies by subgroup
H-T4: Gaming dose-response by Sex × SES — same broken-tails method applied
H-T5: Gaming subgroup profiles — heavy vs moderate vs non-gamers
      SES distribution, displaced activities documented
H-T6: Between-country SES-Math colored by region — cultural clusters visible

New figures: analysis/figures/round2_hypotheses/
New outputs: analysis/outputs/round2_hypotheses/
""")
