#!/usr/bin/env python3
"""
Round 3: Evidence-based analyses to replace hand-waving in report.

1. Deviation-from-optimum figure for broken tails
2. Quality-of-use hypothesis: what activities do SES groups do differently?
3. Dinosaur hypothesis: full evidence table (email/news/homework by SES with effects)
4. Consolidated region plot (fewer regions)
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
OUTPUT_DIR = f'{BASE_DIR}/analysis/outputs/round3'
FIGURE_DIR = f'{BASE_DIR}/analysis/figures/round3'
import os
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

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
print(f"N = {len(pisa_clean):,}")

pisa_clean['ses_quartile'] = pd.qcut(pisa_clean['ESCS'], 4, labels=['Q1-Low', 'Q2', 'Q3', 'Q4-High'])

sm_col = 'IC178Q02JA'
pisa_clean['sm_level'] = pd.cut(pisa_clean[sm_col], bins=[0, 1.5, 2.5, 3.5, 4.5, 7],
                                 labels=['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+'],
                                 include_lowest=True)

# ============================================================
# 1. DEVIATION FROM OPTIMUM FIGURE
# ============================================================
print("\n" + "="*70)
print("1. Deviation-from-optimum view of SM dose-response")
print("="*70)

sm_levels_ordered = ['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+']
colors_q = {'Q1-Low': '#d62728', 'Q2': '#ff7f0e', 'Q3': '#2ca02c', 'Q4-High': '#1f77b4'}

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

for j, (sex_val, sex_name) in enumerate([(0, 'Male'), (1, 'Female')]):
    ax = axes[j]
    for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
        subset = pisa_clean[(pisa_clean['female'] == sex_val) & (pisa_clean['ses_quartile'] == q)]
        means = subset.groupby('sm_level')['PV1MATH'].mean().reindex(sm_levels_ordered)
        # Deviation from group optimum
        optimum = means.max()
        deviation = means - optimum
        ax.plot(range(len(deviation)), deviation.values, '-o', color=colors_q[q],
                linewidth=2.5, markersize=8, label=f'{q} (opt={means.idxmax()})')
    
    ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_xticks(range(len(sm_levels_ordered)))
    ax.set_xticklabels(sm_levels_ordered, fontsize=10)
    ax.set_ylabel('Math Score Deviation from Optimum (pts)', fontsize=11)
    ax.set_xlabel('Social Media Use Level', fontsize=11)
    ax.set_title(f'{sex_name}s', fontsize=13, fontweight='bold')
    ax.legend(title='SES Quartile', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-70, 10)

plt.suptitle('Deviation from Optimal SM Use by Sex × SES\nEach line shows Math score loss relative to that group\'s peak',
             fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_deviation_from_optimum_sm.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig_deviation_from_optimum_sm.png")

# Print the data
print("\n  Deviation from optimum (Math points lost):")
print(f"  {'Sex':<8} {'SES':<10} {'Never/<30m':<12} {'30-60m':<10} {'1-2h':<10} {'2-4h':<10} {'4h+':<10} {'Optimum':<12}")
for sex_val, sex_name in [(0, 'Male'), (1, 'Female')]:
    for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
        subset = pisa_clean[(pisa_clean['female'] == sex_val) & (pisa_clean['ses_quartile'] == q)]
        means = subset.groupby('sm_level')['PV1MATH'].mean().reindex(sm_levels_ordered)
        optimum = means.max()
        deviation = means - optimum
        vals = [f"{d:+.0f}" for d in deviation.values]
        print(f"  {sex_name:<8} {q:<10} {vals[0]:<12} {vals[1]:<10} {vals[2]:<10} {vals[3]:<10} {vals[4]:<10} {means.idxmax():<12}")


# ============================================================
# 2. QUALITY OF USE HYPOTHESIS
# ============================================================
print("\n" + "="*70)
print("2. Quality of use: What do SES groups do differently online?")
print("="*70)

# Activity composition profile by SES quartile
print("\n  Mean activity levels by SES quartile:")
print(f"  {'Activity':<15} {'Q1-Low':<10} {'Q2':<10} {'Q3':<10} {'Q4-High':<10} {'Q4-Q1':<10} {'Direction':<20}")

quality_results = []
for act_col, act_name in activities.items():
    q_means = {}
    for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
        q_means[q] = pisa_clean[pisa_clean['ses_quartile'] == q][act_col].mean()
    diff = q_means['Q4-High'] - q_means['Q1-Low']
    direction = 'Rich use MORE' if diff > 0 else 'Poor use MORE'
    quality_results.append({
        'activity': act_name, 'Q1': q_means['Q1-Low'], 'Q2': q_means['Q2'],
        'Q3': q_means['Q3'], 'Q4': q_means['Q4-High'], 'Q4_Q1_diff': diff
    })
    print(f"  {act_name:<15} {q_means['Q1-Low']:<10.2f} {q_means['Q2']:<10.2f} {q_means['Q3']:<10.2f} {q_means['Q4-High']:<10.2f} {diff:<+10.2f} {direction:<20}")

# Now: for each SES quartile, what's the COMPOSITION of screen time?
# Total screen time and share of each activity
print("\n  Activity share of total screen time by SES quartile:")
act_cols = list(activities.keys())
for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
    subset = pisa_clean[pisa_clean['ses_quartile'] == q]
    total = sum(subset[c].mean() for c in act_cols)
    shares = {activities[c]: subset[c].mean() / total * 100 for c in act_cols}
    sorted_shares = sorted(shares.items(), key=lambda x: x[1], reverse=True)
    share_str = ', '.join(f"{name}={pct:.0f}%" for name, pct in sorted_shares[:4])
    print(f"  {q}: total={total:.1f}, top: {share_str}")

# Key test: Do rich students use screen time MORE for homework?
print("\n  Homework share of total screen time by SES:")
for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
    subset = pisa_clean[pisa_clean['ses_quartile'] == q]
    hw = subset['IC178Q06JA'].mean()
    total = sum(subset[c].mean() for c in act_cols)
    print(f"  {q}: Homework share = {hw/total*100:.1f}%, Homework mean = {hw:.2f}")

# Within each SES quartile: does homework proportion predict better outcomes?
print("\n  Homework-to-SM ratio effect on Math by SES:")
pisa_clean['hw_sm_ratio'] = pisa_clean['IC178Q06JA'] / (pisa_clean[sm_col] + 0.5)
for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
    subset = pisa_clean[pisa_clean['ses_quartile'] == q]
    r, p = stats.pearsonr(subset['hw_sm_ratio'], subset['PV1MATH'])
    print(f"  {q}: r(HW/SM ratio, Math) = {r:.3f}, p = {p:.1e}")

# Productive vs consumptive ratio
print("\n  Productive (HW+Browse) vs Consumptive (Video+SM+Gaming) ratio by SES:")
pisa_clean['productive'] = pisa_clean['IC178Q06JA'] + pisa_clean['IC178Q03JA']
pisa_clean['consumptive'] = pisa_clean['IC178Q05JA'] + pisa_clean[sm_col] + pisa_clean['IC178Q01JA']
pisa_clean['prod_cons_ratio'] = pisa_clean['productive'] / (pisa_clean['consumptive'] + 0.5)

quality_of_use_data = []
for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
    subset = pisa_clean[pisa_clean['ses_quartile'] == q]
    ratio = subset['prod_cons_ratio'].mean()
    r, p = stats.pearsonr(subset['prod_cons_ratio'], subset['PV1MATH'])
    quality_of_use_data.append({'ses_q': q, 'prod_cons_ratio': ratio, 'r_with_math': r, 'p': p})
    print(f"  {q}: Prod/Cons ratio = {ratio:.3f}, r(ratio, Math) = {r:.3f}, p = {p:.1e}")

pd.DataFrame(quality_of_use_data).to_csv(f'{OUTPUT_DIR}/quality_of_use.csv', index=False)

# Mediation test: does prod/cons ratio explain the SES-Math link?
print("\n  Mediation: SES → Prod/Cons → Math")
# Total effect
model_total = smf.ols('PV1MATH ~ ESCS + female', data=pisa_clean).fit()
# With mediator
model_mediated = smf.ols('PV1MATH ~ ESCS + female + prod_cons_ratio', data=pisa_clean).fit()
total_ses = model_total.params['ESCS']
mediated_ses = model_mediated.params['ESCS']
reduction = (1 - mediated_ses / total_ses) * 100
print(f"  SES effect without mediator: {total_ses:.2f}")
print(f"  SES effect with prod/cons ratio: {mediated_ses:.2f}")
print(f"  Reduction: {reduction:.1f}%")
print(f"  Prod/Cons ratio effect: {model_mediated.params['prod_cons_ratio']:.2f}, p = {model_mediated.pvalues['prod_cons_ratio']:.1e}")


# ============================================================
# 3. DINOSAUR HYPOTHESIS: FULL EVIDENCE TABLE
# ============================================================
print("\n" + "="*70)
print("3. Dinosaur hypothesis: Full evidence table")
print("="*70)

dino_results = []
for act_name, act_col in [('Email', 'IC178Q07JA'), ('News', 'IC178Q04JA'), ('Homework', 'IC178Q06JA')]:
    # Usage by SES
    q1_use = pisa_clean[pisa_clean['ses_quartile'] == 'Q1-Low'][act_col].mean()
    q4_use = pisa_clean[pisa_clean['ses_quartile'] == 'Q4-High'][act_col].mean()
    
    # Raw correlation
    r_raw, p_raw = stats.pearsonr(pisa_clean[act_col], pisa_clean['PV1MATH'])
    
    # SES-adjusted regression
    model_adj = smf.ols(f'PV1MATH ~ {act_col} + ESCS + female', data=pisa_clean).fit()
    beta_adj = model_adj.params[act_col]
    p_adj = model_adj.pvalues[act_col]
    
    # SES+Sex adjusted β (standardized)
    beta_std = beta_adj * pisa_clean[act_col].std() / pisa_clean['PV1MATH'].std()
    
    # Reverse causation test: within SES quartiles
    within_effects = {}
    for q in ['Q1-Low', 'Q4-High']:
        subset = pisa_clean[pisa_clean['ses_quartile'] == q]
        r_q, p_q = stats.pearsonr(subset[act_col], subset['PV1MATH'])
        within_effects[q] = (r_q, p_q)
    
    reduction = (1 - abs(beta_std) / abs(r_raw)) * 100 if r_raw != 0 else 0
    
    dino_results.append({
        'Activity': act_name,
        'Q1_usage': q1_use,
        'Q4_usage': q4_use,
        'Q4_minus_Q1': q4_use - q1_use,
        'r_raw': r_raw,
        'beta_ses_adj': beta_std,
        'reduction_pct': reduction,
        'r_within_Q1': within_effects['Q1-Low'][0],
        'r_within_Q4': within_effects['Q4-High'][0],
    })

dino_df = pd.DataFrame(dino_results)
dino_df.to_csv(f'{OUTPUT_DIR}/dinosaur_evidence_table.csv', index=False)

print("\n  Full evidence table:")
print(f"  {'Activity':<10} {'Q1 use':<8} {'Q4 use':<8} {'Δ':<8} {'r(raw)':<10} {'β(adj)':<10} {'Reduction':<10} {'r(Q1)':<10} {'r(Q4)':<10}")
for _, row in dino_df.iterrows():
    print(f"  {row['Activity']:<10} {row['Q1_usage']:<8.2f} {row['Q4_usage']:<8.2f} {row['Q4_minus_Q1']:<+8.2f} {row['r_raw']:<10.4f} {row['beta_ses_adj']:<10.4f} {row['reduction_pct']:<10.1f}% {row['r_within_Q1']:<10.4f} {row['r_within_Q4']:<10.4f}")

# For comparison: Video (which we claim IS genuine displacement)
print("\n  Comparison with Video (claimed genuine displacement):")
vid_col = 'IC178Q05JA'
q1_v = pisa_clean[pisa_clean['ses_quartile'] == 'Q1-Low'][vid_col].mean()
q4_v = pisa_clean[pisa_clean['ses_quartile'] == 'Q4-High'][vid_col].mean()
r_v, _ = stats.pearsonr(pisa_clean[vid_col], pisa_clean['PV1MATH'])
model_v = smf.ols(f'PV1MATH ~ {vid_col} + ESCS + female', data=pisa_clean).fit()
beta_v = model_v.params[vid_col] * pisa_clean[vid_col].std() / pisa_clean['PV1MATH'].std()
reduction_v = (1 - abs(beta_v) / abs(r_v)) * 100
r_q1_v, _ = stats.pearsonr(pisa_clean[pisa_clean['ses_quartile'] == 'Q1-Low'][vid_col], 
                             pisa_clean[pisa_clean['ses_quartile'] == 'Q1-Low']['PV1MATH'])
r_q4_v, _ = stats.pearsonr(pisa_clean[pisa_clean['ses_quartile'] == 'Q4-High'][vid_col], 
                             pisa_clean[pisa_clean['ses_quartile'] == 'Q4-High']['PV1MATH'])
print(f"  {'Video':<10} {q1_v:<8.2f} {q4_v:<8.2f} {q4_v-q1_v:<+8.2f} {r_v:<10.4f} {beta_v:<10.4f} {reduction_v:<10.1f}% {r_q1_v:<10.4f} {r_q4_v:<10.4f}")


# ============================================================
# 4. CONSOLIDATED REGION PLOT (fewer regions)
# ============================================================
print("\n" + "="*70)
print("4. Consolidated region plot")
print("="*70)

# Merge into 6 regions instead of 12
region_map_consolidated = {
    'JPN': 'East Asia', 'KOR': 'East Asia', 'SGP': 'East Asia', 'HKG': 'East Asia',
    'MAC': 'East Asia', 'TWN': 'East Asia', 'CHN': 'East Asia',
    'VNM': 'East Asia',
    'AUS': 'Anglo/Nordic', 'CAN': 'Anglo/Nordic', 'GBR': 'Anglo/Nordic', 'USA': 'Anglo/Nordic',
    'NZL': 'Anglo/Nordic', 'IRL': 'Anglo/Nordic',
    'FIN': 'Anglo/Nordic', 'SWE': 'Anglo/Nordic', 'DNK': 'Anglo/Nordic', 'NOR': 'Anglo/Nordic', 'ISL': 'Anglo/Nordic',
    'DEU': 'Western/Southern EU', 'FRA': 'Western/Southern EU', 'NLD': 'Western/Southern EU', 
    'BEL': 'Western/Southern EU', 'AUT': 'Western/Southern EU', 'CHE': 'Western/Southern EU', 
    'LUX': 'Western/Southern EU', 'ESP': 'Western/Southern EU', 'ITA': 'Western/Southern EU', 
    'PRT': 'Western/Southern EU', 'GRC': 'Western/Southern EU',
    'POL': 'Eastern EU', 'CZE': 'Eastern EU', 'SVK': 'Eastern EU', 'HUN': 'Eastern EU',
    'EST': 'Eastern EU', 'LVA': 'Eastern EU', 'LTU': 'Eastern EU', 'SVN': 'Eastern EU',
    'HRV': 'Eastern EU', 'BGR': 'Eastern EU', 'ROU': 'Eastern EU', 'SRB': 'Eastern EU',
    'MNE': 'Eastern EU', 'MKD': 'Eastern EU', 'ALB': 'Eastern EU', 'BIH': 'Eastern EU',
    'MEX': 'Latin America', 'BRA': 'Latin America', 'CHL': 'Latin America', 'COL': 'Latin America',
    'PER': 'Latin America', 'URY': 'Latin America', 'CRI': 'Latin America', 'PAN': 'Latin America',
    'ARG': 'Latin America', 'DOM': 'Latin America', 'GTM': 'Latin America', 'SLV': 'Latin America',
    'PRY': 'Latin America', 'JAM': 'Latin America',
    'TUR': 'Middle East/Africa/C.Asia', 'ISR': 'Middle East/Africa/C.Asia', 
    'QAT': 'Middle East/Africa/C.Asia', 'ARE': 'Middle East/Africa/C.Asia',
    'SAU': 'Middle East/Africa/C.Asia', 'JOR': 'Middle East/Africa/C.Asia', 
    'BHR': 'Middle East/Africa/C.Asia', 'PSE': 'Middle East/Africa/C.Asia',
    'KAZ': 'Middle East/Africa/C.Asia', 'UZB': 'Middle East/Africa/C.Asia', 
    'GEO': 'Middle East/Africa/C.Asia', 'MNG': 'Middle East/Africa/C.Asia',
    'MAR': 'Middle East/Africa/C.Asia', 'MUS': 'Middle East/Africa/C.Asia',
    'THA': 'Middle East/Africa/C.Asia', 'MYS': 'Middle East/Africa/C.Asia', 
    'IDN': 'Middle East/Africa/C.Asia', 'PHL': 'Middle East/Africa/C.Asia',
    'BRN': 'Middle East/Africa/C.Asia', 'KHM': 'Middle East/Africa/C.Asia',
}

country_stats = pisa.groupby('CNT').agg(
    mean_ses=('ESCS', 'mean'),
    mean_math=('PV1MATH', 'mean'),
    n=('ESCS', 'count')
).dropna().reset_index()

country_stats['region'] = country_stats['CNT'].map(region_map_consolidated).fillna('Other')

region_colors_6 = {
    'East Asia': '#e41a1c',
    'Anglo/Nordic': '#377eb8',
    'Western/Southern EU': '#984ea3',
    'Eastern EU': '#ff7f00',
    'Latin America': '#999999',
    'Middle East/Africa/C.Asia': '#dede00',
    'Other': '#bebada'
}

fig, ax = plt.subplots(figsize=(14, 9))

for region in sorted(country_stats['region'].unique()):
    rdata = country_stats[country_stats['region'] == region]
    ax.scatter(rdata['mean_ses'], rdata['mean_math'], c=region_colors_6.get(region, 'gray'),
               s=80, alpha=0.7, label=f'{region} (n={len(rdata)})', edgecolors='black', linewidth=0.5)
    for _, row in rdata.iterrows():
        if row['CNT'] in ['JPN', 'SGP', 'FIN', 'USA', 'BRA', 'IDN', 'DEU', 'KOR', 'THA', 'MEX', 'GBR', 'CZE', 'EST', 'DOM', 'SAU']:
            ax.annotate(row['CNT'], (row['mean_ses'], row['mean_math']),
                       fontsize=7, ha='left', va='bottom')

slope, intercept, r, p, se = stats.linregress(country_stats['mean_ses'], country_stats['mean_math'])
x_line = np.linspace(country_stats['mean_ses'].min(), country_stats['mean_ses'].max(), 100)
ax.plot(x_line, slope * x_line + intercept, 'k--', linewidth=2, alpha=0.5,
        label=f'Overall trend (r={r:.3f})')

ax.set_xlabel('Country Mean SES (ESCS)', fontsize=12)
ax.set_ylabel('Country Mean Math Score', fontsize=12)
ax.set_title('Between-Country SES vs Math Performance by Region\nEast Asian overperformance and Latin American underperformance visible beyond SES',
             fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=9, framealpha=0.9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIGURE_DIR}/fig_ses_by_region_consolidated.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig_ses_by_region_consolidated.png")

# Print region residuals
print("\n  Mean residual from SES prediction by region:")
country_stats['predicted'] = slope * country_stats['mean_ses'] + intercept
country_stats['residual'] = country_stats['mean_math'] - country_stats['predicted']
for region in sorted(country_stats['region'].unique()):
    rdata = country_stats[country_stats['region'] == region]
    print(f"  {region:<30} mean residual = {rdata['residual'].mean():+.1f} pts (n={len(rdata)})")

print("\n" + "="*70)
print("ROUND 3 COMPLETE")
print("="*70)
