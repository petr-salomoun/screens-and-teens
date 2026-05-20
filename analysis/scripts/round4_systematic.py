#!/usr/bin/env python3
"""
Round 4: Systematic analyses for all remaining TODOs.
1. SES effects on ALL outcomes (Math, Reading, Science) — not just Math
2. SM effect by SES for all outcomes  
3. Activity usage stratified by Sex × SES × Country-groups
4. Deviation-from-optimum for ALL 7 activities
5. Fix region figure (larger dots/labels)
6. Fix activity effects figure (remove legend overlap)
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
OUTPUT_DIR = f'{BASE_DIR}/analysis/outputs/round4'
FIGURE_DIR = f'{BASE_DIR}/analysis/figures/round4'
import os
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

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

outcomes = {'PV1MATH': 'Math', 'PV1READ': 'Reading', 'PV1SCIE': 'Science'}

pisa_clean = pisa[list(outcomes.keys()) + ['LIFESAT', 'BELONG', 'ESCS', 'female', 'CNT'] + list(activities.keys())].dropna()
print(f"N = {len(pisa_clean):,}")

pisa_clean['ses_quartile'] = pd.qcut(pisa_clean['ESCS'], 4, labels=['Q1-Low', 'Q2', 'Q3', 'Q4-High'])

# ============================================================
# 1. SES effects on ALL outcomes
# ============================================================
print("\n" + "="*70)
print("1. SES and screen effects on Math, Reading, AND Science")
print("="*70)

print("\n  Standardized β from OLS: outcome ~ predictor + female")
print(f"  {'Predictor':<18} {'Math β':<12} {'Reading β':<12} {'Science β':<12} {'Consistent?':<12}")

predictors = ['ESCS'] + list(activities.keys())
multi_outcome = []
for pred in predictors:
    pred_name = 'SES' if pred == 'ESCS' else activities.get(pred, pred)
    betas = {}
    for out_col, out_name in outcomes.items():
        model = smf.ols(f'{out_col} ~ {pred} + female', data=pisa_clean).fit()
        beta = model.params[pred] * pisa_clean[pred].std() / pisa_clean[out_col].std()
        betas[out_name] = beta
    
    signs = ['+' if b > 0 else '-' for b in betas.values()]
    consistent = 'YES' if len(set(signs)) == 1 else 'MIXED'
    multi_outcome.append({'predictor': pred_name, **betas, 'consistent': consistent})
    print(f"  {pred_name:<18} {betas['Math']:<12.3f} {betas['Reading']:<12.3f} {betas['Science']:<12.3f} {consistent:<12}")

pd.DataFrame(multi_outcome).to_csv(f'{OUTPUT_DIR}/ses_all_outcomes.csv', index=False)

# ============================================================
# 2. SM effect by SES for ALL outcomes
# ============================================================
print("\n" + "="*70)
print("2. SM effect by SES quartile for Math, Reading, Science")
print("="*70)

sm_col = 'IC178Q02JA'
print(f"\n  {'SES':<10} {'Math β':<12} {'p':<12} {'Read β':<12} {'p':<12} {'Sci β':<12} {'p':<12}")
ses_multi = []
for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
    subset = pisa_clean[pisa_clean['ses_quartile'] == q]
    row = {'ses_q': q}
    vals = []
    for out_col, out_name in outcomes.items():
        model = smf.ols(f'{out_col} ~ {sm_col} + female', data=subset).fit()
        beta = model.params[sm_col] * subset[sm_col].std() / subset[out_col].std()
        row[f'{out_name}_beta'] = beta
        row[f'{out_name}_p'] = model.pvalues[sm_col]
        vals.append((beta, model.pvalues[sm_col]))
    ses_multi.append(row)
    print(f"  {q:<10} {vals[0][0]:<12.4f} {vals[0][1]:<12.2e} {vals[1][0]:<12.4f} {vals[1][1]:<12.2e} {vals[2][0]:<12.4f} {vals[2][1]:<12.2e}")

pd.DataFrame(ses_multi).to_csv(f'{OUTPUT_DIR}/sm_by_ses_all_outcomes.csv', index=False)

# Also do ALL activities by SES for Q1 vs Q4
print("\n  All activity effects: Q1 vs Q4, all outcomes:")
print(f"  {'Activity':<15} {'Q1 Math':<10} {'Q4 Math':<10} {'Q1 Read':<10} {'Q4 Read':<10} {'Q1 Sci':<10} {'Q4 Sci':<10}")
for act_col, act_name in activities.items():
    vals = {}
    for q in ['Q1-Low', 'Q4-High']:
        subset = pisa_clean[pisa_clean['ses_quartile'] == q]
        for out_col, out_name in outcomes.items():
            model = smf.ols(f'{out_col} ~ {act_col} + female', data=subset).fit()
            beta = model.params[act_col] * subset[act_col].std() / subset[out_col].std()
            vals[f'{q}_{out_name}'] = beta
    print(f"  {act_name:<15} {vals['Q1-Low_Math']:<10.3f} {vals['Q4-High_Math']:<10.3f} {vals['Q1-Low_Reading']:<10.3f} {vals['Q4-High_Reading']:<10.3f} {vals['Q1-Low_Science']:<10.3f} {vals['Q4-High_Science']:<10.3f}")

# ============================================================
# 3. Activity usage by Sex × SES
# ============================================================
print("\n" + "="*70)
print("3. Activity usage by Sex × SES")
print("="*70)

print(f"\n  {'Activity':<15} {'M-Q1':<8} {'M-Q4':<8} {'F-Q1':<8} {'F-Q4':<8} {'Sex Δ(Q1)':<10} {'Sex Δ(Q4)':<10}")
for act_col, act_name in activities.items():
    vals = {}
    for sex_val, sex_name in [(0, 'M'), (1, 'F')]:
        for q in ['Q1-Low', 'Q4-High']:
            subset = pisa_clean[(pisa_clean['female'] == sex_val) & (pisa_clean['ses_quartile'] == q)]
            vals[f'{sex_name}_{q}'] = subset[act_col].mean()
    sex_diff_q1 = vals['M_Q1-Low'] - vals['F_Q1-Low']
    sex_diff_q4 = vals['M_Q4-High'] - vals['F_Q4-High']
    print(f"  {act_name:<15} {vals['M_Q1-Low']:<8.2f} {vals['M_Q4-High']:<8.2f} {vals['F_Q1-Low']:<8.2f} {vals['F_Q4-High']:<8.2f} {sex_diff_q1:<+10.2f} {sex_diff_q4:<+10.2f}")

# Country-level variation in activity usage
print("\n  Cross-country variation in activity usage (SD of country means):")
for act_col, act_name in activities.items():
    country_means = pisa_clean.groupby('CNT')[act_col].mean()
    print(f"  {act_name:<15} mean={country_means.mean():.2f}, SD={country_means.std():.2f}, range=[{country_means.min():.2f}, {country_means.max():.2f}]")

# ============================================================
# 4. DEVIATION FROM OPTIMUM FOR ALL ACTIVITIES
# ============================================================
print("\n" + "="*70)
print("4. Deviation-from-optimum for ALL activities (Math outcome)")
print("="*70)

levels_map = ['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+']
colors_q = {'Q1-Low': '#d62728', 'Q2': '#ff7f0e', 'Q3': '#2ca02c', 'Q4-High': '#1f77b4'}

# Create level bins for each activity
for act_col, act_name in activities.items():
    pisa_clean[f'{act_name}_level'] = pd.cut(pisa_clean[act_col], bins=[0, 1.5, 2.5, 3.5, 4.5, 7],
                                              labels=levels_map, include_lowest=True)

# Generate deviation-from-optimum figures for all activities
for act_col, act_name in activities.items():
    level_col = f'{act_name}_level'
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    print(f"\n  {act_name}:")
    print(f"  {'Sex':<8} {'SES':<10} {'Never/<30m':<12} {'30-60m':<10} {'1-2h':<10} {'2-4h':<10} {'4h+':<10} {'Optimum':<12}")
    
    for j, (sex_val, sex_name) in enumerate([(0, 'Male'), (1, 'Female')]):
        ax = axes[j]
        for q in ['Q1-Low', 'Q2', 'Q3', 'Q4-High']:
            subset = pisa_clean[(pisa_clean['female'] == sex_val) & (pisa_clean['ses_quartile'] == q)]
            means = subset.groupby(level_col)['PV1MATH'].mean().reindex(levels_map)
            optimum = means.max()
            deviation = means - optimum
            ax.plot(range(len(deviation)), deviation.values, '-o', color=colors_q[q],
                    linewidth=2.5, markersize=8, label=f'{q} (opt={means.idxmax()})')
            
            vals = [f'{d:+.0f}' for d in deviation.values]
            print(f"  {sex_name:<8} {q:<10} {vals[0]:<12} {vals[1]:<10} {vals[2]:<10} {vals[3]:<10} {vals[4]:<10} {means.idxmax():<12}")
        
        ax.axhline(0, color='black', linestyle='--', alpha=0.3)
        ax.set_xticks(range(len(levels_map)))
        ax.set_xticklabels(levels_map, fontsize=10)
        ax.set_ylabel('Math Score Deviation from Optimum (pts)', fontsize=11)
        ax.set_xlabel(f'{act_name} Use Level', fontsize=11)
        ax.set_title(f'{sex_name}s', fontsize=13, fontweight='bold')
        ax.legend(title='SES Quartile', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-100, 15)
    
    plt.suptitle(f'Deviation from Optimal {act_name} Use by Sex × SES',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(f'{FIGURE_DIR}/fig_deviation_{act_name.lower()}.png', dpi=150, bbox_inches='tight')
    plt.close()

print(f"\n  Saved deviation figures for all {len(activities)} activities")

# ============================================================
# 5. Fix region figure (larger dots/labels)
# ============================================================
print("\n" + "="*70)
print("5. Fixed region figure")
print("="*70)

region_map = {
    'JPN': 'East Asia', 'KOR': 'East Asia', 'SGP': 'East Asia', 'HKG': 'East Asia',
    'MAC': 'East Asia', 'TWN': 'East Asia', 'CHN': 'East Asia', 'VNM': 'East Asia',
    'AUS': 'Anglo/Nordic', 'CAN': 'Anglo/Nordic', 'GBR': 'Anglo/Nordic', 'USA': 'Anglo/Nordic',
    'NZL': 'Anglo/Nordic', 'IRL': 'Anglo/Nordic',
    'FIN': 'Anglo/Nordic', 'SWE': 'Anglo/Nordic', 'DNK': 'Anglo/Nordic', 'NOR': 'Anglo/Nordic', 'ISL': 'Anglo/Nordic',
    'DEU': 'W/S Europe', 'FRA': 'W/S Europe', 'NLD': 'W/S Europe', 
    'BEL': 'W/S Europe', 'AUT': 'W/S Europe', 'CHE': 'W/S Europe', 
    'LUX': 'W/S Europe', 'ESP': 'W/S Europe', 'ITA': 'W/S Europe', 
    'PRT': 'W/S Europe', 'GRC': 'W/S Europe',
    'POL': 'E Europe', 'CZE': 'E Europe', 'SVK': 'E Europe', 'HUN': 'E Europe',
    'EST': 'E Europe', 'LVA': 'E Europe', 'LTU': 'E Europe', 'SVN': 'E Europe',
    'HRV': 'E Europe', 'BGR': 'E Europe', 'ROU': 'E Europe', 'SRB': 'E Europe',
    'MNE': 'E Europe', 'MKD': 'E Europe', 'ALB': 'E Europe', 'BIH': 'E Europe',
    'MEX': 'Latin Am.', 'BRA': 'Latin Am.', 'CHL': 'Latin Am.', 'COL': 'Latin Am.',
    'PER': 'Latin Am.', 'URY': 'Latin Am.', 'CRI': 'Latin Am.', 'PAN': 'Latin Am.',
    'ARG': 'Latin Am.', 'DOM': 'Latin Am.', 'GTM': 'Latin Am.', 'SLV': 'Latin Am.',
    'PRY': 'Latin Am.', 'JAM': 'Latin Am.',
    'TUR': 'ME/Africa/Asia', 'ISR': 'ME/Africa/Asia', 
    'QAT': 'ME/Africa/Asia', 'ARE': 'ME/Africa/Asia',
    'SAU': 'ME/Africa/Asia', 'JOR': 'ME/Africa/Asia', 
    'BHR': 'ME/Africa/Asia', 'PSE': 'ME/Africa/Asia',
    'KAZ': 'ME/Africa/Asia', 'UZB': 'ME/Africa/Asia', 
    'GEO': 'ME/Africa/Asia', 'MNG': 'ME/Africa/Asia',
    'MAR': 'ME/Africa/Asia', 'MUS': 'ME/Africa/Asia',
    'THA': 'ME/Africa/Asia', 'MYS': 'ME/Africa/Asia', 
    'IDN': 'ME/Africa/Asia', 'PHL': 'ME/Africa/Asia',
    'BRN': 'ME/Africa/Asia', 'KHM': 'ME/Africa/Asia',
}

country_stats = pisa.groupby('CNT').agg(
    mean_ses=('ESCS', 'mean'), mean_math=('PV1MATH', 'mean'), n=('ESCS', 'count')
).dropna().reset_index()
country_stats['region'] = country_stats['CNT'].map(region_map).fillna('Other')

region_colors = {
    'East Asia': '#e41a1c', 'Anglo/Nordic': '#377eb8', 'W/S Europe': '#984ea3',
    'E Europe': '#ff7f00', 'Latin Am.': '#999999', 'ME/Africa/Asia': '#dede00', 'Other': '#bebada'
}

fig, ax = plt.subplots(figsize=(15, 10))
for region in sorted(country_stats['region'].unique()):
    rdata = country_stats[country_stats['region'] == region]
    ax.scatter(rdata['mean_ses'], rdata['mean_math'], c=region_colors.get(region, 'gray'),
               s=120, alpha=0.7, label=f'{region} (n={len(rdata)})', edgecolors='black', linewidth=0.5)
    for _, row in rdata.iterrows():
        ax.annotate(row['CNT'], (row['mean_ses'], row['mean_math']),
                   fontsize=8, ha='left', va='bottom', fontweight='bold')

slope, intercept, r, p, se = stats.linregress(country_stats['mean_ses'], country_stats['mean_math'])
x_line = np.linspace(country_stats['mean_ses'].min(), country_stats['mean_ses'].max(), 100)
ax.plot(x_line, slope * x_line + intercept, 'k--', linewidth=2, alpha=0.5, label=f'Trend (r={r:.3f})')

ax.set_xlabel('Country Mean SES (ESCS)', fontsize=13)
ax.set_ylabel('Country Mean Math Score', fontsize=13)
ax.set_title('Between-Country SES vs Math Performance by Region', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIGURE_DIR}/fig_ses_by_region.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig_ses_by_region.png")

# ============================================================
# 6. Fix activity effects figure (no overlapping legend)
# ============================================================
print("\n" + "="*70)
print("6. Activity effects figure — no legend needed (matrix has numbers)")
print("="*70)

# Compute the activity effects matrix by sex
effect_data = {}
for sex_val, sex_name in [(0, 'Male'), (1, 'Female')]:
    subset = pisa_clean[pisa_clean['female'] == sex_val]
    for act_col, act_name in activities.items():
        for out_col, out_name in outcomes.items():
            model = smf.ols(f'{out_col} ~ {act_col} + ESCS', data=subset).fit()
            beta = model.params[act_col] * subset[act_col].std() / subset[out_col].std()
            effect_data[(sex_name, act_name, out_name)] = beta

# Also life satisfaction and belonging
for sex_val, sex_name in [(0, 'Male'), (1, 'Female')]:
    subset = pisa_clean[pisa_clean['female'] == sex_val]
    for act_col, act_name in activities.items():
        for out_col, out_name in [('LIFESAT', 'Life Sat'), ('BELONG', 'Belonging')]:
            sub2 = subset[[out_col, act_col, 'ESCS']].dropna()
            if len(sub2) > 100:
                model = smf.ols(f'{out_col} ~ {act_col} + ESCS', data=sub2).fit()
                beta = model.params[act_col] * sub2[act_col].std() / sub2[out_col].std()
                effect_data[(sex_name, act_name, out_name)] = beta

outcome_names = ['Math', 'Reading', 'Science', 'Life Sat', 'Belonging']
act_names = list(activities.values())

fig, axes = plt.subplots(1, 2, figsize=(18, 8))

for idx, sex_name in enumerate(['Male', 'Female']):
    ax = axes[idx]
    matrix = np.zeros((len(act_names), len(outcome_names)))
    for i, act_name in enumerate(act_names):
        for j, out_name in enumerate(outcome_names):
            key = (sex_name, act_name, out_name)
            matrix[i, j] = effect_data.get(key, np.nan)
    
    # Color: green positive, red negative, white zero
    vmax = max(abs(np.nanmin(matrix)), abs(np.nanmax(matrix)))
    im = ax.imshow(matrix, cmap='RdYlGn', vmin=-vmax, vmax=vmax, aspect='auto')
    
    # Add text annotations
    for i in range(len(act_names)):
        for j in range(len(outcome_names)):
            val = matrix[i, j]
            if not np.isnan(val):
                color = 'white' if abs(val) > vmax * 0.6 else 'black'
                ax.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=9, fontweight='bold', color=color)
    
    ax.set_xticks(range(len(outcome_names)))
    ax.set_xticklabels(outcome_names, fontsize=10, rotation=30, ha='right')
    ax.set_yticks(range(len(act_names)))
    ax.set_yticklabels(act_names, fontsize=10)
    ax.set_title(f'{sex_name}s', fontsize=13, fontweight='bold')

plt.suptitle('SES-Adjusted Screen Activity Effects (β) by Sex\nGreen = positive, Red = negative', fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_activity_effects_by_sex.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: fig_activity_effects_by_sex.png (no legend, numbers in cells)")

print("\n" + "="*70)
print("ROUND 4 COMPLETE")
print("="*70)
