#!/usr/bin/env python3
"""
Round 8b: Deep interaction analysis + Total screen time as 5th factor
=====================================================================
1. Full 4x4 interaction matrix: for each pair of activities, how does one
   moderate the other's effect on academics?
2. Total screen time dose-response (as a standalone factor)
3. Total screen time effect AFTER controlling for individual activity mix
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = '/home/salomounp/private/AI/science/screentime'
OUTPUT_DIR = f'{BASE_DIR}/analysis/outputs/round8'
FIGURE_DIR = f'{BASE_DIR}/analysis/figures/round8'
import os
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

print("Loading PISA...")
pisa = pd.read_parquet(f'{BASE_DIR}/data/raw/pisa/pisa2022_selected.parquet')
pisa['female'] = (pisa['ST004D01T'] == 1).astype(float)

activities = {
    'IC178Q01JA': 'Gaming',
    'IC178Q02JA': 'SM',
    'IC178Q03JA': 'Browsing',
    'IC178Q05JA': 'Video',
}
act_cols = list(activities.keys())
act_names = list(activities.values())

pisa_clean = pisa[['PV1MATH', 'PV1READ', 'PV1SCIE', 'LIFESAT', 'BELONG',
                   'ESCS', 'female', 'CNT'] + act_cols].dropna()
for col in ['PV1MATH', 'PV1READ', 'PV1SCIE']:
    pisa_clean[f'{col}_z'] = (pisa_clean[col] - pisa_clean[col].mean()) / pisa_clean[col].std()
pisa_clean['ACADEMIC'] = (pisa_clean['PV1MATH_z'] + pisa_clean['PV1READ_z'] + pisa_clean['PV1SCIE_z']) / 3

# Rename columns for readability
for c, n in activities.items():
    pisa_clean[n] = pisa_clean[c]

# Total screen time
pisa_clean['Total'] = sum(pisa_clean[c] for c in act_cols)

# Create Low/High bins for each activity (median split)
for n in act_names:
    med = pisa_clean[n].median()
    pisa_clean[f'{n}_bin'] = np.where(pisa_clean[n] <= med, 'Low', 'High')

levels_map = ['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+']
for c, n in activities.items():
    pisa_clean[f'{n}_level'] = pd.cut(pisa_clean[c], bins=[0, 1.5, 2.5, 3.5, 4.5, 7],
                                       labels=levels_map, include_lowest=True)

# Total screen time levels (sum of 4 activities, scale 4-28)
total_q = pd.qcut(pisa_clean['Total'], 5, duplicates='drop')
total_labels = [f'Q{i+1}' for i in range(total_q.cat.categories.size)]
pisa_clean['Total_level'] = pd.qcut(pisa_clean['Total'], len(total_labels), labels=total_labels, duplicates='drop')

print(f"N = {len(pisa_clean):,}")

# ============================================================
# PART 1: Full 4x4 interaction matrix
# ============================================================
print("\n" + "="*70)
print("FULL INTERACTION MATRIX: How does each activity moderate another?")
print("For each pair (A, B): effect of A on academics at Low-B vs High-B")
print("="*70)

interaction_matrix = {}
print(f"\n  {'Focal→':<12} {'Moderated by':<12} {'Effect@LowMod':<15} {'Effect@HighMod':<15} {'Interaction':<12}")

for focal in act_names:
    interaction_matrix[focal] = {}
    for moderator in act_names:
        if focal == moderator:
            interaction_matrix[focal][moderator] = 0
            continue
        
        # Effect of focal at Low moderator vs High moderator
        effects = {}
        for mod_level in ['Low', 'High']:
            subset = pisa_clean[pisa_clean[f'{moderator}_bin'] == mod_level]
            # Correlation of focal with ACADEMIC in this subset
            r, p = stats.pearsonr(subset[focal], subset['ACADEMIC'])
            effects[mod_level] = r
        
        interaction = effects['High'] - effects['Low']
        interaction_matrix[focal][moderator] = interaction
        print(f"  {focal:<12} {moderator:<12} r={effects['Low']:+.3f}        r={effects['High']:+.3f}        {interaction:+.3f}")

# ============================================================
# PART 2: Total screen time dose-response
# ============================================================
print("\n" + "="*70)
print("TOTAL SCREEN TIME: Dose-response as standalone factor")
print("="*70)

outcomes = {'ACADEMIC': 90, 'LIFESAT': 1, 'BELONG': 1}
print(f"\n  {'Total Q':<10} {'Academic':<12} {'LifeSat':<10} {'Belonging':<10} {'Mean Total':<12} {'N'}")
total_dr = []
for q in total_labels:
    sub = pisa_clean[pisa_clean['Total_level'] == q]
    acad = sub['ACADEMIC'].mean() * 90
    ls = sub['LIFESAT'].dropna().mean()
    bel = sub['BELONG'].dropna().mean()
    mt = sub['Total'].mean()
    total_dr.append({'quintile': q, 'academic': acad, 'lifesat': ls, 'belonging': bel, 'mean_total': mt, 'n': len(sub)})
    print(f"  {q:<10} {acad:+.1f}       {ls:.2f}      {bel:.2f}      {mt:.1f}         {len(sub)}")

# By sex
print("\n  Total screen time by sex:")
for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
    sub_sex = pisa_clean[pisa_clean['female'] == sex_val]
    print(f"  {sex_label}:")
    for q in total_labels:
        sub = sub_sex[sub_sex['Total_level'] == q]
        if len(sub) > 50:
            acad = sub['ACADEMIC'].mean() * 90
            print(f"    {q}: Academic={acad:+.1f}  N={len(sub)}")

# ============================================================
# PART 3: Total screen time AFTER controlling for mix
# ============================================================
print("\n" + "="*70)
print("TOTAL vs MIX: Does total matter after controlling for individual activities?")
print("="*70)

import statsmodels.formula.api as smf

# Model 1: Individual activities only
m1 = smf.ols('ACADEMIC ~ Gaming + SM + Browsing + Video', data=pisa_clean).fit()
print(f"\n  Model 1 (individual activities only): R² = {m1.rsquared:.4f}")

# Model 2: Total only
m2 = smf.ols('ACADEMIC ~ Total', data=pisa_clean).fit()
print(f"  Model 2 (total only): R² = {m2.rsquared:.4f}")

# Model 3: Individual + Total
m3 = smf.ols('ACADEMIC ~ Gaming + SM + Browsing + Video + Total', data=pisa_clean).fit()
print(f"  Model 3 (individual + total): R² = {m3.rsquared:.4f}")
print(f"  Total coefficient in Model 3: β={m3.params['Total']:.4f}, p={m3.pvalues['Total']:.4f}")

# Model 4: Individual + quadratic terms + Total
pisa_clean['Gaming2'] = pisa_clean['Gaming']**2
pisa_clean['SM2'] = pisa_clean['SM']**2
pisa_clean['Video2'] = pisa_clean['Video']**2
pisa_clean['Browsing2'] = pisa_clean['Browsing']**2
pisa_clean['Total2'] = pisa_clean['Total']**2

m4 = smf.ols('ACADEMIC ~ Gaming + Gaming2 + SM + SM2 + Browsing + Browsing2 + Video + Video2 + Total + Total2', data=pisa_clean).fit()
print(f"  Model 4 (quadratic + total): R² = {m4.rsquared:.4f}")
print(f"  Total: β={m4.params['Total']:.4f} (p={m4.pvalues['Total']:.4f})")
print(f"  Total²: β={m4.params['Total2']:.4f} (p={m4.pvalues['Total2']:.4f})")

# Model 5: All pairwise interactions
m5 = smf.ols('ACADEMIC ~ Gaming*SM + Gaming*Video + Gaming*Browsing + SM*Video + SM*Browsing + Video*Browsing + Total', data=pisa_clean).fit()
print(f"  Model 5 (all interactions + total): R² = {m5.rsquared:.4f}")
print(f"\n  Interaction coefficients:")
for param in m5.params.index:
    if ':' in param:
        print(f"    {param:<25} β={m5.params[param]:.5f}  p={m5.pvalues[param]:.4f}")

# ============================================================
# FIGURES
# ============================================================

# Figure 1: 4x4 interaction heatmap
fig, ax = plt.subplots(figsize=(8, 7))
matrix = np.array([[interaction_matrix[f][m] for m in act_names] for f in act_names])
im = ax.imshow(matrix, cmap='RdBu_r', vmin=-0.1, vmax=0.1, aspect='auto')
ax.set_xticks(range(4))
ax.set_xticklabels(act_names, fontsize=11)
ax.set_yticks(range(4))
ax.set_yticklabels(act_names, fontsize=11)
ax.set_xlabel('Moderator (Low vs High)', fontsize=12)
ax.set_ylabel('Focal Activity', fontsize=12)
for i in range(4):
    for j in range(4):
        color = 'white' if abs(matrix[i, j]) > 0.05 else 'black'
        ax.text(j, i, f'{matrix[i, j]:+.3f}', ha='center', va='center', fontsize=10, color=color)
plt.colorbar(im, ax=ax, label='Interaction (Δr)')
ax.set_title('Activity Interaction Matrix\nHow does one activity moderate another\'s academic effect?\n(Positive = synergy, Negative = antagonism)', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIGURE_DIR}/fig_interaction_matrix.png', dpi=150, bbox_inches='tight')
plt.close()

# Figure 2: Total screen time dose-response (5th factor)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel A: Total → Academic
ax = axes[0]
vals = [d['academic'] for d in total_dr]
opt = max(vals)
dev = [v - opt for v in vals]
ax.plot(range(len(total_labels)), dev, '-o', color='steelblue', linewidth=2.5, markersize=10)
ax.axhline(0, color='black', linestyle='--', alpha=0.3)
ax.set_xticks(range(len(total_labels)))
ax.set_xticklabels([f'{d["quintile"]}\n({d["mean_total"]:.0f})' for d in total_dr], fontsize=9)
ax.set_ylabel('Academic Deviation (pts)')
ax.set_xlabel('Total Screen Time Quintile (sum of 4 activities)')
ax.set_title('A) Total Screen Time → Academics', fontweight='bold')
ax.grid(True, alpha=0.3)

# Panel B: Total → LifeSat
ax = axes[1]
vals = [d['lifesat'] for d in total_dr]
ax.plot(range(len(total_labels)), vals, '-o', color='#ff7f00', linewidth=2.5, markersize=10)
ax.set_xticks(range(len(total_labels)))
ax.set_xticklabels([d['quintile'] for d in total_dr], fontsize=9)
ax.set_ylabel('Life Satisfaction')
ax.set_title('B) Total Screen Time → Life Satisfaction', fontweight='bold')
ax.grid(True, alpha=0.3)

# Panel C: Total → Belonging
ax = axes[2]
vals = [d['belonging'] for d in total_dr]
ax.plot(range(len(total_labels)), vals, '-o', color='#2ca02c', linewidth=2.5, markersize=10)
ax.set_xticks(range(len(total_labels)))
ax.set_xticklabels([d['quintile'] for d in total_dr], fontsize=9)
ax.set_ylabel('Belonging')
ax.set_title('C) Total Screen Time → Belonging', fontweight='bold')
ax.grid(True, alpha=0.3)

plt.suptitle('Total Screen Time as a Standalone Factor (PISA 2022)', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_total_screentime.png', dpi=150, bbox_inches='tight')
plt.close()

# Figure 3: Total + individual activities combined dose-response (5 panels)
all_factors = list(activities.items()) + [('Total', 'Total')]
fig, axes = plt.subplots(1, 5, figsize=(22, 5))

for idx, (col_or_name, name) in enumerate(all_factors):
    ax = axes[idx]
    if name == 'Total':
        level_col = 'Total_level'
        labels = total_labels
    else:
        level_col = f'{name}_level'
        labels = levels_map
    
    means = pisa_clean.groupby(level_col)['ACADEMIC'].mean().reindex(labels) * 90
    optimum = means.max()
    deviation = means - optimum
    
    ax.plot(range(len(labels)), deviation.values, '-o', color='steelblue', linewidth=2.5, markersize=8)
    opt_idx = np.nanargmax(means.values)
    ax.plot(opt_idx, 0, '*', color='red', markersize=15, zorder=5)
    ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7, rotation=30)
    ax.set_title(name, fontsize=12, fontweight='bold')
    ax.set_ylabel('Academic Deviation (pts)' if idx == 0 else '')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-70, 10)

plt.suptitle('Dose-Response: 4 Activities + Total Screen Time → Academic Composite\nRed star = optimum level', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_5factor_dose_response.png', dpi=150, bbox_inches='tight')
plt.close()

# Save
pd.DataFrame(total_dr).to_csv(f'{OUTPUT_DIR}/total_screentime_dr.csv', index=False)
pd.DataFrame(interaction_matrix).to_csv(f'{OUTPUT_DIR}/interaction_matrix.csv')

print("\n" + "="*80)
print("ROUND 8b COMPLETE")
print("="*80)
print(f"""
KEY FINDINGS:

INTERACTION MATRIX:
  Strongest interactions will show which activity pairs amplify/cancel effects.

TOTAL SCREEN TIME:
  Model comparison reveals whether total matters beyond individual activities.

FIGURES SAVED:
  - fig_interaction_matrix.png — 4x4 moderation heatmap
  - fig_total_screentime.png — Total dose-response for 3 outcomes
  - fig_5factor_dose_response.png — 5-panel (Gaming, SM, Browsing, Video, Total)
""")
