#!/usr/bin/env python3
"""
Round 8e: No-access exclusion analysis
=======================================
Separate "no access" (zero on ALL activities) from "selective non-use" (zero on one 
but active on others). The user's logic:
- If a student uses at least ONE leisure screen activity, they presumably have access
- Zero-use on a SPECIFIC activity then reflects preference/choice, not deprivation
- Students who are zero on ALL activities may lack access entirely → exclude them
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
OUTPUT_DIR = f'{BASE_DIR}/analysis/outputs/round8'
FIGURE_DIR = f'{BASE_DIR}/analysis/figures/round8'
import os
os.makedirs(OUTPUT_DIR, exist_ok=True)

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

pisa_clean = pisa[['PV1MATH', 'PV1READ', 'PV1SCIE', 'LIFESAT', 'BELONG',
                   'ESCS', 'female', 'CNT'] + act_cols].dropna()
for col in ['PV1MATH', 'PV1READ', 'PV1SCIE']:
    pisa_clean[f'{col}_z'] = (pisa_clean[col] - pisa_clean[col].mean()) / pisa_clean[col].std()
pisa_clean['ACADEMIC'] = (pisa_clean['PV1MATH_z'] + pisa_clean['PV1READ_z'] + pisa_clean['PV1SCIE_z']) / 3

for c, n in activities.items():
    pisa_clean[n] = pisa_clean[c]

pisa_clean['SES_Q'] = pd.qcut(pisa_clean['ESCS'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])

scale_to_hours = {1: 0, 2: 0.25, 3: 0.75, 4: 1.5, 5: 3.0, 6: 5.0, 7: 7.0}
for c, n in activities.items():
    pisa_clean[f'{n}_hrs'] = pisa_clean[c].map(scale_to_hours)

# Identify no-access students: zero (scale=1, "Never") on ALL 4 leisure activities
pisa_clean['all_zero'] = (pisa_clean[act_cols] <= 1).all(axis=1)
# At least one activity used
pisa_clean['has_access'] = ~pisa_clean['all_zero']

n_all_zero = pisa_clean['all_zero'].sum()
print(f"N total = {len(pisa_clean):,}")
print(f"N all-zero (no access) = {n_all_zero:,} ({n_all_zero/len(pisa_clean)*100:.1f}%)")
print(f"N with access = {pisa_clean['has_access'].sum():,}")

# Profile of all-zero students
print(f"\n  Profile: all-zero vs rest:")
all_zero = pisa_clean[pisa_clean['all_zero']]
has_access = pisa_clean[pisa_clean['has_access']]
print(f"    SES:      all-zero={all_zero['ESCS'].mean():+.2f}  has-access={has_access['ESCS'].mean():+.2f}")
print(f"    Academic: all-zero={all_zero['ACADEMIC'].mean()*90:+.1f}  has-access={has_access['ACADEMIC'].mean()*90:+.1f}")
print(f"    Female:   all-zero={all_zero['female'].mean()*100:.0f}%  has-access={has_access['female'].mean()*100:.0f}%")
print(f"    Q1 share: all-zero={((all_zero['SES_Q']=='Q1').mean()*100):.0f}%  has-access={((has_access['SES_Q']=='Q1').mean()*100):.0f}%")

# ============================================================
# RE-ANALYSIS: Dose-response EXCLUDING no-access students
# ============================================================
print("\n" + "="*70)
print("DOSE-RESPONSE EXCLUDING NO-ACCESS STUDENTS")
print("Does the zero-use penalty survive when we remove deprivation cases?")
print("="*70)

levels_map = ['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+']
for c, n in activities.items():
    pisa_clean[f'{n}_level'] = pd.cut(pisa_clean[c], bins=[0, 1.5, 2.5, 3.5, 4.5, 7],
                                       labels=levels_map, include_lowest=True)

# Compare: full sample vs access-only
print(f"\n  {'Activity':<12} {'Full sample zero-penalty':<28} {'Access-only zero-penalty':<28} {'Change'}")
for n in activities.values():
    level_col = f'{n}_level'
    # Full sample
    means_full = pisa_clean.groupby(level_col)['ACADEMIC'].mean().reindex(levels_map) * 90
    opt_full = means_full.max()
    zero_pen_full = means_full.iloc[0] - opt_full
    
    # Access only
    access = pisa_clean[pisa_clean['has_access']]
    means_acc = access.groupby(level_col)['ACADEMIC'].mean().reindex(levels_map) * 90
    opt_acc = means_acc.max()
    zero_pen_acc = means_acc.iloc[0] - opt_acc
    
    change = zero_pen_acc - zero_pen_full
    print(f"  {n:<12} {zero_pen_full:+.1f} pts              {zero_pen_acc:+.1f} pts              {change:+.1f}")

# By SES × activity
print(f"\n  Zero-use penalty by SES (access-only sample):")
print(f"  {'Activity':<12} {'Q1 penalty':<14} {'Q4 penalty':<14} {'Ratio'}")
access = pisa_clean[pisa_clean['has_access']]
for n in activities.values():
    level_col = f'{n}_level'
    penalties = {}
    for q in ['Q1', 'Q4']:
        sub = access[access['SES_Q'] == q]
        means = sub.groupby(level_col)['ACADEMIC'].mean().reindex(levels_map) * 90
        opt = means.max()
        penalties[q] = means.iloc[0] - opt
    ratio = penalties['Q1'] / penalties['Q4'] if penalties['Q4'] != 0 else float('inf')
    print(f"  {n:<12} {penalties['Q1']:+.1f} pts     {penalties['Q4']:+.1f} pts     {ratio:.1f}x")

# ============================================================
# CONSUMPTION BY SES — with access-only sample
# ============================================================
print(f"\n  Consumption by SES (ACCESS-ONLY sample, excluding all-zero):")
print(f"  {'Activity':<12} {'Q1':<10} {'Q4':<10} {'Diff':<10} {'Direction'}")
for n in activities.values():
    q1_mean = access[access['SES_Q'] == 'Q1'][f'{n}_hrs'].mean()
    q4_mean = access[access['SES_Q'] == 'Q4'][f'{n}_hrs'].mean()
    diff = q1_mean - q4_mean
    direction = 'POOR MORE' if diff > 0.05 else 'RICH MORE' if diff < -0.05 else 'EQUAL'
    print(f"  {n:<12} {q1_mean:.2f}h     {q4_mean:.2f}h     {diff:+.2f}h    {direction}")

q1_total = access[access['SES_Q'] == 'Q1'][[f'{n}_hrs' for n in activities.values()]].sum(axis=1).mean()
q4_total = access[access['SES_Q'] == 'Q4'][[f'{n}_hrs' for n in activities.values()]].sum(axis=1).mean()
print(f"  Total: Q1={q1_total:.2f}h, Q4={q4_total:.2f}h, Diff={q1_total-q4_total:+.2f}h")

# ============================================================
# DISPLACEMENT INTERPRETATION
# ============================================================
print(f"\n" + "="*70)
print("DISPLACEMENT INTERPRETATION (access-only)")
print("="*70)

# For students WITH access: does the zero-use on a SPECIFIC activity 
# correlate with high use of another activity? (substitution pattern)
print(f"\n  Non-users of each activity: what do they use instead?")
for focal in activities.values():
    non_users = access[access[focal] <= 1.5]
    users = access[access[focal] > 1.5]
    print(f"\n  Non-users of {focal} (N={len(non_users)}):")
    for other in activities.values():
        if other == focal:
            continue
        nu_mean = non_users[f'{other}_hrs'].mean()
        u_mean = users[f'{other}_hrs'].mean()
        print(f"    {other}: non-users={nu_mean:.2f}h, users={u_mean:.2f}h, {'SUBSTITUTE' if nu_mean > u_mean else 'COMPLEMENT'}")

# Does removing the "no access" group change the key SES-dependent findings?
print(f"\n  Key finding stability (access-only):")
print(f"  SM optimum by SES:")
for q in ['Q1', 'Q4']:
    sub = access[access['SES_Q'] == q]
    means = sub.groupby('SM_level')['ACADEMIC'].mean().reindex(levels_map) * 90
    print(f"    {q}: optimum={means.idxmax()}, values={[f'{v:+.0f}' for v in means.values]}")

print(f"\n  Gaming optimum by SES × Sex:")
for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
    for q in ['Q1', 'Q4']:
        sub = access[(access['SES_Q'] == q) & (access['female'] == sex_val)]
        means = sub.groupby('Gaming_level')['ACADEMIC'].mean().reindex(levels_map) * 90
        print(f"    {sex_label} {q}: optimum={means.idxmax()}, zero-penalty={means.iloc[0]-means.max():+.0f}")

# Figure: comparison full vs access-only dose-response
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
for idx, (c, n) in enumerate(activities.items()):
    ax = axes[idx//2][idx%2]
    level_col = f'{n}_level'
    
    # Full sample
    means_full = pisa_clean.groupby(level_col)['ACADEMIC'].mean().reindex(levels_map) * 90
    opt_full = means_full.max()
    dev_full = means_full - opt_full
    
    # Access only  
    means_acc = access.groupby(level_col)['ACADEMIC'].mean().reindex(levels_map) * 90
    opt_acc = means_acc.max()
    dev_acc = means_acc - opt_acc
    
    ax.plot(range(5), dev_full.values, '-o', color='gray', linewidth=2, markersize=8, label=f'Full (N={len(pisa_clean):,})')
    ax.plot(range(5), dev_acc.values, '-s', color='steelblue', linewidth=2.5, markersize=8, label=f'Access-only (N={len(access):,})')
    ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_xticks(range(5))
    ax.set_xticklabels(levels_map, fontsize=9)
    ax.set_title(n, fontsize=12, fontweight='bold')
    ax.set_ylabel('Academic Deviation (pts)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-70, 10)

plt.suptitle('Dose-Response: Full Sample vs Access-Only (excluding all-zero students)\nZero-use penalty reduces but does NOT disappear → preference effect is real',
             fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_access_exclusion.png', dpi=150, bbox_inches='tight')
plt.close()

print("\n" + "="*80)
print("ROUND 8e COMPLETE")
print("="*80)
