#!/usr/bin/env python3
"""
Round 9: Major revision — exclude no-access students, add News as 5th activity
==============================================================================
All dose-response figures regenerated with:
- Access-only sample (exclude 1,657 all-zero students)
- 5 activities: Gaming, SM, Browsing, Video, News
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
OUTPUT_DIR = f'{BASE_DIR}/analysis/outputs/round9'
FIGURE_DIR = f'{BASE_DIR}/analysis/figures/round9'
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
    'IC178Q06JA': 'News',
}
act_cols = list(activities.keys())

pisa_clean = pisa[['PV1MATH', 'PV1READ', 'PV1SCIE', 'LIFESAT', 'BELONG',
                   'ESCS', 'female', 'CNT'] + act_cols].dropna()
for col in ['PV1MATH', 'PV1READ', 'PV1SCIE']:
    pisa_clean[f'{col}_z'] = (pisa_clean[col] - pisa_clean[col].mean()) / pisa_clean[col].std()
pisa_clean['ACADEMIC'] = (pisa_clean['PV1MATH_z'] + pisa_clean['PV1READ_z'] + pisa_clean['PV1SCIE_z']) / 3

for c, n in activities.items():
    pisa_clean[n] = pisa_clean[c]

# Exclude no-access (all-zero on leisure activities, using 4 core leisure ones)
leisure_cols = ['IC178Q01JA', 'IC178Q02JA', 'IC178Q03JA', 'IC178Q05JA']
pisa_clean['all_zero'] = (pisa_clean[leisure_cols] <= 1).all(axis=1)
n_excluded = pisa_clean['all_zero'].sum()
print(f"Total N = {len(pisa_clean):,}")
print(f"Excluding {n_excluded:,} no-access students ({n_excluded/len(pisa_clean)*100:.1f}%)")

# The analysis sample
df = pisa_clean[~pisa_clean['all_zero']].copy()
print(f"Analysis N = {len(df):,}")

df['SES_Q'] = pd.qcut(df['ESCS'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])

scale_to_hours = {1: 0, 2: 0.25, 3: 0.75, 4: 1.5, 5: 3.0, 6: 5.0, 7: 7.0}
for c, n in activities.items():
    df[f'{n}_hrs'] = df[c].map(scale_to_hours)

levels_map = ['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+']
for c, n in activities.items():
    df[f'{n}_level'] = pd.cut(df[c], bins=[0, 1.5, 2.5, 3.5, 4.5, 7],
                              labels=levels_map, include_lowest=True)

# Total screen time
df['Total_hrs'] = sum(df[f'{n}_hrs'] for n in activities.values())

# ============================================================
# FIGURE 1: 5-activity dose-response (replaces old 4-activity + total)
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes_flat = axes.flatten()

for idx, (c, n) in enumerate(activities.items()):
    ax = axes_flat[idx]
    level_col = f'{n}_level'
    means = df.groupby(level_col)['ACADEMIC'].mean().reindex(levels_map) * 90
    opt = means.max()
    dev = means - opt
    
    ax.plot(range(5), dev.values, '-o', color='steelblue', linewidth=2.5, markersize=10)
    opt_idx = np.nanargmax(means.values)
    ax.plot(opt_idx, 0, '*', color='red', markersize=15, zorder=5)
    ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_xticks(range(5))
    ax.set_xticklabels(levels_map, fontsize=8, rotation=20)
    ax.set_title(f'{n}\n(opt: {levels_map[opt_idx]}, penalty: {dev.iloc[-1]:+.0f} pts at 4h+)',
                 fontsize=11, fontweight='bold')
    ax.set_ylabel('Academic Deviation (pts)')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-60, 10)

# Total in last panel
ax = axes_flat[5]
hour_bins = [0, 1, 2, 4, 6, 8, 30]
hour_labels = ['0-1h', '1-2h', '2-4h', '4-6h', '6-8h', '8h+']
df['Total_hrs_bin'] = pd.cut(df['Total_hrs'], bins=hour_bins, labels=hour_labels, include_lowest=True)
means = df.groupby('Total_hrs_bin')['ACADEMIC'].mean().reindex(hour_labels) * 90
opt = means.max()
dev = means - opt
ax.plot(range(len(hour_labels)), dev.values, '-o', color='steelblue', linewidth=2.5, markersize=10)
opt_idx = np.nanargmax(means.values)
ax.plot(opt_idx, 0, '*', color='red', markersize=15, zorder=5)
ax.axhline(0, color='black', linestyle='--', alpha=0.3)
ax.set_xticks(range(len(hour_labels)))
ax.set_xticklabels(hour_labels, fontsize=9)
ax.set_title(f'Total Screen Time\n(opt: {hour_labels[opt_idx]}, penalty: {dev.iloc[-1]:+.0f} pts at 8h+)',
             fontsize=11, fontweight='bold')
ax.set_ylabel('Academic Deviation (pts)')
ax.grid(True, alpha=0.3)
ax.set_ylim(-60, 10)

plt.suptitle(f'Dose-Response: 5 Activities + Total → Academic Composite (N={len(df):,}, access-only)\nRed star = optimum. No-access students excluded.',
             fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_dose_response_5act.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 2: Deviation by Sex × SES for all 5 activities
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
axes_flat = axes.flatten()

colors = {'Q1_Boys': '#1f77b4', 'Q4_Boys': '#2ca02c', 'Q1_Girls': '#d62728', 'Q4_Girls': '#9467bd'}
markers = {'Q1_Boys': 'o', 'Q4_Boys': 's', 'Q1_Girls': 'o', 'Q4_Girls': 's'}
linestyles = {'Q1_Boys': '-', 'Q4_Boys': '-', 'Q1_Girls': '--', 'Q4_Girls': '--'}

for idx, (c, n) in enumerate(activities.items()):
    ax = axes_flat[idx]
    level_col = f'{n}_level'
    
    for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
        for q in ['Q1', 'Q4']:
            key = f'{q}_{sex_label}'
            sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
            means = sub.groupby(level_col)['ACADEMIC'].mean().reindex(levels_map) * 90
            opt = means.max()
            dev = means - opt
            ax.plot(range(5), dev.values, f'{linestyles[key]}{markers[key]}',
                    color=colors[key], linewidth=2, markersize=7, label=f'{q} {sex_label}')
    
    ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_xticks(range(5))
    ax.set_xticklabels(levels_map, fontsize=7, rotation=25)
    ax.set_title(n, fontsize=12, fontweight='bold')
    ax.set_ylabel('Deviation from subgroup optimum (pts)')
    ax.legend(fontsize=7, loc='lower left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-80, 10)

# Total in last panel
ax = axes_flat[5]
for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
    for q in ['Q1', 'Q4']:
        key = f'{q}_{sex_label}'
        sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
        means = sub.groupby('Total_hrs_bin')['ACADEMIC'].mean().reindex(hour_labels) * 90
        opt = means.max()
        dev = means - opt
        ax.plot(range(len(hour_labels)), dev.values, f'{linestyles[key]}{markers[key]}',
                color=colors[key], linewidth=2, markersize=7, label=f'{q} {sex_label}')
ax.axhline(0, color='black', linestyle='--', alpha=0.3)
ax.set_xticks(range(len(hour_labels)))
ax.set_xticklabels(hour_labels, fontsize=8)
ax.set_title('Total', fontsize=12, fontweight='bold')
ax.legend(fontsize=7, loc='lower left')
ax.grid(True, alpha=0.3)
ax.set_ylim(-80, 10)

plt.suptitle(f'Deviation from Subgroup Optimum: 5 Activities + Total by Sex × SES (N={len(df):,})',
             fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_deviation_5act_ses_sex.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Print optimum table
# ============================================================
print(f"\n  Optimum by Sex × SES (access-only, N={len(df):,}):")
print(f"  {'Activity':<12} {'Q1 Boys':<12} {'Q4 Boys':<12} {'Q1 Girls':<12} {'Q4 Girls'}")
for n in activities.values():
    level_col = f'{n}_level'
    row = [n]
    for sex_val in [0, 1]:
        for q in ['Q1', 'Q4']:
            sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
            means = sub.groupby(level_col)['ACADEMIC'].mean().reindex(levels_map) * 90
            row.append(means.idxmax())
    print(f"  {row[0]:<12} {row[1]:<12} {row[2]:<12} {row[3]:<12} {row[4]}")

# Total
for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
    for q in ['Q1', 'Q4']:
        sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
        means = sub.groupby('Total_hrs_bin')['ACADEMIC'].mean().reindex(hour_labels) * 90
        print(f"  Total {q} {sex_label}: optimum={means.idxmax()}")

# ============================================================
# Print zero-use penalties (access-only)
# ============================================================
print(f"\n  Zero-use penalties (access-only):")
print(f"  {'Activity':<12} {'Overall':<10} {'Q1 Boys':<10} {'Q4 Boys':<10} {'Q1 Girls':<10} {'Q4 Girls'}")
for n in activities.values():
    level_col = f'{n}_level'
    means_all = df.groupby(level_col)['ACADEMIC'].mean().reindex(levels_map) * 90
    zero_all = means_all.iloc[0] - means_all.max()
    
    row = [n, f'{zero_all:+.0f}']
    for sex_val in [0, 1]:
        for q in ['Q1', 'Q4']:
            sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
            means = sub.groupby(level_col)['ACADEMIC'].mean().reindex(levels_map) * 90
            pen = means.iloc[0] - means.max()
            row.append(f'{pen:+.0f}')
    print(f"  {row[0]:<12} {row[1]:<10} {row[2]:<10} {row[3]:<10} {row[4]:<10} {row[5]}")

# ============================================================
# FIGURE 3: Interaction matrix with 5 activities
# ============================================================
act_names = list(activities.values())
# Median split for moderation analysis
for n in act_names:
    med = df[n].median()
    df[f'{n}_bin'] = np.where(df[n] <= med, 'Low', 'High')

interaction_matrix = np.zeros((5, 5))
for i, focal in enumerate(act_names):
    for j, moderator in enumerate(act_names):
        if i == j:
            continue
        effects = {}
        for mod_level in ['Low', 'High']:
            subset = df[df[f'{moderator}_bin'] == mod_level]
            r, _ = stats.pearsonr(subset[focal], subset['ACADEMIC'])
            effects[mod_level] = r
        interaction_matrix[i, j] = effects['High'] - effects['Low']

fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(interaction_matrix, cmap='RdBu_r', vmin=-0.15, vmax=0.15, aspect='auto')
ax.set_xticks(range(5))
ax.set_xticklabels(act_names, fontsize=11)
ax.set_yticks(range(5))
ax.set_yticklabels(act_names, fontsize=11)
ax.set_xlabel('Moderator (Low vs High)', fontsize=12)
ax.set_ylabel('Focal Activity', fontsize=12)
for i in range(5):
    for j in range(5):
        if i == j:
            ax.text(j, i, '—', ha='center', va='center', fontsize=10)
        else:
            color = 'white' if abs(interaction_matrix[i, j]) > 0.06 else 'black'
            ax.text(j, i, f'{interaction_matrix[i, j]:+.3f}', ha='center', va='center', fontsize=9, color=color)
plt.colorbar(im, ax=ax, label='Interaction (Δr)')
ax.set_title(f'Activity Interaction Matrix (5 activities, N={len(df):,})\nHow does HIGH use of column activity change the academic effect of row activity?',
             fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIGURE_DIR}/fig_interaction_matrix_5act.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# Summary statistics
# ============================================================
print(f"\n\n  SUMMARY (N={len(df):,}, access-only, 5 activities):")
print(f"  Mean total screen: {df['Total_hrs'].mean():.1f}h/day")
print(f"  SES range: {df['ESCS'].min():.2f} to {df['ESCS'].max():.2f}")
print(f"  Sex: {(df['female']==0).sum():,} boys, {(df['female']==1).sum():,} girls")

# Save key data
results = []
for n in act_names:
    level_col = f'{n}_level'
    means = df.groupby(level_col)['ACADEMIC'].mean().reindex(levels_map) * 90
    for i, lev in enumerate(levels_map):
        results.append({'activity': n, 'level': lev, 'academic': means.iloc[i]})
pd.DataFrame(results).to_csv(f'{OUTPUT_DIR}/dose_response_5act.csv', index=False)

print("\nDone. Figures saved to", FIGURE_DIR)
