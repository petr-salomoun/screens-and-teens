#!/usr/bin/env python3
"""
Fix figures:
1. fig_dose_response_sex_ses.png - 5 activities × 3 outcomes, standard style (Blue=Boys, Red=Girls, Solid=Q1, Dashed=Q4)
2. fig_gaming_stigma.png - remove right-most panels (usage by gaming level)
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = '/home/salomounp/private/AI/science/screentime'
FIGURE_DIR = f'{BASE_DIR}/analysis/figures/round9'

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

leisure_cols = ['IC178Q01JA', 'IC178Q02JA', 'IC178Q03JA', 'IC178Q05JA']
pisa_clean['all_zero'] = (pisa_clean[leisure_cols] <= 1).all(axis=1)
df = pisa_clean[~pisa_clean['all_zero']].copy()
print(f"Access-only N = {len(df):,}")

df['SES_Q'] = pd.qcut(df['ESCS'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
levels_map = ['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+']
for c, n in activities.items():
    df[f'{n}_level'] = pd.cut(df[c], bins=[0, 1.5, 2.5, 3.5, 4.5, 7],
                              labels=levels_map, include_lowest=True)

# ============================================================
# FIG 1: Dose-Response Sex×SES — 5 activities × 3 outcomes
# Standard style: Blue=Boys, Red=Girls, Solid=Q1, Dashed=Q4
# ============================================================
act_names = list(activities.values())
outcomes = ['ACADEMIC', 'LIFESAT', 'BELONG']
outcome_labels = ['Academic (deviation from optimum, pts)', 'Life Satisfaction', 'Belonging']

colors_sub = {'Q1_Boys': '#1f77b4', 'Q4_Boys': '#1f77b4', 'Q1_Girls': '#d62728', 'Q4_Girls': '#d62728'}
linestyles_sub = {'Q1_Boys': '-', 'Q4_Boys': '--', 'Q1_Girls': '-', 'Q4_Girls': '--'}
markers_sub = {'Q1_Boys': 'o', 'Q4_Boys': 's', 'Q1_Girls': 'o', 'Q4_Girls': 's'}

fig, axes = plt.subplots(5, 3, figsize=(16, 22))

for row, n in enumerate(act_names):
    level_col = f'{n}_level'
    for col, (out, ylabel) in enumerate(zip(outcomes, outcome_labels)):
        ax = axes[row][col]
        for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
            for q in ['Q1', 'Q4']:
                key = f'{q}_{sex_label}'
                sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
                means = sub.groupby(level_col)[out].mean().reindex(levels_map)
                if out == 'ACADEMIC':
                    means = means * 90  # convert to PISA points
                    opt = means.max()
                    plot_vals = means - opt
                else:
                    plot_vals = means
                ax.plot(range(5), plot_vals.values, linestyle=linestyles_sub[key],
                        marker=markers_sub[key], color=colors_sub[key],
                        linewidth=2, markersize=6, label=f'{q} {sex_label}' if row == 0 and col == 0 else '')
        
        if out == 'ACADEMIC':
            ax.axhline(0, color='black', linestyle='--', alpha=0.3)
            ax.set_ylim(-90, 10)
        ax.set_xticks(range(5))
        ax.set_xticklabels(levels_map if row == 4 else [], fontsize=7, rotation=25)
        if col == 0:
            ax.set_ylabel(n, fontsize=11, fontweight='bold')
        if row == 0:
            ax.set_title(ylabel, fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)

axes[0][0].legend(fontsize=8, loc='lower left')
plt.suptitle(f'Dose-Response by Sex × SES: 5 Activities × 3 Outcomes (N={len(df):,})\nBlue=Boys, Red=Girls. Solid=Q1(poor), Dashed=Q4(rich)',
             fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(f'{FIGURE_DIR}/fig_dose_response_sex_ses.png', dpi=150, bbox_inches='tight')
plt.close()
print("Created: fig_dose_response_sex_ses.png")

# ============================================================
# FIG 2: Gaming Stigma — remove right-most panels (usage by gaming level)
# Original had 3 columns: Belonging, LifeSat, Usage. Keep only first 2.
# ============================================================
FIGURE_DIR_8 = f'{BASE_DIR}/analysis/figures/round8'

# Recompute gaming stigma with only Belonging and LifeSat panels
gaming_levels = ['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+']
df['Gaming_level'] = pd.cut(df['Gaming'], bins=[0, 1.5, 2.5, 3.5, 4.5, 7],
                            labels=gaming_levels, include_lowest=True)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

for row, (sex_val, sex_label) in enumerate([(0, 'Boys'), (1, 'Girls')]):
    for col, (out, ylabel) in enumerate([('BELONG', 'School Belonging'), ('LIFESAT', 'Life Satisfaction')]):
        ax = axes[row][col]
        for q in ['Q1', 'Q4']:
            key = f'{q}_{sex_label}'
            sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
            means = sub.groupby('Gaming_level')[out].mean().reindex(gaming_levels)
            ax.plot(range(5), means.values, linestyle=linestyles_sub[key],
                    marker=markers_sub[key], color=colors_sub[key],
                    linewidth=2.5, markersize=7, label=f'{q} {sex_label}' if col == 0 else '')
        
        ax.set_xticks(range(5))
        ax.set_xticklabels(gaming_levels, fontsize=8, rotation=25)
        if row == 0:
            ax.set_title(ylabel, fontsize=12, fontweight='bold')
        if col == 0:
            ax.set_ylabel(sex_label, fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc='best')

plt.suptitle(f'Gaming Stigma: Belonging and Life Satisfaction by Sex × SES (N={len(df):,})\nBlue=Boys, Red=Girls. Solid=Q1(poor), Dashed=Q4(rich)',
             fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(f'{FIGURE_DIR_8}/fig_gaming_stigma.png', dpi=150, bbox_inches='tight')
plt.close()
print("Created: fig_gaming_stigma.png (without usage panels)")
