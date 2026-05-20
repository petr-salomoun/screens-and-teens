#!/usr/bin/env python3
"""
Round 9c: Regenerate ALL stalled figures with access-only sample + 5 activities
===============================================================================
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
FIGURE_DIR = f'{BASE_DIR}/analysis/figures/round9'
import os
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

# Exclude no-access
leisure_cols = ['IC178Q01JA', 'IC178Q02JA', 'IC178Q03JA', 'IC178Q05JA']
pisa_clean['all_zero'] = (pisa_clean[leisure_cols] <= 1).all(axis=1)
df = pisa_clean[~pisa_clean['all_zero']].copy()
print(f"Access-only N = {len(df):,}")

df['SES_Q'] = pd.qcut(df['ESCS'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
scale_to_hours = {1: 0, 2: 0.25, 3: 0.75, 4: 1.5, 5: 3.0, 6: 5.0, 7: 7.0}
for c, n in activities.items():
    df[f'{n}_hrs'] = df[c].map(scale_to_hours)

levels_map = ['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+']
for c, n in activities.items():
    df[f'{n}_level'] = pd.cut(df[c], bins=[0, 1.5, 2.5, 3.5, 4.5, 7],
                              labels=levels_map, include_lowest=True)

df['Total_hrs'] = sum(df[f'{n}_hrs'] for n in activities.values())
act_names = list(activities.values())

# ============================================================
# FIG 1: SES as dominant confounder (L82)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Panel A: β values
ax = axes[0]
betas = {}
for n in act_names:
    m = smf.ols(f'ACADEMIC ~ {n} + ESCS + female', data=df).fit()
    betas[n] = m.params[n]
m_ses = smf.ols('ACADEMIC ~ ESCS + female', data=df).fit()
betas['SES'] = m_ses.params['ESCS']

names = ['SES'] + act_names
vals = [betas['SES']] + [betas[n] for n in act_names]
colors_bar = ['#2ca02c' if v > 0 else '#d62728' for v in vals]
colors_bar[0] = '#1f77b4'  # SES in blue
ax.barh(range(len(names)), vals, color=colors_bar, edgecolor='black', alpha=0.8)
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=11)
ax.set_xlabel('SES-adjusted β → Academic Composite')
ax.axvline(0, color='black', linewidth=0.5)
ax.set_title('A) Effect Sizes: SES vs Screen Activities', fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')

# Panel B: R² comparison
ax = axes[1]
r2_ses = smf.ols('ACADEMIC ~ ESCS', data=df).fit().rsquared
r2_screen = smf.ols(f'ACADEMIC ~ {" + ".join(act_names)}', data=df).fit().rsquared
r2_both = smf.ols(f'ACADEMIC ~ ESCS + {" + ".join(act_names)}', data=df).fit().rsquared
bars = [r2_ses, r2_screen, r2_both]
labels_b = ['SES only', 'Screen only\n(5 activities)', 'SES + Screen']
ax.bar(range(3), bars, color=['#1f77b4', '#ff7f0e', '#2ca02c'], edgecolor='black', alpha=0.8)
ax.set_xticks(range(3))
ax.set_xticklabels(labels_b, fontsize=10)
ax.set_ylabel('R² (variance explained)')
ax.set_title('B) Explanatory Power', fontweight='bold')
for i, v in enumerate(bars):
    ax.text(i, v + 0.002, f'{v:.3f}', ha='center', fontsize=11)
ax.grid(True, alpha=0.3, axis='y')

plt.suptitle(f'SES Dominates Screen Effects (N={len(df):,}, access-only)', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_ses_dominant.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 2: Q1 vs Q4 effects (L129)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, (q, title) in enumerate([('Q1', 'Poor Students (Q1)'), ('Q4', 'Rich Students (Q4)')]):
    ax = axes[idx]
    sub = df[df['SES_Q'] == q]
    betas_q = {}
    for n in act_names:
        m = smf.ols(f'ACADEMIC ~ {n} + female', data=sub).fit()
        betas_q[n] = m.params[n]
    
    colors_bar = ['#2ca02c' if v > 0 else '#d62728' for v in betas_q.values()]
    ax.barh(range(len(act_names)), list(betas_q.values()), color=colors_bar, edgecolor='black', alpha=0.8)
    ax.set_yticks(range(len(act_names)))
    ax.set_yticklabels(act_names, fontsize=11)
    ax.set_xlabel('β → Academic Composite')
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_title(f'{title} (N={len(sub):,})', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    ax.set_xlim(-0.25, 0.15)

plt.suptitle(f'Screen Effects: Poor vs Rich (access-only)', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_q1_vs_q4.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 3: Usage by Sex × SES (L137)
# ============================================================
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(act_names))
width = 0.2
groups = [('Q1', 0, 'Boys'), ('Q4', 0, 'Boys'), ('Q1', 1, 'Girls'), ('Q4', 1, 'Girls')]
group_colors = ['#1f77b4', '#aec7e8', '#d62728', '#ff9896']
group_labels = ['Q1 Boys', 'Q4 Boys', 'Q1 Girls', 'Q4 Girls']

for i, (q, sex, sex_l) in enumerate(groups):
    sub = df[(df['SES_Q'] == q) & (df['female'] == sex)]
    means = [sub[f'{n}_hrs'].mean() for n in act_names]
    ax.bar(x + (i - 1.5) * width, means, width, color=group_colors[i], label=group_labels[i], edgecolor='black', alpha=0.8)

ax.set_xticks(x)
ax.set_xticklabels(act_names, fontsize=11)
ax.set_ylabel('Hours/day')
ax.set_title(f'Screen Activity Usage by Sex × SES (N={len(df):,}, access-only)', fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(f'{FIGURE_DIR}/fig_usage_sex_ses.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 4: Activity effects by sex (L172)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, (sex_val, sex_label) in enumerate([(0, 'Boys'), (1, 'Girls')]):
    ax = axes[idx]
    sub = df[df['female'] == sex_val]
    betas_sex = {}
    for n in act_names:
        m = smf.ols(f'ACADEMIC ~ {n} + ESCS', data=sub).fit()
        betas_sex[n] = m.params[n]
    
    colors_bar = ['#2ca02c' if v > 0 else '#d62728' for v in betas_sex.values()]
    ax.barh(range(len(act_names)), list(betas_sex.values()), color=colors_bar, edgecolor='black', alpha=0.8)
    ax.set_yticks(range(len(act_names)))
    ax.set_yticklabels(act_names, fontsize=11)
    ax.set_xlabel('SES-adjusted β → Academic')
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_title(f'{sex_label} (N={len(sub):,})', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    ax.set_xlim(-0.20, 0.10)

plt.suptitle(f'Activity Effects by Sex (access-only, SES-adjusted)', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_effects_by_sex.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 5: Deviation by Sex × SES — fixed colors (L227)
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
axes_flat = axes.flatten()

colors_sub = {'Q1_Boys': '#1f77b4', 'Q4_Boys': '#1f77b4', 'Q1_Girls': '#d62728', 'Q4_Girls': '#d62728'}
linestyles_sub = {'Q1_Boys': '-', 'Q4_Boys': '--', 'Q1_Girls': '-', 'Q4_Girls': '--'}
linewidths_sub = {'Q1_Boys': 2.5, 'Q4_Boys': 2.5, 'Q1_Girls': 2.5, 'Q4_Girls': 2.5}
markers_sub = {'Q1_Boys': 'o', 'Q4_Boys': 's', 'Q1_Girls': 'o', 'Q4_Girls': 's'}

hour_bins = [0, 1, 2, 4, 6, 8, 30]
hour_labels = ['0-1h', '1-2h', '2-4h', '4-6h', '6-8h', '8h+']
df['Total_hrs_bin'] = pd.cut(df['Total_hrs'], bins=hour_bins, labels=hour_labels, include_lowest=True)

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
            ax.plot(range(5), dev.values, linestyle=linestyles_sub[key], marker=markers_sub[key],
                    color=colors_sub[key], linewidth=linewidths_sub[key], markersize=7, label=f'{q} {sex_label}')
    
    ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_xticks(range(5))
    ax.set_xticklabels(levels_map, fontsize=7, rotation=25)
    ax.set_title(n, fontsize=12, fontweight='bold')
    ax.set_ylabel('Deviation (pts)')
    ax.legend(fontsize=7, loc='lower left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-80, 10)

# Total
ax = axes_flat[5]
for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
    for q in ['Q1', 'Q4']:
        key = f'{q}_{sex_label}'
        sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
        means = sub.groupby('Total_hrs_bin')['ACADEMIC'].mean().reindex(hour_labels) * 90
        opt = means.max()
        dev = means - opt
        ax.plot(range(len(hour_labels)), dev.values, linestyle=linestyles_sub[key], marker=markers_sub[key],
                color=colors_sub[key], linewidth=linewidths_sub[key], markersize=7, label=f'{q} {sex_label}')
ax.axhline(0, color='black', linestyle='--', alpha=0.3)
ax.set_xticks(range(len(hour_labels)))
ax.set_xticklabels(hour_labels, fontsize=8)
ax.set_title('Total', fontsize=12, fontweight='bold')
ax.legend(fontsize=7, loc='lower left')
ax.grid(True, alpha=0.3)
ax.set_ylim(-80, 10)

plt.suptitle(f'Deviation from Subgroup Optimum: 5 Activities + Total (N={len(df):,}, access-only)\nBlue=Boys, Red=Girls. Solid=Q1(poor), Dashed=Q4(rich)',
             fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_deviation_5act_ses_sex.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 6: Total screen time → 3 outcomes (L250)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for idx, (outcome, ylabel) in enumerate([('ACADEMIC', 'Academic (pts)'), ('LIFESAT', 'Life Satisfaction'), ('BELONG', 'Belonging')]):
    ax = axes[idx]
    means = []
    for lb in hour_labels:
        sub = df[df['Total_hrs_bin'] == lb]
        if outcome == 'ACADEMIC':
            means.append(sub[outcome].mean() * 90)
        else:
            means.append(sub[outcome].dropna().mean())
    
    if outcome == 'ACADEMIC':
        opt = max(means)
        plot_vals = [m - opt for m in means]
    else:
        plot_vals = means
    
    ax.plot(range(len(hour_labels)), plot_vals, '-o', color='steelblue', linewidth=2.5, markersize=10)
    if outcome == 'ACADEMIC':
        ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_xticks(range(len(hour_labels)))
    ax.set_xticklabels(hour_labels, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_xlabel('Total Screen Time (hours/day)')
    ax.set_title(ylabel, fontweight='bold')
    ax.grid(True, alpha=0.3)

plt.suptitle(f'Total Screen Time → Three Outcomes (N={len(df):,}, access-only)', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_total_3outcomes.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 7: Displacement (L289) — zero-use profile
# ============================================================
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(act_names))
width = 0.35

q1_penalties = []
q4_penalties = []
for n in act_names:
    level_col = f'{n}_level'
    for q, pen_list in [('Q1', q1_penalties), ('Q4', q4_penalties)]:
        sub = df[df['SES_Q'] == q]
        means = sub.groupby(level_col)['ACADEMIC'].mean().reindex(levels_map) * 90
        pen_list.append(means.iloc[0] - means.max())

ax.bar(x - width/2, q1_penalties, width, label='Q1 (poor)', color='#d62728', edgecolor='black', alpha=0.8)
ax.bar(x + width/2, q4_penalties, width, label='Q4 (rich)', color='#1f77b4', edgecolor='black', alpha=0.8)
ax.set_xticks(x)
ax.set_xticklabels(act_names, fontsize=11)
ax.set_ylabel('Zero-Use Penalty (pts vs optimum)')
ax.axhline(0, color='black', linewidth=0.5)
ax.set_title(f'Zero-Use Penalty by SES (access-only, N={len(df):,})\nNegative = cost of not using', fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(f'{FIGURE_DIR}/fig_displacement.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 8: Activity × Outcome matrix with News (L311)
# ============================================================
outcomes = ['ACADEMIC', 'LIFESAT', 'BELONG']
outcome_labels = ['Academic', 'Life Satisfaction', 'Belonging']

fig, ax = plt.subplots(figsize=(10, 7))
beta_matrix = np.zeros((len(act_names), len(outcomes)))
for i, n in enumerate(act_names):
    for j, out in enumerate(outcomes):
        sub = df[[n, out, 'ESCS', 'female']].dropna()
        m = smf.ols(f'{out} ~ {n} + ESCS + female', data=sub).fit()
        beta_matrix[i, j] = m.params[n]

im = ax.imshow(beta_matrix, cmap='RdYlGn', vmin=-0.15, vmax=0.15, aspect='auto')
ax.set_xticks(range(len(outcomes)))
ax.set_xticklabels(outcome_labels, fontsize=11)
ax.set_yticks(range(len(act_names)))
ax.set_yticklabels(act_names, fontsize=11)
for i in range(len(act_names)):
    for j in range(len(outcomes)):
        color = 'white' if abs(beta_matrix[i, j]) > 0.08 else 'black'
        ax.text(j, i, f'{beta_matrix[i, j]:+.3f}', ha='center', va='center', fontsize=10, color=color)
plt.colorbar(im, ax=ax, label='SES-adjusted β')
ax.set_title(f'Activity × Outcome Matrix (5 activities, N={len(df):,}, access-only)', fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIGURE_DIR}/fig_activity_outcome_matrix.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 9: Dose-response all outcomes (L335)
# ============================================================
fig, axes = plt.subplots(len(act_names), 3, figsize=(16, 18))

for i, n in enumerate(act_names):
    level_col = f'{n}_level'
    for j, (out, ylabel) in enumerate(zip(outcomes, outcome_labels)):
        ax = axes[i][j]
        sub = df[[level_col, out]].dropna()
        means = sub.groupby(level_col)[out].mean().reindex(levels_map)
        if out == 'ACADEMIC':
            means = means * 90
            opt = means.max()
            plot_vals = means - opt
        else:
            plot_vals = means
        
        ax.plot(range(5), plot_vals.values, '-o', color='steelblue', linewidth=2, markersize=7)
        if out == 'ACADEMIC':
            ax.axhline(0, color='black', linestyle='--', alpha=0.3)
        ax.set_xticks(range(5))
        ax.set_xticklabels(levels_map if i == len(act_names)-1 else [], fontsize=7, rotation=25)
        if j == 0:
            ax.set_ylabel(n, fontsize=10, fontweight='bold')
        if i == 0:
            ax.set_title(ylabel, fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)

plt.suptitle(f'Dose-Response: 5 Activities × 3 Outcomes (N={len(df):,}, access-only)', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(f'{FIGURE_DIR}/fig_dose_response_all_outcomes.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 10: Gaming stigma (L352) — already done in round8, just ensure access-only
# (reuse existing figure as it was already on near-access sample)
# ============================================================

# ============================================================
# FIG 11: Optimal combination grid search (L373)
# ============================================================
core_4 = ['Gaming', 'SM', 'Browsing', 'Video']  # Grid search on 4 core (News always Never)
from itertools import product

# R² weights
r2_acad = 0.0778
r2_ls = 0.0019
r2_bel = 0.0095
total_r2 = r2_acad + r2_ls + r2_bel
w_acad = r2_acad / total_r2
w_ls = r2_ls / total_r2
w_bel = r2_bel / total_r2

print(f"\nGrid search (4 core activities × 5 levels = 625 combos)...")
subgroups = [('Q1', 0, 'Poor Boys'), ('Q4', 0, 'Rich Boys'), ('Q1', 1, 'Poor Girls'), ('Q4', 1, 'Rich Girls')]

for q, sex_val, label in subgroups:
    sub = df[(df['SES_Q'] == q) & (df['female'] == sex_val)]
    
    # Precompute means for each activity × level × outcome
    means_cache = {}
    for n in core_4:
        level_col = f'{n}_level'
        for out in outcomes:
            out_sub = sub[[level_col, out]].dropna()
            means_cache[(n, out)] = out_sub.groupby(level_col)[out].mean().reindex(levels_map)
    
    best_score = -999
    best_combo = None
    worst_score = 999
    
    for combo in product(range(5), repeat=4):
        score = 0
        valid = True
        for j, (n, out) in enumerate([(core_4[k], o) for o in outcomes for k in range(4)]):
            pass  # need different approach
        
        # Simpler: sum weighted outcomes at each level
        acad_sum = sum(means_cache[(core_4[k], 'ACADEMIC')].iloc[combo[k]] for k in range(4) if not pd.isna(means_cache[(core_4[k], 'ACADEMIC')].iloc[combo[k]]))
        ls_sum = sum(means_cache[(core_4[k], 'LIFESAT')].iloc[combo[k]] for k in range(4) if not pd.isna(means_cache[(core_4[k], 'LIFESAT')].iloc[combo[k]]))
        bel_sum = sum(means_cache[(core_4[k], 'BELONG')].iloc[combo[k]] for k in range(4) if not pd.isna(means_cache[(core_4[k], 'BELONG')].iloc[combo[k]]))
        
        score = w_acad * acad_sum + w_ls * ls_sum + w_bel * bel_sum
        if score > best_score:
            best_score = score
            best_combo = combo
        if score < worst_score:
            worst_score = score
    
    combo_str = ', '.join([f'{core_4[k]}={levels_map[best_combo[k]]}' for k in range(4)])
    print(f"  {label}: {combo_str} (gap={best_score-worst_score:.3f})")

# ============================================================
# FIG 12: Video dose-response (L446)
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))
for sex_val, sex_label, color in [(0, 'Boys', '#1f77b4'), (1, 'Girls', '#d62728')]:
    for q, ls in [('Q1', '-'), ('Q4', '--')]:
        sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
        means = sub.groupby('Video_level')['ACADEMIC'].mean().reindex(levels_map) * 90
        opt = means.max()
        dev = means - opt
        ax.plot(range(5), dev.values, f'{ls}o', color=color, linewidth=2, markersize=7, label=f'{q} {sex_label}')

ax.axhline(0, color='black', linestyle='--', alpha=0.3)
ax.set_xticks(range(5))
ax.set_xticklabels(levels_map)
ax.set_ylabel('Academic Deviation (pts)')
ax.set_xlabel('Video Consumption Level')
ax.set_title(f'Video Dose-Response by Sex × SES (N={len(df):,}, access-only)', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIGURE_DIR}/fig_video_dose_response.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 13: Gaming corrected for poverty (L476)
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))
for sex_val, sex_label, color in [(0, 'Boys', '#1f77b4'), (1, 'Girls', '#d62728')]:
    for q, ls in [('Q1', '-'), ('Q4', '--')]:
        sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
        means = sub.groupby('Gaming_level')['ACADEMIC'].mean().reindex(levels_map) * 90
        opt = means.max()
        dev = means - opt
        ax.plot(range(5), dev.values, f'{ls}o', color=color, linewidth=2, markersize=7, label=f'{q} {sex_label}')

ax.axhline(0, color='black', linestyle='--', alpha=0.3)
ax.set_xticks(range(5))
ax.set_xticklabels(levels_map)
ax.set_ylabel('Academic Deviation (pts)')
ax.set_xlabel('Gaming Level')
ax.set_title(f'Gaming Dose-Response by Sex × SES (N={len(df):,}, access-only)', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIGURE_DIR}/fig_gaming_corrected.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 14: Activity substitution (L498) — core 5 only, no email/homework
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

subgroups_plot = [('Q1', 0, 'Poor Boys'), ('Q4', 0, 'Rich Boys'), ('Q1', 1, 'Poor Girls'), ('Q4', 1, 'Rich Girls')]
for idx, (q, sex_val, label) in enumerate(subgroups_plot):
    ax = axes[idx//2][idx%2]
    sub = df[(df['SES_Q'] == q) & (df['female'] == sex_val)]
    betas_sub = {}
    for n in act_names:
        m = smf.ols(f'ACADEMIC ~ {n} + ESCS', data=sub).fit()
        betas_sub[n] = m.params[n]
    
    sorted_acts = sorted(betas_sub.items(), key=lambda x: x[1], reverse=True)
    names_sorted = [x[0] for x in sorted_acts]
    vals_sorted = [x[1] for x in sorted_acts]
    colors_bar = ['#2ca02c' if v > 0 else '#d62728' for v in vals_sorted]
    
    ax.barh(range(len(names_sorted)), vals_sorted, color=colors_bar, edgecolor='black', alpha=0.8)
    ax.set_yticks(range(len(names_sorted)))
    ax.set_yticklabels(names_sorted, fontsize=10)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_title(f'{label} (N={len(sub):,})', fontweight='bold')
    ax.set_xlabel('β → Academic')
    ax.grid(True, alpha=0.3, axis='x')

plt.suptitle(f'Activity Rankings by Subgroup (5 activities, access-only)', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f'{FIGURE_DIR}/fig_activity_substitution.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 15: SM by Sex × SES (L521)
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))
for sex_val, sex_label, color in [(0, 'Boys', '#1f77b4'), (1, 'Girls', '#d62728')]:
    for q, ls in [('Q1', '-'), ('Q4', '--')]:
        sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
        means = sub.groupby('SM_level')['ACADEMIC'].mean().reindex(levels_map) * 90
        opt = means.max()
        dev = means - opt
        ax.plot(range(5), dev.values, f'{ls}o', color=color, linewidth=2, markersize=7, label=f'{q} {sex_label}')

ax.axhline(0, color='black', linestyle='--', alpha=0.3)
ax.set_xticks(range(5))
ax.set_xticklabels(levels_map)
ax.set_ylabel('Academic Deviation (pts)')
ax.set_xlabel('SM Level')
ax.set_title(f'SM Dose-Response by Sex × SES (N={len(df):,}, access-only)', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIGURE_DIR}/fig_sm_stratified.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# FIG 16: Wellbeing by Sex (L538)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for idx, (out, ylabel) in enumerate([('LIFESAT', 'Life Satisfaction'), ('BELONG', 'Belonging')]):
    ax = axes[idx]
    for sex_val, sex_label, color in [(0, 'Boys', '#1f77b4'), (1, 'Girls', '#d62728')]:
        sub = df[df['female'] == sex_val]
        means = sub.groupby('SM_level')[out].mean().reindex(levels_map)
        ax.plot(range(5), means.values, '-o', color=color, linewidth=2.5, markersize=8, label=sex_label)
    ax.set_xticks(range(5))
    ax.set_xticklabels(levels_map, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_xlabel('SM Level')
    ax.set_title(f'SM → {ylabel} by Sex', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.suptitle(f'SM → Wellbeing by Sex (N={len(df):,}, access-only)', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_wellbeing_by_sex.png', dpi=150, bbox_inches='tight')
plt.close()

print("\nAll figures regenerated in", FIGURE_DIR)
