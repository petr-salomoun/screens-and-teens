#!/usr/bin/env python3
"""
Round 9d: Fix remaining figure issues + fact-check numbers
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
scale_to_hours = {1: 0, 2: 0.25, 3: 0.75, 4: 1.5, 5: 3.0, 6: 5.0, 7: 7.0}
for c, n in activities.items():
    df[f'{n}_hrs'] = df[c].map(scale_to_hours)

levels_map = ['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+']
for c, n in activities.items():
    df[f'{n}_level'] = pd.cut(df[c], bins=[0, 1.5, 2.5, 3.5, 4.5, 7],
                              labels=levels_map, include_lowest=True)

act_names = list(activities.values())

# ============================================================
# FIX L450: Video figure with distinguishable Q1/Q4
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))
styles = {
    ('Q1', 0): ('solid', 'o', '#1f77b4', 'Q1 Boys'),
    ('Q4', 0): ('dashed', 's', '#1f77b4', 'Q4 Boys'),
    ('Q1', 1): ('solid', 'o', '#d62728', 'Q1 Girls'),
    ('Q4', 1): ('dashed', 's', '#d62728', 'Q4 Girls'),
}
for (q, sex_val), (ls, mk, color, label) in styles.items():
    sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
    means = sub.groupby('Video_level')['ACADEMIC'].mean().reindex(levels_map) * 90
    opt = means.max()
    dev = means - opt
    lw = 2.5 if ls == 'solid' else 2.0
    ax.plot(range(5), dev.values, linestyle=ls, marker=mk, color=color,
            linewidth=lw, markersize=8, label=label)

ax.axhline(0, color='black', linestyle='--', alpha=0.3)
ax.set_xticks(range(5))
ax.set_xticklabels(levels_map)
ax.set_ylabel('Academic Deviation (pts)')
ax.set_xlabel('Video Consumption Level')
ax.set_title(f'Video Dose-Response by Sex × SES (N={len(df):,}, access-only)\nSolid=Q1(poor), Dashed=Q4(rich)', fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIGURE_DIR}/fig_video_dose_response.png', dpi=150, bbox_inches='tight')
plt.close()

# Same fix for gaming
fig, ax = plt.subplots(figsize=(10, 6))
for (q, sex_val), (ls, mk, color, label) in styles.items():
    sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
    means = sub.groupby('Gaming_level')['ACADEMIC'].mean().reindex(levels_map) * 90
    opt = means.max()
    dev = means - opt
    lw = 2.5 if ls == 'solid' else 2.0
    ax.plot(range(5), dev.values, linestyle=ls, marker=mk, color=color,
            linewidth=lw, markersize=8, label=label)

ax.axhline(0, color='black', linestyle='--', alpha=0.3)
ax.set_xticks(range(5))
ax.set_xticklabels(levels_map)
ax.set_ylabel('Academic Deviation (pts)')
ax.set_xlabel('Gaming Level')
ax.set_title(f'Gaming Dose-Response by Sex × SES (N={len(df):,}, access-only)\nSolid=Q1(poor), Dashed=Q4(rich)', fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIGURE_DIR}/fig_gaming_corrected.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# L311/334: Activity×Outcome matrix stratified by SES
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
outcomes = ['ACADEMIC', 'LIFESAT', 'BELONG']
outcome_labels = ['Academic', 'LifeSat', 'Belonging']

for idx, (q, title) in enumerate([('Q1', 'Poor (Q1)'), ('Q4', 'Rich (Q4)')]):
    ax = axes[idx]
    sub = df[df['SES_Q'] == q]
    beta_matrix = np.zeros((len(act_names), len(outcomes)))
    for i, n in enumerate(act_names):
        for j, out in enumerate(outcomes):
            sub2 = sub[[n, out, 'female']].dropna()
            if len(sub2) > 50:
                m = smf.ols(f'{out} ~ {n} + female', data=sub2).fit()
                beta_matrix[i, j] = m.params[n]
    
    im = ax.imshow(beta_matrix, cmap='RdYlGn', vmin=-0.15, vmax=0.15, aspect='auto')
    ax.set_xticks(range(len(outcomes)))
    ax.set_xticklabels(outcome_labels, fontsize=11)
    ax.set_yticks(range(len(act_names)))
    ax.set_yticklabels(act_names, fontsize=11)
    for i in range(len(act_names)):
        for j in range(len(outcomes)):
            color = 'white' if abs(beta_matrix[i, j]) > 0.08 else 'black'
            ax.text(j, i, f'{beta_matrix[i, j]:+.3f}', ha='center', va='center', fontsize=9, color=color)
    ax.set_title(f'{title}', fontweight='bold', fontsize=12)

plt.colorbar(im, ax=axes, label='β (sex-adjusted)', shrink=0.8)
plt.suptitle(f'Activity × Outcome Matrix by SES (N={len(df):,}, access-only)', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 0.92, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_activity_outcome_stratified.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# L334: Dose-response all outcomes STRATIFIED (Q1 vs Q4)
# ============================================================
core_4 = ['Gaming', 'SM', 'Browsing', 'Video']
fig, axes = plt.subplots(len(core_4), 3, figsize=(16, 16))

for i, n in enumerate(core_4):
    level_col = f'{n}_level'
    for j, (out, ylabel) in enumerate(zip(outcomes, outcome_labels)):
        ax = axes[i][j]
        for q, color, ls in [('Q1', '#d62728', '-'), ('Q4', '#1f77b4', '--')]:
            sub = df[df['SES_Q'] == q]
            sub2 = sub[[level_col, out]].dropna()
            means = sub2.groupby(level_col)[out].mean().reindex(levels_map)
            if out == 'ACADEMIC':
                means = means * 90
                opt = means.max()
                plot_vals = means - opt
            else:
                plot_vals = means
            ax.plot(range(5), plot_vals.values, f'{ls}o', color=color, linewidth=2, markersize=6, label=q)
        
        if out == 'ACADEMIC':
            ax.axhline(0, color='black', linestyle='--', alpha=0.3)
        ax.set_xticks(range(5))
        ax.set_xticklabels(levels_map if i == len(core_4)-1 else [], fontsize=7, rotation=25)
        if j == 0:
            ax.set_ylabel(n, fontsize=10, fontweight='bold')
        if i == 0:
            ax.set_title(ylabel, fontsize=10, fontweight='bold')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

plt.suptitle(f'Dose-Response by SES: 4 Activities × 3 Outcomes (Red=Q1/poor, Blue=Q4/rich)', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(f'{FIGURE_DIR}/fig_dose_response_stratified.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# L373: Academic vs Belonging optimum shift figure
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, (out, ylabel, scale) in enumerate([('ACADEMIC', 'Academic', 90), ('BELONG', 'Belonging', 1)]):
    ax = axes[idx]
    for n in core_4:
        level_col = f'{n}_level'
        sub = df[[level_col, out]].dropna()
        means = sub.groupby(level_col)[out].mean().reindex(levels_map)
        if scale != 1:
            means = means * scale
        opt = means.max()
        dev = means - opt
        ax.plot(range(5), dev.values, '-o', linewidth=2, markersize=7, label=n)
    
    ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_xticks(range(5))
    ax.set_xticklabels(levels_map, fontsize=8, rotation=20)
    ax.set_ylabel(f'{ylabel} Deviation')
    ax.set_title(f'Optimum for {ylabel}', fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plt.suptitle('Academic vs Belonging Optimum: Where They Diverge', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_academic_vs_belonging_optimum.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# L423: Simpler mixing effect visualization
# ============================================================
fig, ax = plt.subplots(figsize=(12, 6))

# Show concrete example: Gaming effect at different SM levels
sm_levels = ['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+']
gaming_at_sm = {}
for sm_lev in sm_levels:
    sub = df[df['SM_level'] == sm_lev]
    if len(sub) < 100:
        continue
    means = sub.groupby('Gaming_level')['ACADEMIC'].mean().reindex(levels_map) * 90
    gaming_at_sm[sm_lev] = means

colors_sm = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(gaming_at_sm)))
for i, (sm_lev, means) in enumerate(gaming_at_sm.items()):
    opt = means.max()
    dev = means - opt
    ax.plot(range(5), dev.values, '-o', color=colors_sm[i], linewidth=2, markersize=7,
            label=f'SM={sm_lev}')

ax.axhline(0, color='black', linestyle='--', alpha=0.3)
ax.set_xticks(range(5))
ax.set_xticklabels(levels_map)
ax.set_xlabel('Gaming Level')
ax.set_ylabel('Academic Deviation from Gaming Optimum (pts)')
ax.set_title("The Mixing Effect: Gaming's benefit shrinks as SM increases\nGreen lines=low SM (gaming helps), Red lines=high SM (gaming doesn't help)",
             fontweight='bold')
ax.legend(title='SM Level', fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIGURE_DIR}/fig_mixing_effect_simple.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# FACT-CHECK: Print all key numbers for the access-only sample
# ============================================================
print("\n" + "="*80)
print("FACT-CHECK: Key numbers for access-only sample")
print("="*80)

# Gaming
print("\n  GAMING:")
for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
    for q in ['Q1', 'Q4']:
        sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
        means = sub.groupby('Gaming_level')['ACADEMIC'].mean().reindex(levels_map) * 90
        opt = means.max()
        zero_pen = means.iloc[0] - opt
        heavy_pen = means.iloc[-1] - opt
        opt_level = means.idxmax()
        print(f"    {sex_label} {q}: optimum={opt_level}, zero-penalty={zero_pen:+.0f}, heavy-penalty={heavy_pen:+.0f}")

# Video
print("\n  VIDEO:")
for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
    for q in ['Q1', 'Q4']:
        sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
        means = sub.groupby('Video_level')['ACADEMIC'].mean().reindex(levels_map) * 90
        opt = means.max()
        heavy_pen = means.iloc[-1] - opt
        opt_level = means.idxmax()
        print(f"    {sex_label} {q}: optimum={opt_level}, heavy-penalty={heavy_pen:+.0f}")

# SM
print("\n  SM:")
for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
    for q in ['Q1', 'Q4']:
        sub = df[(df['female'] == sex_val) & (df['SES_Q'] == q)]
        means = sub.groupby('SM_level')['ACADEMIC'].mean().reindex(levels_map) * 90
        opt = means.max()
        zero_pen = means.iloc[0] - opt
        heavy_pen = means.iloc[-1] - opt
        print(f"    {sex_label} {q}: optimum={means.idxmax()}, zero-penalty={zero_pen:+.0f}, heavy-penalty={heavy_pen:+.0f}")

# Betas
print("\n  SES-ADJUSTED BETAS:")
for n in act_names:
    m = smf.ols(f'ACADEMIC ~ {n} + ESCS + female', data=df).fit()
    print(f"    {n}: β={m.params[n]:+.4f}")

m_ses = smf.ols('ACADEMIC ~ ESCS + female', data=df).fit()
print(f"    SES: β={m_ses.params['ESCS']:+.4f}")

# Video vs SM ratio
m_v = smf.ols('ACADEMIC ~ Video + ESCS + female', data=df).fit()
m_s = smf.ols('ACADEMIC ~ SM + ESCS + female', data=df).fit()
print(f"\n  Video/SM ratio: {abs(m_v.params['Video'])/abs(m_s.params['SM']):.1f}x")

print("\nDone.")
