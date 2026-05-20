#!/usr/bin/env python3
"""
Round 9e: 
1. Sex×SES stratified dose-response (4 panels: Q1 Boys, Q4 Boys, Q1 Girls, Q4 Girls)
2. News deep-dive analysis
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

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

scale_to_hours = {1: 0, 2: 0.25, 3: 0.75, 4: 1.5, 5: 3.0, 6: 5.0, 7: 7.0}
for c, n in activities.items():
    df[f'{n}_hrs'] = df[c].map(scale_to_hours)

act_names = list(activities.values())
outcomes = ['ACADEMIC', 'LIFESAT', 'BELONG']
outcome_labels = ['Academic', 'LifeSat', 'Belonging']

# ============================================================
# 1. Sex×SES dose-response: 4 subgroups × 4 activities × 3 outcomes
# ============================================================
core_4 = ['Gaming', 'SM', 'Browsing', 'Video']
subgroups = [
    ('Q1', 0, 'Poor Boys'),
    ('Q4', 0, 'Rich Boys'),
    ('Q1', 1, 'Poor Girls'),
    ('Q4', 1, 'Rich Girls'),
]

fig, axes = plt.subplots(4, 3, figsize=(16, 18))
colors = {'Gaming': '#2ca02c', 'SM': '#d62728', 'Browsing': '#1f77b4', 'Video': '#9467bd'}

for row, (q, sex_val, title) in enumerate(subgroups):
    sub = df[(df['SES_Q'] == q) & (df['female'] == sex_val)]
    for col, (out, ylabel) in enumerate(zip(outcomes, outcome_labels)):
        ax = axes[row][col]
        for n in core_4:
            level_col = f'{n}_level'
            means = sub.groupby(level_col)[out].mean().reindex(levels_map)
            if out == 'ACADEMIC':
                means = means * 90
                opt = means.max()
                plot_vals = means - opt
            else:
                plot_vals = means
            ax.plot(range(5), plot_vals.values, '-o', color=colors[n], linewidth=2, 
                    markersize=5, label=n if row == 0 and col == 0 else '')
        
        if out == 'ACADEMIC':
            ax.axhline(0, color='black', linestyle='--', alpha=0.3)
        ax.set_xticks(range(5))
        ax.set_xticklabels(levels_map if row == 3 else [], fontsize=7, rotation=25)
        if col == 0:
            ax.set_ylabel(title, fontsize=10, fontweight='bold')
        if row == 0:
            ax.set_title(ylabel, fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)

axes[0][0].legend(fontsize=8, loc='lower left')
plt.suptitle(f'Dose-Response by Sex × SES: 4 Activities × 3 Outcomes (N={len(df):,})', 
             fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(f'{FIGURE_DIR}/fig_dose_response_sex_ses.png', dpi=150, bbox_inches='tight')
plt.close()
print("Created: fig_dose_response_sex_ses.png")

# ============================================================
# 2. NEWS DEEP DIVE
# ============================================================
print("\n" + "="*80)
print("NEWS DEEP DIVE")
print("="*80)

# Basic stats
print(f"\nNews usage distribution:")
print(df['News'].value_counts().sort_index())
print(f"\nNews mean usage: {df['News'].mean():.2f} (scale 1-7)")
print(f"Proportion never/low (<=2): {(df['News'] <= 2).mean()*100:.1f}%")
print(f"Proportion heavy (>=5): {(df['News'] >= 5).mean()*100:.1f}%")

# News vs other activities correlation
print("\nCorrelations with News:")
for n in ['Gaming', 'SM', 'Browsing', 'Video']:
    r = df['News'].corr(df[n])
    print(f"  News × {n}: r={r:.3f}")

# News beta by subgroup
print("\nNews β (SES-adjusted) by Sex×SES:")
for q, sex_val, label in subgroups:
    sub = df[(df['SES_Q'] == q) & (df['female'] == sex_val)]
    m = smf.ols('ACADEMIC ~ News + ESCS', data=sub).fit()
    print(f"  {label}: β={m.params['News']:+.4f}, p={m.pvalues['News']:.4f}")

# News dose-response by subgroup
print("\nNews dose-response (deviation from optimum, pts):")
for q, sex_val, label in subgroups:
    sub = df[(df['SES_Q'] == q) & (df['female'] == sex_val)]
    means = sub.groupby('News_level')['ACADEMIC'].mean().reindex(levels_map) * 90
    opt = means.max()
    dev = means - opt
    print(f"  {label}: {[f'{v:+.0f}' for v in dev.values]} (optimum={means.idxmax()})")

# News effect on all 3 outcomes
print("\nNews β on all outcomes:")
for out in outcomes:
    m = smf.ols(f'{out} ~ News + ESCS + female', data=df).fit()
    print(f"  News → {out}: β={m.params['News']:+.4f}")

# Who are heavy news users?
print("\nHeavy News users (level 5+) profile:")
heavy = df[df['News'] >= 5]
light = df[df['News'] <= 2]
print(f"  N heavy: {len(heavy)}, N light: {len(light)}")
print(f"  Heavy SES: {heavy['ESCS'].mean():.2f} vs Light SES: {light['ESCS'].mean():.2f}")
print(f"  Heavy female%: {heavy['female'].mean()*100:.0f}% vs Light: {light['female'].mean()*100:.0f}%")
print(f"  Heavy Academic: {heavy['ACADEMIC'].mean()*90:.0f} vs Light: {light['ACADEMIC'].mean()*90:.0f}")
for n in ['Gaming', 'SM', 'Browsing', 'Video']:
    print(f"  Heavy {n}: {heavy[n].mean():.2f} vs Light: {light[n].mean():.2f}")

# Is News just a proxy for total screen time?
print("\nIs News effect independent of other activities?")
m_full = smf.ols('ACADEMIC ~ Gaming + SM + Browsing + Video + News + ESCS + female', data=df).fit()
print(f"  News β (controlling all activities): {m_full.params['News']:+.4f}, p={m_full.pvalues['News']:.4f}")

# News interaction with SES
print("\nNews × SES interaction:")
df['News_x_ESCS'] = df['News'] * df['ESCS']
m_int = smf.ols('ACADEMIC ~ News + ESCS + News_x_ESCS + female', data=df).fit()
print(f"  News×SES: β={m_int.params['News_x_ESCS']:+.4f}, p={m_int.pvalues['News_x_ESCS']:.4f}")

# News vs Belonging and LifeSat
print("\nNews → Belonging/LifeSat:")
m_b = smf.ols('BELONG ~ News + ESCS + female', data=df).fit()
m_l = smf.ols('LIFESAT ~ News + ESCS + female', data=df).fit()
print(f"  News → Belonging: β={m_b.params['News']:+.4f}")
print(f"  News → LifeSat: β={m_l.params['News']:+.4f}")

# News figure: dose-response by subgroup
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for col, (out, ylabel) in enumerate(zip(outcomes, outcome_labels)):
    ax = axes[col]
    for (q, sex_val, label), (ls, mk, color) in zip(subgroups, 
        [('-', 'o', '#1f77b4'), ('--', 's', '#1f77b4'), ('-', 'o', '#d62728'), ('--', 's', '#d62728')]):
        sub = df[(df['SES_Q'] == q) & (df['female'] == sex_val)]
        means = sub.groupby('News_level')[out].mean().reindex(levels_map)
        if out == 'ACADEMIC':
            means = means * 90
            opt = means.max()
            plot_vals = means - opt
        else:
            plot_vals = means
        lw = 2.5 if ls == '-' else 2.0
        ax.plot(range(5), plot_vals.values, linestyle=ls, marker=mk, color=color,
                linewidth=lw, markersize=7, label=label)
    
    if out == 'ACADEMIC':
        ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_xticks(range(5))
    ax.set_xticklabels(levels_map, fontsize=8, rotation=20)
    ax.set_title(ylabel, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle(f'News Dose-Response by Sex × SES (N={len(df):,})\nSolid=Q1(poor), Dashed=Q4(rich), Blue=Boys, Red=Girls',
             fontsize=12, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.90])
plt.savefig(f'{FIGURE_DIR}/fig_news_dose_response.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nCreated: fig_news_dose_response.png")

# News user profile figure
fig, ax = plt.subplots(figsize=(10, 6))
news_levels = df.groupby('News_level').agg({
    'Gaming': 'mean', 'SM': 'mean', 'Browsing': 'mean', 'Video': 'mean',
    'ESCS': 'mean', 'ACADEMIC': lambda x: x.mean() * 90
}).reindex(levels_map)

ax2 = ax.twinx()
for n, color in colors.items():
    ax.plot(range(5), news_levels[n].values, '-o', color=color, linewidth=2, markersize=7, label=n)
ax2.plot(range(5), news_levels['ACADEMIC'].values, '-^', color='black', linewidth=2.5, 
         markersize=9, label='Academic Score')

ax.set_xticks(range(5))
ax.set_xticklabels(levels_map)
ax.set_xlabel('News Consumption Level')
ax.set_ylabel('Mean usage of other activities (1-7 scale)')
ax2.set_ylabel('Academic Score (deviation pts)')
ax.legend(loc='upper left', fontsize=9)
ax2.legend(loc='upper right', fontsize=9)
ax.set_title('News Users: Who Are They?\nHeavy news users consume everything at high levels', fontweight='bold')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{FIGURE_DIR}/fig_news_profile.png', dpi=150, bbox_inches='tight')
plt.close()
print("Created: fig_news_profile.png")

print("\nDone.")
