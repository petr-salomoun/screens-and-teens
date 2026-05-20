#!/usr/bin/env python3
"""
Round 8c: Hypothesis testing for remaining TODOs
=================================================
1. L233: Total screen time — fix scale (not hours, it's sum of 1-7 scale values)
2. L317: Girls gaming stigma — belonging/satisfaction drop drives them to SM/video
3. L327: LifeSat R² weight — is 3% plausible?
4. L175: Reverse causation for email/news
5. L362/378: Interaction matrix clarification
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

pisa_clean = pisa[['PV1MATH', 'PV1READ', 'PV1SCIE', 'LIFESAT', 'BELONG',
                   'ESCS', 'female', 'CNT'] + act_cols].dropna()
for col in ['PV1MATH', 'PV1READ', 'PV1SCIE']:
    pisa_clean[f'{col}_z'] = (pisa_clean[col] - pisa_clean[col].mean()) / pisa_clean[col].std()
pisa_clean['ACADEMIC'] = (pisa_clean['PV1MATH_z'] + pisa_clean['PV1READ_z'] + pisa_clean['PV1SCIE_z']) / 3

for c, n in activities.items():
    pisa_clean[n] = pisa_clean[c]

# PISA scale: 1=Never, 2=<30m, 3=30-60m, 4=1-2h, 5=2-4h, 6=4-6h, 7=6+h
scale_to_hours = {1: 0, 2: 0.25, 3: 0.75, 4: 1.5, 5: 3.0, 6: 5.0, 7: 7.0}

# Convert to approximate hours
for c, n in activities.items():
    pisa_clean[f'{n}_hrs'] = pisa_clean[c].map(scale_to_hours)

pisa_clean['Total_hrs'] = sum(pisa_clean[f'{n}_hrs'] for n in activities.values())

# SES quartiles
pisa_clean['SES_Q'] = pd.qcut(pisa_clean['ESCS'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])

print(f"N = {len(pisa_clean):,}")

# ============================================================
# 1. TOTAL SCREEN TIME IN HOURS
# ============================================================
print("\n" + "="*70)
print("1. TOTAL SCREEN TIME IN HOURS (not scale values)")
print("="*70)

print(f"\n  Total screen time distribution (hours/day):")
print(f"    Mean: {pisa_clean['Total_hrs'].mean():.1f}h")
print(f"    Median: {pisa_clean['Total_hrs'].median():.1f}h")
for pct in [10, 25, 50, 75, 90]:
    print(f"    P{pct}: {pisa_clean['Total_hrs'].quantile(pct/100):.1f}h")

# Bin into meaningful hour ranges
hour_bins = [0, 1, 2, 4, 6, 8, 12, 30]
hour_labels = ['0-1h', '1-2h', '2-4h', '4-6h', '6-8h', '8-12h', '12h+']
pisa_clean['Total_hrs_bin'] = pd.cut(pisa_clean['Total_hrs'], bins=hour_bins, labels=hour_labels, include_lowest=True)

print(f"\n  Total screen time → Academics (in hours/day):")
print(f"  {'Hours':<10} {'Academic':<12} {'LifeSat':<10} {'Belonging':<10} {'N':<8} {'%'}")
total_hr_dr = []
for lb in hour_labels:
    sub = pisa_clean[pisa_clean['Total_hrs_bin'] == lb]
    if len(sub) < 30:
        continue
    acad = sub['ACADEMIC'].mean() * 90
    ls = sub['LIFESAT'].dropna().mean()
    bel = sub['BELONG'].dropna().mean()
    pct = len(sub) / len(pisa_clean) * 100
    total_hr_dr.append({'hours': lb, 'academic': acad, 'lifesat': ls, 'belonging': bel, 'n': len(sub), 'pct': pct})
    print(f"  {lb:<10} {acad:+.1f}       {ls:.2f}      {bel:.2f}      {len(sub):<8} {pct:.1f}%")

# ============================================================
# 2. GIRLS GAMING STIGMA HYPOTHESIS
# ============================================================
print("\n" + "="*70)
print("2. GIRLS GAMING STIGMA HYPOTHESIS")
print("Gaming hurts girls' belonging → drives them to SM/video → worse academics")
print("="*70)

# 2a: Gaming → Belonging/LifeSat by sex × SES
print("\n  2a: Gaming effect on Belonging and LifeSat by Sex × SES")
levels_map = ['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+']
for c, n in activities.items():
    pisa_clean[f'{n}_level'] = pd.cut(pisa_clean[c], bins=[0, 1.5, 2.5, 3.5, 4.5, 7],
                                       labels=levels_map, include_lowest=True)

stigma_results = []
for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
    for ses_q in ['Q1', 'Q4']:
        sub = pisa_clean[(pisa_clean['female'] == sex_val) & (pisa_clean['SES_Q'] == ses_q)]
        print(f"\n  {sex_label}, {ses_q} (N={len(sub)}):")
        for level in levels_map:
            g_sub = sub[sub['Gaming_level'] == level]
            if len(g_sub) >= 20:
                acad = g_sub['ACADEMIC'].mean() * 90
                bel = g_sub['BELONG'].dropna().mean()
                ls = g_sub['LIFESAT'].dropna().mean()
                sm_use = g_sub['SM_hrs'].mean()
                vid_use = g_sub['Video_hrs'].mean()
                stigma_results.append({
                    'sex': sex_label, 'ses': ses_q, 'gaming': level,
                    'academic': acad, 'belonging': bel, 'lifesat': ls,
                    'sm_hrs': sm_use, 'vid_hrs': vid_use, 'n': len(g_sub)
                })
                print(f"    Gaming={level:<12} Acad={acad:+.1f}  Belong={bel:+.2f}  LifeSat={ls:.2f}  SM={sm_use:.1f}h  Video={vid_use:.1f}h  N={len(g_sub)}")

# 2b: Do girls who game more actually use less SM?
print("\n  2b: Do gaming girls compensate with SM/video?")
for ses_q in ['Q1', 'Q4']:
    girls = pisa_clean[(pisa_clean['female'] == 1) & (pisa_clean['SES_Q'] == ses_q)]
    r_game_sm, p1 = stats.pearsonr(girls['Gaming_hrs'], girls['SM_hrs'])
    r_game_vid, p2 = stats.pearsonr(girls['Gaming_hrs'], girls['Video_hrs'])
    r_game_bel, p3 = stats.pearsonr(girls['Gaming_hrs'], girls['BELONG'].dropna().reindex(girls.index).dropna()) if girls['BELONG'].notna().sum() > 50 else (0, 1)
    print(f"  Girls {ses_q}: Gaming↔SM r={r_game_sm:+.3f}(p={p1:.3f}), Gaming↔Video r={r_game_vid:+.3f}(p={p2:.3f})")

# 2c: What % of girls game at each level?
print("\n  2c: Gaming participation rates by sex × SES")
for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
    for ses_q in ['Q1', 'Q4']:
        sub = pisa_clean[(pisa_clean['female'] == sex_val) & (pisa_clean['SES_Q'] == ses_q)]
        heavy = (sub['Gaming'] >= 5).mean() * 100  # 2h+
        none = (sub['Gaming'] <= 1.5).mean() * 100
        print(f"  {sex_label} {ses_q}: No gaming={none:.0f}%, Heavy gaming (2h+)={heavy:.0f}%")

# 2d: Stigma figure
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

for row, outcome, ylabel in [(0, 'BELONG', 'Belonging'), (1, 'LIFESAT', 'Life Satisfaction')]:
    for col, ses_q in enumerate(['Q1', 'Q4']):
        ax = axes[row][col]
        for sex_val, sex_label, color in [(0, 'Boys', '#1f77b4'), (1, 'Girls', '#d62728')]:
            sub = pisa_clean[(pisa_clean['female'] == sex_val) & (pisa_clean['SES_Q'] == ses_q)]
            means = sub.groupby('Gaming_level')[outcome].mean().reindex(levels_map)
            ax.plot(range(len(levels_map)), means.values, '-o', color=color, linewidth=2, markersize=8, label=sex_label)
        ax.set_xticks(range(len(levels_map)))
        ax.set_xticklabels(levels_map, fontsize=8, rotation=20)
        ax.set_ylabel(ylabel)
        ax.set_title(f'{ylabel}: {ses_q} Students', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Panel C: SM usage by gaming level for girls
    ax = axes[row][2]
    for ses_q, color, ls in [('Q1', '#2ca02c', '-'), ('Q4', '#9467bd', '--')]:
        girls = pisa_clean[(pisa_clean['female'] == 1) & (pisa_clean['SES_Q'] == ses_q)]
        if row == 0:
            means = girls.groupby('Gaming_level')['SM_hrs'].mean().reindex(levels_map)
            ax.set_ylabel('SM Usage (hrs/day)')
            ax.set_title('Girls: SM Usage by Gaming Level', fontweight='bold')
        else:
            means = girls.groupby('Gaming_level')['Video_hrs'].mean().reindex(levels_map)
            ax.set_ylabel('Video Usage (hrs/day)')
            ax.set_title('Girls: Video Usage by Gaming Level', fontweight='bold')
        ax.plot(range(len(levels_map)), means.values, f'{ls}o', color=color, linewidth=2, markersize=8, label=f'{ses_q} Girls')
    ax.set_xticks(range(len(levels_map)))
    ax.set_xticklabels(levels_map, fontsize=8, rotation=20)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('Gaming Level')

plt.suptitle("Gaming Stigma Hypothesis: Girls Who Game Lose Belonging but Gain Academics\nDo they compensate by shifting to SM/Video?", fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_gaming_stigma.png', dpi=150, bbox_inches='tight')
plt.close()

# ============================================================
# 3. LIFESAT WEIGHT — IS 3% PLAUSIBLE?
# ============================================================
print("\n" + "="*70)
print("3. LIFESAT WEIGHT — Is 3% R² too low?")
print("="*70)

import statsmodels.formula.api as smf

# What R² does each activity explain for each outcome?
print("\n  R² by activity × outcome:")
print(f"  {'Activity':<12} {'Academic R²':<14} {'LifeSat R²':<14} {'Belong R²':<14}")
for n in activities.values():
    r2_acad = smf.ols(f'ACADEMIC ~ {n} + I({n}**2)', data=pisa_clean).fit().rsquared
    ls_sub = pisa_clean[[n, 'LIFESAT']].dropna()
    r2_ls = smf.ols(f'LIFESAT ~ {n} + I({n}**2)', data=ls_sub).fit().rsquared
    bel_sub = pisa_clean[[n, 'BELONG']].dropna()
    r2_bel = smf.ols(f'BELONG ~ {n} + I({n}**2)', data=bel_sub).fit().rsquared
    print(f"  {n:<12} {r2_acad:.4f}        {r2_ls:.4f}        {r2_bel:.4f}")

# Total R² for all activities combined
m_acad = smf.ols('ACADEMIC ~ Gaming + SM + Browsing + Video + I(Gaming**2) + I(SM**2) + I(Browsing**2) + I(Video**2)', data=pisa_clean).fit()
ls_sub = pisa_clean[['Gaming', 'SM', 'Browsing', 'Video', 'LIFESAT']].dropna()
m_ls = smf.ols('LIFESAT ~ Gaming + SM + Browsing + Video + I(Gaming**2) + I(SM**2) + I(Browsing**2) + I(Video**2)', data=ls_sub).fit()
bel_sub = pisa_clean[['Gaming', 'SM', 'Browsing', 'Video', 'BELONG']].dropna()
m_bel = smf.ols('BELONG ~ Gaming + SM + Browsing + Video + I(Gaming**2) + I(SM**2) + I(Browsing**2) + I(Video**2)', data=bel_sub).fit()

print(f"\n  Combined (all 4 activities, quadratic):")
print(f"    Academic R² = {m_acad.rsquared:.4f}")
print(f"    LifeSat R²  = {m_ls.rsquared:.4f}")
print(f"    Belonging R²= {m_bel.rsquared:.4f}")

# The weight was R²-based: R² proportions
total_r2 = m_acad.rsquared + m_ls.rsquared + m_bel.rsquared
print(f"\n  R²-based weights:")
print(f"    Academic:  {m_acad.rsquared/total_r2*100:.1f}%")
print(f"    LifeSat:   {m_ls.rsquared/total_r2*100:.1f}%")
print(f"    Belonging: {m_bel.rsquared/total_r2*100:.1f}%")

# Effect sizes in practical terms
print(f"\n  Practical effect sizes (moving from Never to 4h+ SM):")
never_sm = pisa_clean[pisa_clean['SM'] <= 1.5]
heavy_sm = pisa_clean[pisa_clean['SM'] >= 5]
print(f"    Academic: {(heavy_sm['ACADEMIC'].mean() - never_sm['ACADEMIC'].mean()) * 90:+.1f} pts")
print(f"    LifeSat:  {heavy_sm['LIFESAT'].dropna().mean() - never_sm['LIFESAT'].dropna().mean():+.3f} (scale 0-10)")
print(f"    Belonging: {heavy_sm['BELONG'].dropna().mean() - never_sm['BELONG'].dropna().mean():+.3f}")

# The issue: LifeSat variance explained by screen is tiny because LifeSat is mostly about other things
# But the EFFECT SIZE in LifeSat units may still be meaningful
print(f"\n  LifeSat overall: mean={pisa_clean['LIFESAT'].dropna().mean():.2f}, SD={pisa_clean['LIFESAT'].dropna().std():.2f}")
print(f"  SM Never→4h+ LifeSat drop = {heavy_sm['LIFESAT'].dropna().mean() - never_sm['LIFESAT'].dropna().mean():.3f}")
print(f"  That's {abs(heavy_sm['LIFESAT'].dropna().mean() - never_sm['LIFESAT'].dropna().mean()) / pisa_clean['LIFESAT'].dropna().std():.2f} SD")

# ============================================================
# 4. REVERSE CAUSATION: EMAIL/NEWS
# ============================================================
print("\n" + "="*70)
print("4. REVERSE CAUSATION: Why are email and news worse than browsing?")
print("="*70)

extra_acts = {
    'IC178Q04JA': 'Email',
    'IC178Q06JA': 'News',
    'IC178Q07JA': 'Homework',
}
for c, n in extra_acts.items():
    if c in pisa.columns:
        pisa_clean[n] = pisa[c].reindex(pisa_clean.index)

# Who uses email and news? Age/SES profile
for act_name in ['Email', 'News', 'Homework']:
    if act_name not in pisa_clean.columns:
        print(f"  {act_name}: not in data")
        continue
    sub = pisa_clean[act_name].dropna()
    sub_df = pisa_clean.loc[sub.index]
    heavy = sub_df[sub >= 5]
    light = sub_df[sub <= 2]
    if len(heavy) < 10:
        continue
    ses_heavy = heavy['ESCS'].mean()
    ses_light = light['ESCS'].mean()
    print(f"\n  {act_name}: Heavy users SES={ses_heavy:+.2f}, Light users SES={ses_light:+.2f}")
    print(f"    Heavy users = {(sub >= 5).mean()*100:.1f}% of students")
    
    # Correlation with other activities
    for other_name in ['Gaming', 'SM', 'Video', 'Browsing']:
        valid = sub_df[[act_name, other_name]].dropna()
        r, p = stats.pearsonr(valid[act_name], valid[other_name])
        print(f"    r({act_name}, {other_name}) = {r:+.3f}")

# ============================================================
# 5. INTERACTION MATRIX CLARIFICATION
# ============================================================
print("\n" + "="*70)
print("5. INTERACTION MATRIX — What does it actually mean?")
print("="*70)
print("""
  The interaction matrix answers: "Does the academic effect of Activity A
  change depending on how much Activity B the student also does?"
  
  Example: Gaming×SM = -0.37
    This means: Gaming's correlation with academics is r=+0.21 when SM is LOW,
    but r=-0.11 when SM is HIGH. The difference (-0.32) is the interaction.
    
  SM×Gaming is DIFFERENT from Gaming×SM:
    - Gaming×SM: "How does SM moderate Gaming's effect?" → Gaming loses its benefit when SM is high
    - SM×Gaming: "How does Gaming moderate SM's effect?" → SM's mild benefit becomes strongly negative when Gaming is high
    
  These are different because the focal activity and the moderator play different roles.
  
  Why all negative? Because total time is finite. When both activities are high,
  the student is spending excessive total screen time, which overwhelms any
  individual activity benefit. It's not that "adding a positive to a negative hurts" —
  it's that the COMBINATION of high usage of multiple activities pushes total
  consumption past the optimum.
""")

# Demonstrate with actual numbers
print("  Concrete example:")
for sm_level_name, sm_range in [('Low SM (≤1h)', (0, 3)), ('High SM (>1h)', (3, 8))]:
    sub = pisa_clean[(pisa_clean['SM'] > sm_range[0]) & (pisa_clean['SM'] <= sm_range[1])]
    total_hrs = sub['Total_hrs'].mean()
    for g_level_name, g_range in [('No Gaming', (0, 1.5)), ('Moderate Gaming', (2.5, 4.5))]:
        g_sub = sub[(sub['Gaming'] > g_range[0]) & (sub['Gaming'] <= g_range[1])]
        if len(g_sub) >= 30:
            acad = g_sub['ACADEMIC'].mean() * 90
            total = g_sub['Total_hrs'].mean()
            print(f"  {sm_level_name}, {g_level_name}: Academic={acad:+.1f}, Total={total:.1f}h/day, N={len(g_sub)}")

# Save updated total screen time figure with HOURS
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, (outcome, ylabel, scale) in enumerate([
    ('ACADEMIC', 'Academic Composite (pts)', 90),
    ('LIFESAT', 'Life Satisfaction', 1),
    ('BELONG', 'Belonging', 1),
]):
    ax = axes[idx]
    for lb in hour_labels:
        sub = pisa_clean[pisa_clean['Total_hrs_bin'] == lb]
        if len(sub) < 30:
            continue
    
    # Plot dose-response
    means = []
    labels_plot = []
    ns = []
    for lb in hour_labels:
        sub = pisa_clean[pisa_clean['Total_hrs_bin'] == lb]
        if len(sub) >= 30:
            if outcome == 'ACADEMIC':
                means.append(sub[outcome].mean() * scale)
            else:
                means.append(sub[outcome].dropna().mean())
            labels_plot.append(lb)
            ns.append(len(sub))
    
    if outcome == 'ACADEMIC':
        opt = max(means)
        plot_vals = [m - opt for m in means]
    else:
        plot_vals = means
    
    ax.plot(range(len(labels_plot)), plot_vals, '-o', color='steelblue', linewidth=2.5, markersize=10)
    if outcome == 'ACADEMIC':
        ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_xticks(range(len(labels_plot)))
    ax.set_xticklabels(labels_plot, fontsize=9, rotation=20)
    ax.set_ylabel(ylabel)
    ax.set_xlabel('Total Screen Time (hours/day)')
    ax.set_title(f'{ylabel}', fontweight='bold')
    ax.grid(True, alpha=0.3)

plt.suptitle('Total Screen Time in Hours/Day → Three Outcomes (PISA 2022, N=62,996)', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_total_screentime_hours.png', dpi=150, bbox_inches='tight')
plt.close()

# Updated 5-factor figure with hours
fig, axes = plt.subplots(1, 5, figsize=(22, 5))
act_items = list(activities.items()) + [('Total_hrs', 'Total')]

for idx, (col, name) in enumerate(act_items):
    ax = axes[idx]
    if name == 'Total':
        level_col = 'Total_hrs_bin'
        labels = hour_labels
    else:
        level_col = f'{name}_level'
        labels = levels_map
    
    means = pisa_clean.groupby(level_col)['ACADEMIC'].mean().reindex(labels) * 90
    valid = means.dropna()
    if len(valid) == 0:
        continue
    optimum = valid.max()
    deviation = means - optimum
    
    x = range(len(labels))
    ax.plot(x, deviation.values, '-o', color='steelblue', linewidth=2.5, markersize=8)
    opt_idx = np.nanargmax(means.values)
    ax.plot(opt_idx, 0, '*', color='red', markersize=15, zorder=5)
    ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7, rotation=30)
    ax.set_title(name, fontsize=12, fontweight='bold')
    ax.set_ylabel('Academic Deviation (pts)' if idx == 0 else '')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-70, 10)

plt.suptitle('Dose-Response: 4 Activities + Total Screen Time → Academic Composite\nRed star = optimum. Total in hours/day.', fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_5factor_dose_response_hours.png', dpi=150, bbox_inches='tight')
plt.close()

pd.DataFrame(stigma_results).to_csv(f'{OUTPUT_DIR}/gaming_stigma.csv', index=False)
pd.DataFrame(total_hr_dr).to_csv(f'{OUTPUT_DIR}/total_screentime_hours.csv', index=False)

print("\n" + "="*80)
print("ROUND 8c COMPLETE")
print("="*80)
