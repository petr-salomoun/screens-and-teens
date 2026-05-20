#!/usr/bin/env python3
"""
Round 8d: New hypothesis testing
================================
H1: Email ≈ Homework (institutional use only); News = junk feed (should be harmful)
H2: Deprivation narrative — do poor actually consume MORE of everything?
H3: Rich displacement — screen replaces beneficial activities; poor have nothing to replace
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

print("Loading PISA...")
pisa = pd.read_parquet(f'{BASE_DIR}/data/raw/pisa/pisa2022_selected.parquet')
pisa['female'] = (pisa['ST004D01T'] == 1).astype(float)

# All activities including email/news/homework
all_activities = {
    'IC178Q01JA': 'Gaming',
    'IC178Q02JA': 'SM',
    'IC178Q03JA': 'Browsing',
    'IC178Q04JA': 'Email',
    'IC178Q05JA': 'Video',
    'IC178Q06JA': 'News',
    'IC178Q07JA': 'Homework',
}

core_acts = ['IC178Q01JA', 'IC178Q02JA', 'IC178Q03JA', 'IC178Q05JA']
all_act_cols = [c for c in all_activities.keys() if c in pisa.columns]

pisa_clean = pisa[['PV1MATH', 'PV1READ', 'PV1SCIE', 'ESCS', 'female'] + all_act_cols].dropna()
for col in ['PV1MATH', 'PV1READ', 'PV1SCIE']:
    pisa_clean[f'{col}_z'] = (pisa_clean[col] - pisa_clean[col].mean()) / pisa_clean[col].std()
pisa_clean['ACADEMIC'] = (pisa_clean['PV1MATH_z'] + pisa_clean['PV1READ_z'] + pisa_clean['PV1SCIE_z']) / 3

for c, n in all_activities.items():
    if c in pisa_clean.columns:
        pisa_clean[n] = pisa_clean[c]

pisa_clean['SES_Q'] = pd.qcut(pisa_clean['ESCS'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])

# Hours conversion
scale_to_hours = {1: 0, 2: 0.25, 3: 0.75, 4: 1.5, 5: 3.0, 6: 5.0, 7: 7.0}
for c, n in all_activities.items():
    if c in pisa_clean.columns:
        pisa_clean[f'{n}_hrs'] = pisa_clean[c].map(scale_to_hours)

print(f"N = {len(pisa_clean):,}")

# ============================================================
# H1: Email = Homework? News = Junk Feed?
# ============================================================
print("\n" + "="*70)
print("H1: EMAIL = HOMEWORK? NEWS = JUNK FEED?")
print("="*70)

# Test 1: Correlation between Email and Homework
r_email_hw, p = stats.pearsonr(pisa_clean['Email'], pisa_clean['Homework'])
print(f"\n  r(Email, Homework) = {r_email_hw:.3f} (p={p:.4f})")

# Compare with other correlations
print(f"\n  Correlation matrix (all activities):")
act_names_all = [n for n in all_activities.values() if n in pisa_clean.columns]
corr_matrix = pisa_clean[act_names_all].corr()
print(corr_matrix.round(3).to_string())

# Who uses email? Profile analysis
print(f"\n  Email heavy users (scale >= 5) profile:")
email_heavy = pisa_clean[pisa_clean['Email'] >= 5]
email_none = pisa_clean[pisa_clean['Email'] <= 2]
print(f"    N heavy = {len(email_heavy)} ({len(email_heavy)/len(pisa_clean)*100:.1f}%)")
print(f"    Heavy: Homework={email_heavy['Homework'].mean():.2f}, SM={email_heavy['SM'].mean():.2f}, Gaming={email_heavy['Gaming'].mean():.2f}")
print(f"    None:  Homework={email_none['Homework'].mean():.2f}, SM={email_none['SM'].mean():.2f}, Gaming={email_none['Gaming'].mean():.2f}")

# Is email just a proxy for homework? Partial correlation
# Academic ~ Email after controlling for Homework
import statsmodels.formula.api as smf
m1 = smf.ols('ACADEMIC ~ Email + Homework + ESCS + female', data=pisa_clean).fit()
print(f"\n  Email β after controlling for Homework: {m1.params['Email']:.4f} (p={m1.pvalues['Email']:.4f})")
print(f"  Homework β after controlling for Email: {m1.params['Homework']:.4f} (p={m1.pvalues['Homework']:.4f})")

# Test: Does Email predict academics IDENTICALLY to Homework?
# If Email = institutional Homework, their coefficients should be similar
print(f"\n  Standalone betas (SES-adjusted):")
for act in ['Email', 'News', 'Homework', 'Gaming', 'SM', 'Browsing', 'Video']:
    if act in pisa_clean.columns:
        m = smf.ols(f'ACADEMIC ~ {act} + ESCS + female', data=pisa_clean).fit()
        print(f"    {act:<12} β = {m.params[act]:+.4f} (p={m.pvalues[act]:.4f})")

# News: Is it correlated with SM (junk feed = scrolling)?
r_news_sm, p = stats.pearsonr(pisa_clean['News'], pisa_clean['SM'])
r_news_browsing, p2 = stats.pearsonr(pisa_clean['News'], pisa_clean['Browsing'])
print(f"\n  News correlations:")
print(f"    r(News, SM) = {r_news_sm:.3f}")
print(f"    r(News, Browsing) = {r_news_browsing:.3f}")
print(f"    r(News, Video) = {stats.pearsonr(pisa_clean['News'], pisa_clean['Video'])[0]:.3f}")

# Profile: News heavy users
news_heavy = pisa_clean[pisa_clean['News'] >= 5]
print(f"\n  News heavy users (N={len(news_heavy)}):")
print(f"    Mean SM: {news_heavy['SM'].mean():.2f} vs {pisa_clean['SM'].mean():.2f} overall")
print(f"    Mean Video: {news_heavy['Video'].mean():.2f} vs {pisa_clean['Video'].mean():.2f} overall")
print(f"    Mean Browsing: {news_heavy['Browsing'].mean():.2f} vs {pisa_clean['Browsing'].mean():.2f} overall")

# If News = Junk feed, its dose-response should look like SM/Video
print(f"\n  Dose-response comparison (Academic pts at each level):")
levels_map = ['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+']
for act in ['News', 'SM', 'Browsing', 'Video']:
    pisa_clean[f'{act}_lvl'] = pd.cut(pisa_clean[act], bins=[0, 1.5, 2.5, 3.5, 4.5, 7],
                                       labels=levels_map, include_lowest=True)
    means = pisa_clean.groupby(f'{act}_lvl')['ACADEMIC'].mean().reindex(levels_map) * 90
    vals = [f'{v:+.0f}' for v in means.values]
    print(f"    {act:<10}: {', '.join(vals)}")


# ============================================================
# H2: Do poor actually consume MORE? (Deprivation narrative test)
# ============================================================
print("\n" + "="*70)
print("H2: DEPRIVATION — Do poor consume MORE or LESS of each activity?")
print("="*70)

print(f"\n  Mean consumption (hours/day) by SES quartile:")
print(f"  {'Activity':<12} {'Q1 (poor)':<12} {'Q4 (rich)':<12} {'Diff':<10} {'Direction'}")
for n in ['Gaming', 'SM', 'Browsing', 'Video', 'Email', 'News', 'Homework']:
    if f'{n}_hrs' in pisa_clean.columns:
        q1_mean = pisa_clean[pisa_clean['SES_Q'] == 'Q1'][f'{n}_hrs'].mean()
        q4_mean = pisa_clean[pisa_clean['SES_Q'] == 'Q4'][f'{n}_hrs'].mean()
        diff = q1_mean - q4_mean
        direction = 'POOR MORE' if diff > 0.05 else 'RICH MORE' if diff < -0.05 else 'EQUAL'
        print(f"  {n:<12} {q1_mean:.2f}h       {q4_mean:.2f}h       {diff:+.2f}h    {direction}")

# Total screen time
q1_total = pisa_clean[pisa_clean['SES_Q'] == 'Q1'][[f'{n}_hrs' for n in ['Gaming', 'SM', 'Browsing', 'Video'] if f'{n}_hrs' in pisa_clean.columns]].sum(axis=1).mean()
q4_total = pisa_clean[pisa_clean['SES_Q'] == 'Q4'][[f'{n}_hrs' for n in ['Gaming', 'SM', 'Browsing', 'Video'] if f'{n}_hrs' in pisa_clean.columns]].sum(axis=1).mean()
print(f"\n  Total (4 core): Q1={q1_total:.2f}h, Q4={q4_total:.2f}h, Diff={q1_total-q4_total:+.2f}h")

# Zero-use rates by SES
print(f"\n  Zero-use rates (scale=1, 'Never') by SES:")
for n in ['Gaming', 'SM', 'Browsing', 'Video']:
    q1_zero = (pisa_clean[pisa_clean['SES_Q'] == 'Q1'][n] <= 1.5).mean() * 100
    q4_zero = (pisa_clean[pisa_clean['SES_Q'] == 'Q4'][n] <= 1.5).mean() * 100
    print(f"  {n:<12} Q1 zero={q1_zero:.1f}%  Q4 zero={q4_zero:.1f}%  {'More Q1 non-users' if q1_zero > q4_zero else 'More Q4 non-users'}")


# ============================================================
# H3: DISPLACEMENT — Do rich students have beneficial alternatives?
# ============================================================
print("\n" + "="*70)
print("H3: DISPLACEMENT — Screen time displaces what?")
print("Do PISA data contain non-screen activities to test this?")
print("="*70)

# Check what other variables are available
# PISA has time use variables: ST176-ST178 (out-of-school activities)
time_vars = [c for c in pisa.columns if c.startswith('ST176') or c.startswith('ST177') or c.startswith('ST178') or 'READ' in c.upper() and 'PV' not in c]
print(f"\n  Potential non-screen time-use variables: {len(time_vars)}")
for v in sorted(time_vars)[:20]:
    n_valid = pisa[v].notna().sum()
    if n_valid > 1000:
        print(f"    {v}: N={n_valid:,}, mean={pisa[v].dropna().mean():.2f}")

# Check for reading for pleasure / physical activity variables
reading_vars = [c for c in pisa.columns if 'JOYREAD' in c or 'READHOME' in c or 'ST168' in c or 'ATTLNACT' in c or 'PHYSACT' in c]
print(f"\n  Reading/physical activity vars: {reading_vars}")
for v in reading_vars:
    if v in pisa.columns:
        n_valid = pisa[v].notna().sum()
        if n_valid > 1000:
            print(f"    {v}: N={n_valid:,}")

# Look for any index that captures non-screen learning
indices = [c for c in pisa.columns if c in ['JOYREAD', 'PISADIFF', 'ATTLNACT', 'CULTPOSS', 'HEDRES', 'HOMEPOS', 'ICTRES']]
print(f"\n  Available indices: {indices}")
for idx in indices:
    if idx in pisa.columns and pisa[idx].notna().sum() > 10000:
        # Correlation with total screen time
        valid = pisa[[idx] + core_acts].dropna()
        total = sum(valid[c] for c in core_acts)
        r, p = stats.pearsonr(total, valid[idx])
        # SES correlation
        valid2 = pisa[[idx, 'ESCS']].dropna()
        r_ses, _ = stats.pearsonr(valid2[idx], valid2['ESCS'])
        print(f"    {idx}: r(total_screen)={r:+.3f}, r(SES)={r_ses:+.3f}, N={len(valid):,}")

# If JOYREAD exists, test: does screen time displace reading MORE for rich?
if 'JOYREAD' in pisa.columns and pisa['JOYREAD'].notna().sum() > 5000:
    print("\n  JOYREAD (joy of reading) analysis:")
    valid = pisa[['JOYREAD', 'ESCS', 'PV1MATH'] + core_acts].dropna()
    valid['total_screen'] = sum(valid[c] for c in core_acts)
    valid['SES_Q'] = pd.qcut(valid['ESCS'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    
    for q in ['Q1', 'Q4']:
        sub = valid[valid['SES_Q'] == q]
        r, p = stats.pearsonr(sub['total_screen'], sub['JOYREAD'])
        r_math, _ = stats.pearsonr(sub['JOYREAD'], sub['PV1MATH'])
        print(f"    {q}: r(screen, JOYREAD)={r:+.3f} (p={p:.4f}), r(JOYREAD, Math)={r_math:+.3f}, N={len(sub)}")
    
    # Key test: does screen displace reading MORE for rich?
    r_q1, _ = stats.pearsonr(valid[valid['SES_Q'] == 'Q1']['total_screen'], valid[valid['SES_Q'] == 'Q1']['JOYREAD'])
    r_q4, _ = stats.pearsonr(valid[valid['SES_Q'] == 'Q4']['total_screen'], valid[valid['SES_Q'] == 'Q4']['JOYREAD'])
    print(f"\n    Screen→JOYREAD displacement: Q1 r={r_q1:+.3f}, Q4 r={r_q4:+.3f}")
    print(f"    {'Rich students show MORE displacement' if abs(r_q4) > abs(r_q1) else 'Poor students show MORE displacement'}")

# Check CULTPOSS (cultural possessions - proxy for enrichment opportunities)
if 'CULTPOSS' in pisa.columns and pisa['CULTPOSS'].notna().sum() > 5000:
    print("\n  CULTPOSS (cultural possessions/enrichment) analysis:")
    valid = pisa[['CULTPOSS', 'ESCS', 'PV1MATH'] + core_acts].dropna()
    valid['total_screen'] = sum(valid[c] for c in core_acts)
    r, p = stats.pearsonr(valid['total_screen'], valid['CULTPOSS'])
    print(f"    r(screen, CULTPOSS) = {r:+.3f} (p={p:.4f})")
    # Do students with more cultural resources lose more from screen time?
    valid['CULT_Q'] = pd.qcut(valid['CULTPOSS'], 2, labels=['Low Culture', 'High Culture'], duplicates='drop')
    for cq in ['Low Culture', 'High Culture']:
        sub = valid[valid['CULT_Q'] == cq]
        r_screen_math, _ = stats.pearsonr(sub['total_screen'], sub['PV1MATH'])
        print(f"    {cq}: r(screen, Math) = {r_screen_math:+.3f}, N={len(sub)}")

print("\n" + "="*80)
print("ROUND 8d COMPLETE")
print("="*80)
