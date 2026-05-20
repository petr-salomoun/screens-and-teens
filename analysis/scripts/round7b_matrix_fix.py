#!/usr/bin/env python3
"""
Round 7b: Fix correlation matrix — ALL activities × ALL outcomes
PISA: Gaming, SM, Video, Browsing × Academic, LifeSat, Belonging
YRBSS: SM × all health outcomes (only SM available)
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
FIGURE_DIR = f'{BASE_DIR}/analysis/figures/round7'
OUTPUT_DIR = f'{BASE_DIR}/analysis/outputs/round7'
import os

# ============================================================
# PISA: Full activity × outcome correlation matrix
# ============================================================
print("Loading PISA...")
pisa = pd.read_parquet(f'{BASE_DIR}/data/raw/pisa/pisa2022_selected.parquet')
pisa['female'] = (pisa['ST004D01T'] == 1).astype(float)

core_activities = {
    'IC178Q01JA': 'Gaming',
    'IC178Q02JA': 'Social Media',
    'IC178Q03JA': 'Browsing',
    'IC178Q05JA': 'Video',
}

pisa_clean = pisa[['PV1MATH', 'PV1READ', 'PV1SCIE', 'LIFESAT', 'BELONG',
                   'ESCS', 'female'] + list(core_activities.keys())].dropna()

# Composite
for col in ['PV1MATH', 'PV1READ', 'PV1SCIE']:
    pisa_clean[f'{col}_z'] = (pisa_clean[col] - pisa_clean[col].mean()) / pisa_clean[col].std()
pisa_clean['ACADEMIC'] = (pisa_clean['PV1MATH_z'] + pisa_clean['PV1READ_z'] + pisa_clean['PV1SCIE_z']) / 3

outcomes_pisa = {'ACADEMIC': 'Academic\n(composite)', 'LIFESAT': 'Life\nSatisfaction', 'BELONG': 'School\nBelonging'}

# Compute SES-adjusted standardized betas: 4 activities × 3 outcomes
print("\nPISA: SES-adjusted β matrix (core activities × outcomes)")
matrix = np.zeros((len(core_activities), len(outcomes_pisa)))
act_labels = list(core_activities.values())
out_labels = list(outcomes_pisa.values())

for i, (act_col, act_name) in enumerate(core_activities.items()):
    for j, (out_key, out_label) in enumerate(outcomes_pisa.items()):
        if out_key in ['LIFESAT', 'BELONG']:
            sub = pisa_clean[[out_key, act_col, 'ESCS', 'female']].dropna()
        else:
            sub = pisa_clean
        model = smf.ols(f'{out_key} ~ {act_col} + ESCS + female', data=sub).fit()
        beta = model.params[act_col] * sub[act_col].std() / sub[out_key].std()
        matrix[i, j] = beta
        print(f"  {act_name:<15} → {out_label.replace(chr(10),' '):<20} β={beta:+.3f}")

# ============================================================
# YRBSS: SM × all health outcomes — BOYS vs GIRLS
# ============================================================
print("\nLoading YRBSS...")
yrbss = pd.read_csv(f'{BASE_DIR}/analysis/outputs/analytic_dataset.csv')
for col in yrbss.columns:
    yrbss[col] = pd.to_numeric(yrbss[col], errors='coerce')

sm_col = 'social_media_freq'
health_outcomes = {
    'current_alcohol': 'Alcohol',
    'current_marijuana': 'Marijuana',
    'cyberbullied_binary': 'Cyberbullied',
    'sad_hopeless_binary': 'Sadness',
    'poor_mh_binary': 'Poor MH',
    'difficulty_concentrating_binary': 'Concentration',
    'insufficient_sleep_binary': 'Poor Sleep',
    'considered_suicide_binary': 'Suicide Ideation',
}

yrbss_corrs_boys = {}
yrbss_corrs_girls = {}
for oc, label in health_outcomes.items():
    for sex_val, corrs_dict in [(0, yrbss_corrs_boys), (1, yrbss_corrs_girls)]:
        valid = yrbss[yrbss['female_binary'] == sex_val][[sm_col, oc]].dropna()
        if len(valid) > 100:
            r, p = stats.pearsonr(valid[sm_col], valid[oc])
            corrs_dict[label] = r

# ============================================================
# Create combined figure
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Panel A: PISA — 4 activities × 3 outcomes heatmap
ax = axes[0]
vmax = max(abs(matrix.min()), abs(matrix.max()))
im = ax.imshow(matrix, cmap='RdYlGn', vmin=-vmax, vmax=vmax, aspect='auto')
for i in range(len(act_labels)):
    for j in range(len(out_labels)):
        val = matrix[i, j]
        color = 'white' if abs(val) > vmax * 0.6 else 'black'
        ax.text(j, i, f'{val:+.3f}', ha='center', va='center', fontsize=11, fontweight='bold', color=color)

ax.set_xticks(range(len(out_labels)))
ax.set_xticklabels(out_labels, fontsize=10)
ax.set_yticks(range(len(act_labels)))
ax.set_yticklabels(act_labels, fontsize=11)
ax.set_title('A) PISA: Screen Activities × Outcomes (SES-adjusted β)\nGreen = positive, Red = negative', fontsize=11, fontweight='bold')
plt.colorbar(im, ax=ax, label='Standardized β', shrink=0.8)

# Panel B: YRBSS — SM × 8 health outcomes, BOYS vs GIRLS
ax = axes[1]
labels_y = list(health_outcomes.values())
boys_vals = [yrbss_corrs_boys.get(l, 0) for l in labels_y]
girls_vals = [yrbss_corrs_girls.get(l, 0) for l in labels_y]

y = np.arange(len(labels_y))
h = 0.35
ax.barh(y - h/2, boys_vals, h, color='#377eb8', alpha=0.7, edgecolor='black', label='Boys')
ax.barh(y + h/2, girls_vals, h, color='#e41a1c', alpha=0.7, edgecolor='black', label='Girls')
ax.set_yticks(y)
ax.set_yticklabels(labels_y, fontsize=10)
ax.set_xlabel('Correlation with SM Frequency (r)', fontsize=11)
ax.axvline(0, color='black', linewidth=0.5)
ax.set_title('B) YRBSS: SM × Health (Boys vs Girls)\nAll positive → co-occurrence', fontsize=11, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

ax.annotate('YRBSS only measures SM frequency.\nGaming, video, browsing not available.',
            xy=(0.02, 0.02), xycoords='axes fraction', fontsize=8, style='italic',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.suptitle('Screen Activities × All Available Outcomes\nPISA (academics + wellbeing, 4 activities) | YRBSS (health + substance use, SM only)',
             fontsize=13, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(f'{FIGURE_DIR}/fig_activity_outcome_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nDONE: Combined activity × outcome matrix figure saved")

# Save data
pd.DataFrame(matrix, index=act_labels, columns=[l.replace('\n',' ') for l in out_labels]).to_csv(
    f'{OUTPUT_DIR}/pisa_activity_outcome_matrix.csv')
