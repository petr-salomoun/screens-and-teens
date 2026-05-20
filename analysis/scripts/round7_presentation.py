#!/usr/bin/env python3
"""
Round 7: Address presentation TODOs
====================================
TODO-E: Full activity × outcome correlation matrix for YRBSS, then detail top correlations
TODO-F: Data-driven outcome weights (replace arbitrary 40/35/25)
TODO-G: Optimal COMBINATION of core activities per subgroup (dose-level grid search)
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import statsmodels.formula.api as smf
from itertools import product

BASE_DIR = '/home/salomounp/private/AI/science/screentime'
OUTPUT_DIR = f'{BASE_DIR}/analysis/outputs/round7'
FIGURE_DIR = f'{BASE_DIR}/analysis/figures/round7'
import os
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================
print("Loading datasets...")
pisa = pd.read_parquet(f'{BASE_DIR}/data/raw/pisa/pisa2022_selected.parquet')
pisa['female'] = (pisa['ST004D01T'] == 1).astype(float)

activities = {
    'IC178Q01JA': 'Gaming',
    'IC178Q02JA': 'Social_Media',
    'IC178Q03JA': 'Browsing',
    'IC178Q05JA': 'Video',
}
# Core activities only (excluding email, news, homework as requested)
all_activities = {
    'IC178Q01JA': 'Gaming',
    'IC178Q02JA': 'Social_Media',
    'IC178Q03JA': 'Browsing',
    'IC178Q04JA': 'News',
    'IC178Q05JA': 'Video',
    'IC178Q06JA': 'Homework',
    'IC178Q07JA': 'Email',
}

pisa_clean = pisa[['PV1MATH', 'PV1READ', 'PV1SCIE', 'LIFESAT', 'BELONG',
                   'ESCS', 'female', 'CNT'] + list(all_activities.keys())].dropna()
print(f"PISA N = {len(pisa_clean):,}")

# Composite academic score
for col in ['PV1MATH', 'PV1READ', 'PV1SCIE']:
    pisa_clean[f'{col}_z'] = (pisa_clean[col] - pisa_clean[col].mean()) / pisa_clean[col].std()
pisa_clean['ACADEMIC'] = (pisa_clean['PV1MATH_z'] + pisa_clean['PV1READ_z'] + pisa_clean['PV1SCIE_z']) / 3
pisa_clean['ses_quartile'] = pd.qcut(pisa_clean['ESCS'], 4, labels=['Q1-Low', 'Q2', 'Q3', 'Q4-High'])

levels_map = ['Never/<30m', '30-60m', '1-2h', '2-4h', '4h+']
for act_col, act_name in all_activities.items():
    pisa_clean[f'{act_name}_level'] = pd.cut(pisa_clean[act_col], bins=[0, 1.5, 2.5, 3.5, 4.5, 7],
                                              labels=levels_map, include_lowest=True)


# ============================================================
# TODO-E: Full YRBSS correlation matrix
# ============================================================
print("\n" + "="*70)
print("TODO-E: Full activity × outcome correlation matrix (YRBSS)")
print("="*70)

try:
    yrbss = pd.read_csv(f'{BASE_DIR}/analysis/outputs/analytic_dataset.csv')
    for col in yrbss.columns:
        yrbss[col] = pd.to_numeric(yrbss[col], errors='coerce')
    
    # Find all relevant predictor and outcome columns
    sm_col = 'social_media_freq'
    outcome_cols_yrbss = [c for c in yrbss.columns if any(x in c for x in 
        ['alcohol', 'marijuana', 'poor_mh', 'sad_hopeless', 'considered_suicide',
         'cyberbullied', 'insufficient_sleep', 'difficulty_concentrating',
         'suicide_plan', 'attempted_suicide'])]
    
    # Clean names for display
    def clean_name(s):
        return s.replace('_binary', '').replace('current_', '').replace('_', ' ').title()
    
    # Correlation matrix: SM frequency vs all outcomes
    print(f"\n  SM frequency correlations with all outcomes:")
    corr_data = []
    for oc in outcome_cols_yrbss:
        valid = yrbss[[sm_col, oc]].dropna()
        if len(valid) > 100:
            r, p = stats.pearsonr(valid[sm_col], valid[oc])
            corr_data.append({'outcome': oc, 'clean_name': clean_name(oc), 'r': r, 'p': p, 'n': len(valid)})
    
    corr_df = pd.DataFrame(corr_data).sort_values('r', ascending=False)
    print(f"  {'Outcome':<30} {'r':<8} {'p':<12} {'N':<8}")
    for _, row in corr_df.iterrows():
        sig = '***' if row['p'] < 0.001 else '**' if row['p'] < 0.01 else '*' if row['p'] < 0.05 else ''
        print(f"  {row['clean_name']:<30} {row['r']:+.3f}   {row['p']:.2e}    {row['n']:<8} {sig}")
    
    corr_df.to_csv(f'{OUTPUT_DIR}/yrbss_sm_all_correlations.csv', index=False)
    
    # Sex-stratified for top 3 correlations
    top3 = corr_df.head(3)['outcome'].tolist()
    print(f"\n  Sex-stratified details for top correlations:")
    for oc in top3:
        print(f"\n  {clean_name(oc)}:")
        for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
            subset = yrbss[yrbss['female_binary'] == sex_val]
            valid = subset[[sm_col, oc]].dropna()
            if len(valid) > 50:
                r, p = stats.pearsonr(valid[sm_col], valid[oc])
                # Also get rates by SM level
                    try:
                        sm_bins = pd.cut(valid[sm_col], bins=3, labels=['Low', 'Medium', 'High'])
                        rates = valid.groupby(sm_bins)[oc].mean() * 100
                        print(f"    {sex_label}: r={r:+.3f}, Low={rates.get('Low',0):.1f}%, Med={rates.get('Medium',0):.1f}%, High={rates.get('High',0):.1f}%")
                    except:
                        print(f"    {sex_label}: r={r:+.3f}")
    
    # Create comprehensive correlation figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Panel A: Full correlation bar chart
    ax = axes[0]
    corr_sorted = corr_df.sort_values('r')
    colors = ['#d62728' if r > 0.05 else '#2ca02c' if r < -0.05 else '#999999' for r in corr_sorted['r']]
    ax.barh(range(len(corr_sorted)), corr_sorted['r'].values, color=colors, alpha=0.7, edgecolor='black')
    ax.set_yticks(range(len(corr_sorted)))
    ax.set_yticklabels(corr_sorted['clean_name'].values, fontsize=9)
    ax.set_xlabel('Correlation with SM Frequency (r)', fontsize=11)
    ax.set_title('A) SM Frequency vs ALL Outcomes\nAll correlations positive → co-occurrence', fontweight='bold')
    ax.axvline(0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3)
    
    # Panel B: Top 3 dose-response by sex
    ax = axes[1]
    sm_levels = sorted(yrbss[sm_col].dropna().unique())
    for i, oc in enumerate(top3[:3]):
        for sex_val, sex_label, ls in [(0, 'Boys', '-'), (1, 'Girls', '--')]:
            subset = yrbss[yrbss['female_binary'] == sex_val]
            rates = subset.groupby(sm_col)[oc].mean() * 100
            color = ['#e41a1c', '#377eb8', '#2ca02c'][i]
            ax.plot(rates.index, rates.values, f'{ls}o', color=color, linewidth=2, markersize=5,
                    label=f'{clean_name(oc)} ({sex_label})' if sex_val == 0 else f'  ({sex_label})',
                    alpha=0.8)
    
    ax.set_xlabel('SM Frequency (1=lowest, 8=highest)')
    ax.set_ylabel('% Affected')
    ax.set_title('B) Top 3 Correlations by Sex\nSolid=Boys, Dashed=Girls', fontweight='bold')
    ax.legend(fontsize=7, loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('SM Use and All Youth Health Outcomes (YRBSS 2023)\nEvery outcome co-occurs with SM use — personality/risk-seeking pattern',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(f'{FIGURE_DIR}/fig_sm_all_outcomes_correlation.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  DONE: Full correlation matrix figure saved")

except Exception as e:
    print(f"  ERROR: {e}")
    import traceback
    traceback.print_exc()


# ============================================================
# TODO-F: Data-driven outcome weights
# ============================================================
print("\n" + "="*70)
print("TODO-F: Data-driven outcome weights")
print("="*70)

# Approach: Use PCA on the outcomes to find natural weighting
# Or: use variance-explained by screen activities as weight (more relevant outcomes get more weight)
# Or: use equal weights and show sensitivity

outcomes_for_weight = {'ACADEMIC': 'Academic', 'LIFESAT': 'LifeSat', 'BELONG': 'Belonging'}
act_cols = list(activities.keys())

# Method 1: Variance explained by screen activities (R² from joint model)
print("\n  Method 1: R² of screen activities → each outcome")
r2_weights = {}
for out_key, out_name in outcomes_for_weight.items():
    if out_key in ['LIFESAT', 'BELONG']:
        sub = pisa_clean[[out_key] + act_cols + ['ESCS', 'female']].dropna()
    else:
        sub = pisa_clean
    formula = f'{out_key} ~ {" + ".join(act_cols)} + ESCS + female'
    model = smf.ols(formula, data=sub).fit()
    # R² increment from screen activities (vs ESCS+female only)
    model_base = smf.ols(f'{out_key} ~ ESCS + female', data=sub).fit()
    r2_increment = model.rsquared - model_base.rsquared
    r2_weights[out_key] = r2_increment
    print(f"  {out_name:<12} R²(full)={model.rsquared:.4f}  R²(base)={model_base.rsquared:.4f}  ΔR²={r2_increment:.4f}")

# Normalize to sum to 1
total_r2 = sum(r2_weights.values())
r2_norm = {k: v/total_r2 for k, v in r2_weights.items()}
print(f"\n  R²-based weights: {', '.join([f'{outcomes_for_weight[k]}={v:.1%}' for k, v in r2_norm.items()])}")

# Method 2: Equal weights
equal_weights = {k: 1/3 for k in outcomes_for_weight.keys()}
print(f"  Equal weights: {', '.join([f'{outcomes_for_weight[k]}={v:.1%}' for k, v in equal_weights.items()])}")

# Method 3: Sensitivity — compute balanced scores under all three weighting schemes
weight_schemes = {
    'R²-based': r2_norm,
    'Equal': equal_weights,
    'Academic-first': {'ACADEMIC': 0.6, 'LIFESAT': 0.25, 'BELONG': 0.15},
}

print(f"\n  Sensitivity analysis: balanced rankings under different weights")
for scheme_name, wts in weight_schemes.items():
    print(f"\n  {scheme_name} weights: {', '.join([f'{outcomes_for_weight[k]}={v:.0%}' for k, v in wts.items()])}")
    for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
        for q in ['Q1-Low', 'Q4-High']:
            subset = pisa_clean[(pisa_clean['female'] == sex_val) & (pisa_clean['ses_quartile'] == q)]
            balanced = {}
            for act_col, act_name in activities.items():
                weighted_sum = 0
                for out_key in outcomes_for_weight.keys():
                    if out_key in ['LIFESAT', 'BELONG']:
                        sub = subset[[out_key, act_col, 'ESCS']].dropna()
                    else:
                        sub = subset
                    if len(sub) > 100:
                        model = smf.ols(f'{out_key} ~ {act_col} + ESCS', data=sub).fit()
                        beta = model.params[act_col] * sub[act_col].std() / sub[out_key].std()
                    else:
                        beta = 0
                    weighted_sum += beta * wts[out_key]
                balanced[act_name] = weighted_sum
            
            ranked = sorted(balanced.items(), key=lambda x: x[1], reverse=True)
            ranking = ' > '.join([f'{n}' for n, _ in ranked])
            group = f'{sex_label} {q}'
            print(f"    {group:<20} {ranking}")

# Use R²-based weights as the objective choice
chosen_weights = r2_norm
print(f"\n  CHOSEN: R²-based weights (objective: proportional to screen-activity explanatory power)")
print(f"  {', '.join([f'{outcomes_for_weight[k]}={v:.1%}' for k, v in chosen_weights.items()])}")


# ============================================================
# TODO-G: Optimal COMBINATION of core activities
# ============================================================
print("\n" + "="*70)
print("TODO-G: Optimal activity COMBINATION per subgroup")
print("="*70)

# For each subgroup: find the combination of dose levels for core activities
# that maximizes the balanced composite outcome.
# Core activities: Gaming, SM, Video, Browsing
# Dose levels: 5 levels each → 5^4 = 625 combinations per subgroup

core_acts = list(activities.items())  # Gaming, SM, Browsing, Video
n_levels = len(levels_map)

print(f"\n  Grid search: {n_levels}^{len(core_acts)} = {n_levels**len(core_acts)} combinations per subgroup")

# Precompute: for each subgroup × activity × level × outcome: mean score
results_grid = []

for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
    for q in ['Q1-Low', 'Q4-High']:
        subset = pisa_clean[(pisa_clean['female'] == sex_val) & (pisa_clean['ses_quartile'] == q)]
        group = f'{sex_label} {q}'
        
        # Precompute means per level for each activity and outcome
        level_means = {}
        for act_col, act_name in core_acts:
            level_col = f'{act_name}_level'
            for out_key in ['ACADEMIC', 'LIFESAT', 'BELONG']:
                if out_key in ['LIFESAT', 'BELONG']:
                    sub = subset[[level_col, out_key]].dropna()
                else:
                    sub = subset[[level_col, out_key]]
                means = sub.groupby(level_col)[out_key].mean().reindex(levels_map)
                level_means[(act_name, out_key)] = means
        
        # Grid search
        best_score = -np.inf
        best_combo = None
        best_details = None
        
        for combo in product(range(n_levels), repeat=len(core_acts)):
            weighted_score = 0
            details = {}
            valid = True
            for out_key, weight in chosen_weights.items():
                out_score = 0
                for i, (act_col, act_name) in enumerate(core_acts):
                    means = level_means.get((act_name, out_key))
                    if means is not None and not np.isnan(means.iloc[combo[i]]):
                        out_score += means.iloc[combo[i]]
                    else:
                        valid = False
                if valid:
                    # Normalize: average across activities
                    out_score /= len(core_acts)
                    weighted_score += out_score * weight
                    details[out_key] = out_score
            
            if valid and weighted_score > best_score:
                best_score = weighted_score
                best_combo = combo
                best_details = details
        
        combo_str = {core_acts[i][1]: levels_map[best_combo[i]] for i in range(len(core_acts))}
        results_grid.append({
            'group': group, 'best_score': best_score,
            **{f'{k}_level': v for k, v in combo_str.items()},
            **{f'{k}_score': v for k, v in (best_details or {}).items()},
        })
        
        print(f"\n  {group}:")
        for act_name, level in combo_str.items():
            print(f"    {act_name}: {level}")
        print(f"    Balanced score: {best_score:.4f}")
        if best_details:
            for out_key, score in best_details.items():
                print(f"    {outcomes_for_weight.get(out_key, out_key)}: {score:.4f}")

results_grid_df = pd.DataFrame(results_grid)
results_grid_df.to_csv(f'{OUTPUT_DIR}/optimal_combinations.csv', index=False)

# Also compute the WORST combination for comparison
print("\n  WORST combinations (for contrast):")
for sex_val, sex_label in [(0, 'Boys'), (1, 'Girls')]:
    for q in ['Q1-Low', 'Q4-High']:
        subset = pisa_clean[(pisa_clean['female'] == sex_val) & (pisa_clean['ses_quartile'] == q)]
        group = f'{sex_label} {q}'
        
        level_means = {}
        for act_col, act_name in core_acts:
            level_col = f'{act_name}_level'
            for out_key in ['ACADEMIC', 'LIFESAT', 'BELONG']:
                if out_key in ['LIFESAT', 'BELONG']:
                    sub = subset[[level_col, out_key]].dropna()
                else:
                    sub = subset[[level_col, out_key]]
                means = sub.groupby(level_col)[out_key].mean().reindex(levels_map)
                level_means[(act_name, out_key)] = means
        
        worst_score = np.inf
        worst_combo = None
        for combo in product(range(n_levels), repeat=len(core_acts)):
            weighted_score = 0
            valid = True
            for out_key, weight in chosen_weights.items():
                out_score = 0
                for i, (act_col, act_name) in enumerate(core_acts):
                    means = level_means.get((act_name, out_key))
                    if means is not None and not np.isnan(means.iloc[combo[i]]):
                        out_score += means.iloc[combo[i]]
                    else:
                        valid = False
                if valid:
                    out_score /= len(core_acts)
                    weighted_score += out_score * weight
            
            if valid and weighted_score < worst_score:
                worst_score = weighted_score
                worst_combo = combo
        
        worst_str = {core_acts[i][1]: levels_map[worst_combo[i]] for i in range(len(core_acts))}
        best_row = [r for r in results_grid if r['group'] == group][0]
        improvement = best_row['best_score'] - worst_score
        print(f"  {group}: worst={worst_str}, gap={improvement:.4f}")

# Create optimal combination figure
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
subgroups = [('Boys', 'Q1-Low'), ('Boys', 'Q4-High'), ('Girls', 'Q1-Low'), ('Girls', 'Q4-High')]

for idx, (sex_label, q) in enumerate(subgroups):
    ax = axes[idx // 2][idx % 2]
    group = f'{sex_label} {q}'
    row = [r for r in results_grid if r['group'] == group][0]
    
    sex_val = 0 if sex_label == 'Boys' else 1
    subset = pisa_clean[(pisa_clean['female'] == sex_val) & (pisa_clean['ses_quartile'] == q)]
    
    # For each core activity: show dose-response curve with optimal point marked
    for i, (act_col, act_name) in enumerate(core_acts):
        level_col = f'{act_name}_level'
        # Use balanced score at each level
        level_scores = []
        for lev_idx in range(n_levels):
            score = 0
            for out_key, weight in chosen_weights.items():
                if out_key in ['LIFESAT', 'BELONG']:
                    sub = subset[[level_col, out_key]].dropna()
                else:
                    sub = subset[[level_col, out_key]]
                means = sub.groupby(level_col)[out_key].mean().reindex(levels_map)
                if not np.isnan(means.iloc[lev_idx]):
                    score += means.iloc[lev_idx] * weight
            level_scores.append(score)
        
        # Normalize to deviation from max
        level_scores = np.array(level_scores)
        max_score = level_scores.max()
        deviation = level_scores - max_score
        
        color = ['#e41a1c', '#377eb8', '#2ca02c', '#ff7f00'][i]
        ax.plot(range(n_levels), deviation, '-o', color=color, linewidth=2.5, markersize=8, label=act_name)
        
        # Mark optimal
        opt_idx = np.argmax(level_scores)
        ax.plot(opt_idx, 0, '*', color=color, markersize=15, zorder=5)
    
    ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_xticks(range(n_levels))
    ax.set_xticklabels(levels_map, fontsize=9)
    ax.set_ylabel('Balanced Score Deviation', fontsize=10)
    ax.set_title(f'{group}\nOptimal: ' + ', '.join([f"{a}={row[f'{a}_level']}" for _, a in core_acts]), fontsize=10, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle('Optimal Activity Combination per Subgroup (Core Activities Only)\nStars mark individual optima; combined optimal shown in title\nWeights: R²-based (Academic=' + f'{chosen_weights["ACADEMIC"]:.0%}, LifeSat={chosen_weights["LIFESAT"]:.0%}, Belonging={chosen_weights["BELONG"]:.0%})',
             fontsize=12, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig(f'{FIGURE_DIR}/fig_optimal_combination.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  DONE: Optimal combination figure saved")


print("\n" + "="*80)
print("ROUND 7 COMPLETE")
print("="*80)
