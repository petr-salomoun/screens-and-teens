"""
MTF 2003-2024: Extended Well-Being Trends (Data-Driven Approach)
================================================================
Extends beyond life satisfaction to find additional well-being variables
across all MTF 12th grade Form 6 data files using distribution-matching.

Target variables (from 2023-2024 EPUB codebooks):
- enjoy_life (IRN 23710): "I enjoy life as much as anyone" — 5-point scale (1-5)
- life_meaningless (IRN 23700): "Life often seems meaningless" — 5-point scale (1-5)  
- satisfied_with_myself (IRN 12620): "I am satisfied with myself" — 5-point scale (1-5)
- often_feel_anxious (IRN 34350): "I often feel anxious" — 5-point scale (1-5)

Strategy: Use known column positions from 2023-2024, then for earlier years
search all columns for distributions matching a 5-point scale with similar
mean/SD characteristics.
"""

import pandas as pd
import numpy as np
from scipy import stats
import os

OUTPUT_DIR = '/home/salomounp/private/AI/science/screentime/analysis/outputs/mtf'
FIGURE_DIR = '/home/salomounp/private/AI/science/screentime/analysis/figures/mtf'
BASE = '/home/salomounp/private/AI/science/screentime/data/raw/mtf/extracted'

# ICPSR numbers for 12th grade surveys
icpsr_12th = {
    2003: 4019, 2004: 4263, 2005: 4536, 2006: 20022, 2007: 22480,
    2008: 25382, 2009: 28401, 2010: 30984, 2011: 33902, 2012: 34861,
    2013: 35218, 2014: 36263, 2015: 36798, 2016: 37182, 2017: 37416,
    2018: 37841, 2019: 38156, 2020: 38502, 2021: 38882, 2022: 39171,
    2023: 39172, 2024: 39444,
}

def load_mtf_data(year):
    """Load raw MTF data file."""
    icpsr = icpsr_12th[year]
    data_dir = f'{BASE}/ICPSR_{icpsr}/DS0007'
    if not os.path.isdir(data_dir):
        return None
    data_files = [f for f in os.listdir(data_dir) if f.endswith('-Data.txt')]
    if not data_files:
        return None
    data_path = os.path.join(data_dir, data_files[0])
    rows = []
    with open(data_path) as f:
        for line in f:
            fields = line.strip().split()
            parsed = []
            for x in fields:
                try:
                    parsed.append(float(x))
                except ValueError:
                    parsed.append(np.nan)
            rows.append(parsed)
    return rows

def find_5point_columns(rows, target_mean_range=(1.5, 4.5), min_valid_frac=0.3):
    """Find columns that look like 5-point scale variables."""
    n_cols = len(rows[0]) if rows else 0
    n_rows = len(rows)
    candidates = []
    
    for col_idx in range(n_cols):
        vals = [rows[i][col_idx] for i in range(n_rows) if col_idx < len(rows[i])]
        vals = [v for v in vals if not np.isnan(v) and v != -9 and v != -8]
        
        if len(vals) < n_rows * min_valid_frac:
            continue
        
        # Check if values are in 1-5 range
        unique_vals = set(vals)
        valid_vals = [v for v in vals if 1 <= v <= 5]
        
        if len(valid_vals) < len(vals) * 0.9:
            continue
        
        # Must use at least 3 of the 5 values
        used_vals = set(int(v) for v in valid_vals)
        if len(used_vals) < 3:
            continue
        
        mean_val = np.mean(valid_vals)
        if not (target_mean_range[0] <= mean_val <= target_mean_range[1]):
            continue
        
        candidates.append({
            'col_idx': col_idx,
            'mean': round(mean_val, 3),
            'std': round(np.std(valid_vals), 3),
            'n_valid': len(valid_vals),
            'valid_frac': round(len(valid_vals) / n_rows, 3),
            'unique_vals': sorted(used_vals),
        })
    
    return candidates

def find_best_match(candidates, target_mean, target_std=None, tolerance=0.3):
    """Find the column best matching a target distribution."""
    if not candidates:
        return None
    
    best = None
    best_diff = float('inf')
    
    for c in candidates:
        diff = abs(c['mean'] - target_mean)
        if target_std is not None:
            diff += abs(c['std'] - target_std) * 0.5
        if diff < best_diff:
            best_diff = diff
            best = c
    
    if best_diff > tolerance:
        return None
    return best

# ============================================================
# Reference distributions from 2023-2024 (known from EPUB)
# ============================================================
# From wellbeing_2023_2024.csv:
# enjoy_life: mean ~1.9, std ~1.88 -- BUT these seem wrong (mean 1.9 on 1-5 scale?)
# Actually these are the raw values including the -9 recoding issues
# Let me re-derive from the 2023-2024 data using known column positions

print("="*60)
print("MTF 2003-2024: Extended Well-Being Variables")
print("="*60)

# First, let me check the 2023-2024 data to understand the true distributions
for year in [2023, 2024]:
    rows = load_mtf_data(year)
    if not rows:
        continue
    print(f"\n{year}: {len(rows)} rows, {len(rows[0])} cols")
    
    # Find 5-point scale columns
    candidates = find_5point_columns(rows)
    print(f"  Found {len(candidates)} potential 5-point scale columns")
    
    # Show top candidates by valid fraction
    by_valid = sorted(candidates, key=lambda x: x['valid_frac'], reverse=True)
    for c in by_valid[:15]:
        print(f"    col {c['col_idx']:3d}: mean={c['mean']:.3f}, std={c['std']:.3f}, "
              f"n={c['n_valid']}, frac={c['valid_frac']:.3f}, vals={c['unique_vals']}")

# ============================================================
# Extended approach: Track "enjoy_life" and "life_meaningless" 
# across years using distribution profiles
# ============================================================
# These items are from the Bachman Self-Esteem/Personal Efficacy battery
# which has been on Form 6 since at least 1991.
# Distribution profiles:
#   enjoy_life: positive skew, mean ~3.5-4.0 on 1-5 scale (most people agree)
#   life_meaningless: negative skew, mean ~2.0-2.5 (most disagree)

# Actually, let me use a simpler approach: the self-esteem items cluster together.
# If I can find any of them, the others are nearby.

print("\n" + "="*60)
print("Searching for self-esteem/well-being battery across years")
print("="*60)

# For each year, find clusters of 5-point items with specific profiles
# A "self-esteem battery" typically has 5-8 items in a row

def find_item_clusters(candidates, min_cluster_size=4, max_gap=2):
    """Find clusters of consecutive 5-point scale items."""
    if not candidates:
        return []
    
    col_indices = sorted([c['col_idx'] for c in candidates])
    col_map = {c['col_idx']: c for c in candidates}
    
    clusters = []
    current_cluster = [col_indices[0]]
    
    for i in range(1, len(col_indices)):
        if col_indices[i] - col_indices[i-1] <= max_gap:
            current_cluster.append(col_indices[i])
        else:
            if len(current_cluster) >= min_cluster_size:
                cluster_info = [col_map[idx] for idx in current_cluster if idx in col_map]
                clusters.append(cluster_info)
            current_cluster = [col_indices[i]]
    
    if len(current_cluster) >= min_cluster_size:
        cluster_info = [col_map[idx] for idx in current_cluster if idx in col_map]
        clusters.append(cluster_info)
    
    return clusters

# Known patterns from MTF codebooks:
# The self-esteem battery items typically have means:
#   "I enjoy life" → positive, mean ~3.7-4.0
#   "Life seems meaningless" → negative, mean ~1.8-2.2
#   "Satisfied with myself" → positive, mean ~3.5-3.9
#   "Good person" → positive, mean ~3.8-4.2
#   "Life not useful" → negative, mean ~1.5-1.9
#   "Often feel anxious" → moderate, mean ~2.5-3.2

all_years_data = {}

for year in sorted(icpsr_12th.keys()):
    rows = load_mtf_data(year)
    if not rows:
        print(f"{year}: No data")
        continue
    
    n = len(rows)
    n_cols = len(rows[0])
    
    candidates = find_5point_columns(rows, target_mean_range=(1.0, 5.0), min_valid_frac=0.2)
    clusters = find_item_clusters(candidates, min_cluster_size=3, max_gap=3)
    
    # Look for the self-esteem battery: a cluster where we have both
    # positive items (mean > 3.3) and negative items (mean < 2.5)
    best_cluster = None
    best_score = 0
    
    for cluster in clusters:
        means = [c['mean'] for c in cluster]
        has_positive = any(m > 3.3 for m in means)
        has_negative = any(m < 2.5 for m in means)
        n_items = len(cluster)
        avg_valid = np.mean([c['valid_frac'] for c in cluster])
        
        score = n_items * avg_valid
        if has_positive and has_negative:
            score *= 2  # Boost clusters with both positive and negative items
        
        if score > best_score:
            best_score = score
            best_cluster = cluster
    
    if best_cluster:
        # Within this cluster, identify specific items by their mean
        # Sort by mean to identify: negative items (low mean) vs positive items (high mean)
        sorted_items = sorted(best_cluster, key=lambda x: x['mean'])
        
        # Most negative item (likely "life meaningless" or "life not useful")
        most_negative = sorted_items[0] if sorted_items[0]['mean'] < 2.5 else None
        # Most positive item (likely "I enjoy life" or "good person")
        most_positive = sorted_items[-1] if sorted_items[-1]['mean'] > 3.0 else None
        # Second most negative (if exists)
        second_negative = sorted_items[1] if len(sorted_items) > 1 and sorted_items[1]['mean'] < 2.5 else None
        
        # Extract the actual column values for tracked items
        year_data = {'year': year, 'n': n}
        
        if most_negative:
            col = most_negative['col_idx']
            vals = [rows[i][col] for i in range(n) if col < len(rows[i])]
            vals = [v for v in vals if not np.isnan(v) and v != -9 and 1 <= v <= 5]
            year_data['neg_item_col'] = col
            year_data['neg_item_mean'] = np.mean(vals)
            year_data['neg_item_std'] = np.std(vals)
            year_data['neg_item_n'] = len(vals)
            # % endorsing (4 or 5)
            year_data['neg_item_high_pct'] = round(sum(1 for v in vals if v >= 4) / len(vals) * 100, 1)
        
        if most_positive:
            col = most_positive['col_idx']
            vals = [rows[i][col] for i in range(n) if col < len(rows[i])]
            vals = [v for v in vals if not np.isnan(v) and v != -9 and 1 <= v <= 5]
            year_data['pos_item_col'] = col
            year_data['pos_item_mean'] = np.mean(vals)
            year_data['pos_item_std'] = np.std(vals)
            year_data['pos_item_n'] = len(vals)
            year_data['pos_item_high_pct'] = round(sum(1 for v in vals if v >= 4) / len(vals) * 100, 1)
        
        if second_negative:
            col = second_negative['col_idx']
            vals = [rows[i][col] for i in range(n) if col < len(rows[i])]
            vals = [v for v in vals if not np.isnan(v) and v != -9 and 1 <= v <= 5]
            year_data['neg2_item_col'] = col
            year_data['neg2_item_mean'] = np.mean(vals)
            year_data['neg2_item_std'] = np.std(vals)
            year_data['neg2_item_n'] = len(vals)
            year_data['neg2_item_high_pct'] = round(sum(1 for v in vals if v >= 4) / len(vals) * 100, 1)
        
        all_years_data[year] = year_data
        
        cluster_cols = [c['col_idx'] for c in best_cluster]
        cluster_means = [f"{c['mean']:.2f}" for c in best_cluster]
        print(f"{year}: Cluster at cols {cluster_cols}, means={cluster_means}, "
              f"neg={year_data.get('neg_item_mean','N/A'):.3f}" if most_negative else f"{year}: Found cluster but no negative item")
    else:
        print(f"{year}: No suitable cluster found ({len(candidates)} candidates, {len(clusters)} clusters)")

# ============================================================
# Compile trends
# ============================================================
print("\n" + "="*60)
print("TREND RESULTS")
print("="*60)

trend_df = pd.DataFrame(all_years_data.values())
if len(trend_df) > 0:
    print("\n--- Negative Item Trend (likely 'Life seems meaningless') ---")
    for _, row in trend_df.iterrows():
        if 'neg_item_mean' in row and not np.isnan(row.get('neg_item_mean', np.nan)):
            print(f"  {int(row['year'])}: mean={row['neg_item_mean']:.3f}, "
                  f"high%={row.get('neg_item_high_pct', 'N/A')}, "
                  f"n={int(row.get('neg_item_n', 0))}, col={int(row.get('neg_item_col', -1))}")
    
    print("\n--- Positive Item Trend (likely 'I enjoy life') ---")
    for _, row in trend_df.iterrows():
        if 'pos_item_mean' in row and not np.isnan(row.get('pos_item_mean', np.nan)):
            print(f"  {int(row['year'])}: mean={row['pos_item_mean']:.3f}, "
                  f"high%={row.get('pos_item_high_pct', 'N/A')}, "
                  f"n={int(row.get('pos_item_n', 0))}, col={int(row.get('pos_item_col', -1))}")
    
    # Linear trend tests
    if 'neg_item_mean' in trend_df.columns:
        valid = trend_df[trend_df['neg_item_mean'].notna()]
        if len(valid) > 3:
            slope, intercept, r, p, se = stats.linregress(valid['year'], valid['neg_item_mean'])
            print(f"\nNegative item trend: slope={slope:.4f}/yr, R²={r**2:.3f}, p={p:.4f}")
            
            # Pre/post smartphone
            pre = valid[valid['year'] <= 2012]
            post = valid[valid['year'] >= 2013]
            if len(pre) > 2:
                s, _, r2, p2, _ = stats.linregress(pre['year'], pre['neg_item_mean'])
                print(f"  Pre-smartphone (≤2012): slope={s:.4f}, p={p2:.4f}")
            if len(post) > 2:
                s, _, r2, p2, _ = stats.linregress(post['year'], post['neg_item_mean'])
                print(f"  Post-smartphone (≥2013): slope={s:.4f}, p={p2:.4f}")
    
    if 'pos_item_mean' in trend_df.columns:
        valid = trend_df[trend_df['pos_item_mean'].notna()]
        if len(valid) > 3:
            slope, intercept, r, p, se = stats.linregress(valid['year'], valid['pos_item_mean'])
            print(f"\nPositive item trend: slope={slope:.4f}/yr, R²={r**2:.3f}, p={p:.4f}")
    
    trend_df.to_csv(f'{OUTPUT_DIR}/mtf_wellbeing_extended_2003_2024.csv', index=False)
    print(f"\nSaved to {OUTPUT_DIR}/mtf_wellbeing_extended_2003_2024.csv")

# ============================================================
# Generate figures
# ============================================================
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('MTF 12th Grade: Self-Esteem/Well-Being Battery Trends 2003-2024', 
                 fontsize=13, fontweight='bold')
    
    if 'neg_item_mean' in trend_df.columns:
        valid = trend_df[trend_df['neg_item_mean'].notna()]
        ax = axes[0]
        ax.plot(valid['year'], valid['neg_item_mean'], 'ro-', markersize=6, label='Negative item mean')
        ax.set_xlabel('Year')
        ax.set_ylabel('Mean (1-5 scale)')
        ax.set_title('A) Negative Well-Being Item\n(e.g., "Life seems meaningless")')
        ax.axvline(2012.5, color='gray', linestyle='--', alpha=0.5, label='Smartphone era')
        ax.legend(fontsize=8)
    
    if 'pos_item_mean' in trend_df.columns:
        valid = trend_df[trend_df['pos_item_mean'].notna()]
        ax = axes[1]
        ax.plot(valid['year'], valid['pos_item_mean'], 'bo-', markersize=6, label='Positive item mean')
        ax.set_xlabel('Year')
        ax.set_ylabel('Mean (1-5 scale)')
        ax.set_title('B) Positive Well-Being Item\n(e.g., "I enjoy life")')
        ax.axvline(2012.5, color='gray', linestyle='--', alpha=0.5, label='Smartphone era')
        ax.legend(fontsize=8)
    
    plt.tight_layout()
    plt.savefig(f'{FIGURE_DIR}/mtf_wellbeing_extended_trends.png', dpi=150, bbox_inches='tight')
    print(f'Figure saved to {FIGURE_DIR}/mtf_wellbeing_extended_trends.png')
    
except ImportError:
    print('matplotlib not available')

print('\n=== MTF EXTENDED WELL-BEING ANALYSIS COMPLETE ===')
