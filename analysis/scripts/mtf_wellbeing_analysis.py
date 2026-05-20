"""
MTF 2023-2024 Analysis: Youth Well-Being Trends
================================================
Analyzes Monitoring the Future 12th grade data for well-being indicators.
Uses Form 6 data (DS0007) which contains life satisfaction, self-esteem, 
anxiety, and enjoyment of life measures.

Note: Only 2023-2024 have parseable codebooks (EPUB format).
"""

import pandas as pd
import numpy as np
import zipfile
import re
import os

OUTPUT_DIR = '/home/salomounp/private/AI/science/screentime/analysis/outputs/mtf'
FIGURE_DIR = '/home/salomounp/private/AI/science/screentime/analysis/figures/mtf'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

BASE = '/home/salomounp/private/AI/science/screentime/data/raw/mtf/extracted'

def parse_epub_variable_order(epub_path):
    """Extract variable order from EPUB codebook."""
    with zipfile.ZipFile(epub_path) as z:
        opf = z.read('EPUB/package.opf').decode('utf-8')
        all_hrefs = re.findall(r'href="([^"]+\.xhtml)"', opf)
        skip = {'toc.xhtml','cover.xhtml','index.xhtml','variables.xhtml'}
        
        var_order = []
        for href in all_hrefs:
            if href in skip:
                continue
            fname = 'EPUB/' + href
            if fname not in z.namelist():
                continue
            content = z.read(fname).decode('utf-8', errors='ignore')
            m = re.search(r'<h2 id="([^"]+)">([^<]+)</h2>', content)
            if m:
                var_order.append((m.group(1), m.group(2).strip()))
    return var_order

# Target IRNs and their names
TARGET_IRNS = {
    '06840': 'life_satisfaction',  # How satisfied are you with your life as a whole?
    '05820': 'daily_tv',
    '05890': 'daily_active_sports',
    '23710': 'enjoy_life',  # I enjoy life as much as anyone
    '12580': 'do_well_as_others',  # self-esteem
    '12620': 'satisfied_with_myself',  # self-esteem
    '12750': 'life_not_useful',  # reverse coded
    '34350': 'often_feel_anxious',
    '23700': 'life_meaningless',  # reverse coded
    '39150': 'happy_in_school',
    '00030': 'sex',
}

# Parse each year
datasets = {}

for icpsr_num, year in [(39172, 2023), (39444, 2024)]:
    ds7_dir = f'{BASE}/ICPSR_{icpsr_num}/DS0007'
    epub_files = [f for f in os.listdir(ds7_dir) if f.endswith('.epub')]
    data_files = [f for f in os.listdir(ds7_dir) if f.endswith('-Data.txt')]
    
    if not epub_files or not data_files:
        print(f'{year}: Missing files')
        continue
    
    # Parse variable order
    var_order = parse_epub_variable_order(os.path.join(ds7_dir, epub_files[0]))
    
    # Map IRNs to column positions
    col_map = {}
    for i, (v, label) in enumerate(var_order):
        for irn, name in TARGET_IRNS.items():
            if irn + ':' in label:
                col_map[name] = i
                break
        # Also grab ARCHIVE_WT
        if 'ARCHIVE' in label.upper() and 'WT' in label.upper() or 'WEIGHT' in label.upper():
            col_map['weight'] = i
        if '80001' in label:
            col_map['year_var'] = i
    
    print(f'\n{year}: Found columns: {col_map}')
    
    # Load data
    data_path = os.path.join(ds7_dir, data_files[0])
    rows = []
    with open(data_path) as f:
        for line in f:
            fields = line.strip().split()
            rows.append(fields)
    
    print(f'{year}: {len(rows)} respondents, {len(rows[0])} fields')
    
    # Extract relevant columns
    records = []
    for row in rows:
        record = {'year': year}
        for name, col_idx in col_map.items():
            if col_idx < len(row):
                val = row[col_idx]
                try:
                    record[name] = float(val)
                except ValueError:
                    record[name] = np.nan
            else:
                record[name] = np.nan
        records.append(record)
    
    df = pd.DataFrame(records)
    
    # Recode missing (-9 = missing in MTF)
    for col in df.columns:
        if col not in ('year',):
            df.loc[df[col] == -9, col] = np.nan
    
    datasets[year] = df
    print(f'{year}: Sample after loading: {len(df)}')

# Combine
all_data = pd.concat(datasets.values(), ignore_index=True)
print(f'\nCombined: {len(all_data)} respondents')

# ============================================================
# ANALYSIS: Well-being trends 2023 vs 2024
# ============================================================
print('\n' + '='*60)
print('MTF 12TH GRADE WELL-BEING: 2023 vs 2024')
print('='*60)

wellbeing_vars = ['life_satisfaction', 'enjoy_life', 'satisfied_with_myself', 
                  'do_well_as_others', 'often_feel_anxious', 'life_meaningless',
                  'life_not_useful']

# Variable descriptions and coding
var_info = {
    'life_satisfaction': 'How satisfied with life (1=completely dissatisfied ... 7=completely satisfied)',
    'enjoy_life': 'I enjoy life as much as anyone (1=disagree ... 5=agree)',
    'satisfied_with_myself': 'I am satisfied with myself (1=disagree ... 5=agree)',
    'do_well_as_others': 'I do well as others (1=disagree ... 5=agree)',
    'often_feel_anxious': 'I often feel anxious (1=disagree ... 5=agree)',
    'life_meaningless': 'Life often seems meaningless (1=disagree ... 5=agree)',
    'life_not_useful': 'My life is not useful (1=disagree ... 5=agree)',
}

results = []
for var in wellbeing_vars:
    if var not in all_data.columns:
        continue
    for year in [2023, 2024]:
        subset = all_data[(all_data['year'] == year) & all_data[var].notna()]
        if len(subset) == 0:
            continue
        mean_val = subset[var].mean()
        std_val = subset[var].std()
        n = len(subset)
        results.append({
            'variable': var,
            'description': var_info.get(var, ''),
            'year': year,
            'n': n,
            'mean': round(mean_val, 3),
            'std': round(std_val, 3),
        })

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
results_df.to_csv(f'{OUTPUT_DIR}/wellbeing_2023_2024.csv', index=False)

# Statistical tests
from scipy import stats

print('\n--- Statistical Tests (2023 vs 2024) ---')
test_results = []
for var in wellbeing_vars:
    if var not in all_data.columns:
        continue
    d23 = all_data[(all_data['year'] == 2023) & all_data[var].notna()][var]
    d24 = all_data[(all_data['year'] == 2024) & all_data[var].notna()][var]
    if len(d23) == 0 or len(d24) == 0:
        continue
    t, p = stats.ttest_ind(d23, d24)
    d = (d24.mean() - d23.mean()) / np.sqrt((d23.std()**2 + d24.std()**2) / 2)
    print(f'{var:30s}: 2023={d23.mean():.3f}, 2024={d24.mean():.3f}, diff={d24.mean()-d23.mean():+.3f}, d={d:+.3f}, p={p:.4f}')
    test_results.append({
        'variable': var,
        'mean_2023': round(d23.mean(), 3),
        'mean_2024': round(d24.mean(), 3),
        'change': round(d24.mean() - d23.mean(), 3),
        'cohens_d': round(d, 3),
        'p_value': round(p, 4),
    })

test_df = pd.DataFrame(test_results)
test_df.to_csv(f'{OUTPUT_DIR}/wellbeing_change_tests.csv', index=False)

# ============================================================
# ANALYSIS: Daily activities
# ============================================================
print('\n--- Daily Activities ---')
activity_vars = ['daily_tv', 'daily_active_sports']
for var in activity_vars:
    if var not in all_data.columns:
        continue
    for year in [2023, 2024]:
        subset = all_data[(all_data['year'] == year) & all_data[var].notna() & (all_data[var] > 0)]
        print(f'{var} {year}: mean={subset[var].mean():.2f}, n={len(subset)}')

# ============================================================
# ANALYSIS: Sex differences
# ============================================================
print('\n--- Sex Differences in Well-Being ---')
for var in wellbeing_vars:
    if var not in all_data.columns:
        continue
    for sex_val, sex_label in [(1, 'Male'), (2, 'Female')]:
        subset = all_data[(all_data['sex'] == sex_val) & all_data[var].notna()]
        if len(subset) > 0:
            print(f'{var:30s} {sex_label:6s}: mean={subset[var].mean():.3f} (n={len(subset)})')

# ============================================================
# Generate figure
# ============================================================
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('MTF 12th Grade: Well-Being Indicators 2023-2024', fontsize=13, fontweight='bold')

    # Panel A: Mean scores
    ax = axes[0]
    if len(test_df) > 0:
        x = np.arange(len(test_df))
        width = 0.35
        ax.barh(x - width/2, test_df['mean_2023'], width, label='2023', color='steelblue', alpha=0.8)
        ax.barh(x + width/2, test_df['mean_2024'], width, label='2024', color='coral', alpha=0.8)
        ax.set_yticks(x)
        ax.set_yticklabels([v.replace('_', ' ').title() for v in test_df['variable']], fontsize=8)
        ax.set_xlabel('Mean Score')
        ax.legend()
        ax.set_title('A) Well-Being Scores')

    # Panel B: Sex differences (combined years)
    ax = axes[1]
    sex_data = []
    for var in wellbeing_vars:
        if var not in all_data.columns:
            continue
        m = all_data[(all_data['sex'] == 1) & all_data[var].notna()][var].mean()
        f = all_data[(all_data['sex'] == 2) & all_data[var].notna()][var].mean()
        sex_data.append({'var': var.replace('_', ' ').title(), 'male': m, 'female': f})
    
    if sex_data:
        sd_df = pd.DataFrame(sex_data)
        x = np.arange(len(sd_df))
        ax.barh(x - width/2, sd_df['male'], width, label='Male', color='lightblue', alpha=0.8)
        ax.barh(x + width/2, sd_df['female'], width, label='Female', color='lightcoral', alpha=0.8)
        ax.set_yticks(x)
        ax.set_yticklabels(sd_df['var'], fontsize=8)
        ax.set_xlabel('Mean Score')
        ax.legend()
        ax.set_title('B) Sex Differences (2023-2024 Combined)')

    plt.tight_layout()
    plt.savefig(f'{FIGURE_DIR}/mtf_wellbeing_2023_2024.png', dpi=150, bbox_inches='tight')
    print(f'\nFigure saved to {FIGURE_DIR}/mtf_wellbeing_2023_2024.png')
except ImportError:
    print('matplotlib not available')

print('\n=== MTF ANALYSIS COMPLETE ===')
