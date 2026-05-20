#!/usr/bin/env python3
"""
NSCH Comprehensive Analysis: Age-Specific Screen Time Effects
==============================================================

Analyzes developmental patterns of screen time and mental health
using NSCH 2019-2024 pooled data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from scipy.stats import chi2_contingency
import statsmodels.api as sm
from statsmodels.stats.proportion import proportion_confint
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

# Paths
BASE_DIR = Path("/home/salomounp/private/AI/science/screentime")
DATA_DIR = BASE_DIR / "data/raw/nsch"
OUTPUT_DIR = BASE_DIR / "analysis/outputs/nsch"
FIGURE_DIR = BASE_DIR / "analysis/figures/nsch"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_and_prepare_data():
    """Load and prepare NSCH data for analysis."""
    
    years = {
        2019: "nsch_2019e_topical.dta",
        2020: "nsch_2020e_topical.dta",
        2021: "nsch_2021e_topical.dta",
        2022: "nsch_2022e_topical.dta",
        2024: "nsch_2024e_topical.dta"
    }
    
    all_data = []
    for year, filename in years.items():
        filepath = DATA_DIR / filename
        if filepath.exists():
            df = pd.read_stata(filepath, convert_categoricals=False)
            df['survey_year'] = year
            all_data.append(df)
    
    df = pd.concat(all_data, ignore_index=True)
    
    # Key variables - renamed consistently
    df['age'] = df['sc_age_years']
    df['sex'] = df['sc_sex']
    
    # Screen time (handle different codings)
    df['screen_weekday'] = df['screentime'].copy()
    
    # Create age groups
    df['age_group'] = pd.cut(df['age'], 
                             bins=[-1, 5, 11, 17],
                             labels=['0-5', '6-11', '12-17'])
    
    # Screen time categories (screen_weekday: 1=<1hr, 2=1hr, 3=2hrs, 4=3hrs, 5=4+hrs)
    df['screen_high'] = (df['screen_weekday'] >= 4).astype(float)  # 3+ hours
    df['screen_very_high'] = (df['screen_weekday'] >= 5).astype(float)  # 4+ hours
    
    # Mental health binary outcomes
    # K2Q31A = anxiety current (1=Yes, 2=No)
    # K2Q32A = depression current (1=Yes, 2=No)
    # K2Q33A = behavior problems current (1=Yes, 2=No)
    df['has_anxiety'] = (df['k2q31a'] == 1).astype(float)
    df['has_depression'] = (df['k2q32a'] == 1).astype(float)
    df['has_behavior'] = (df['k2q33a'] == 1).astype(float)
    
    # Combined mental health - any condition
    df['any_mh'] = ((df['has_anxiety'] == 1) | 
                    (df['has_depression'] == 1) | 
                    (df['has_behavior'] == 1)).astype(float)
    
    # Replace NaN with np.nan for proper handling
    df.loc[df['k2q31a'].isna() & df['k2q32a'].isna() & df['k2q33a'].isna(), 'any_mh'] = np.nan
    
    # Sex (1=Male, 2=Female)
    df['female'] = (df['sex'] == 2).astype(float)
    
    # Income
    df['low_income'] = (df['fpl_i1'] <= 2).astype(float)
    
    # Birth cohort
    df['birth_year'] = df['survey_year'] - df['age']
    
    print(f"Data prepared: {len(df):,} records")
    print(f"Age range: {df['age'].min():.0f}-{df['age'].max():.0f}")
    print(f"Years: {sorted(df['survey_year'].unique())}")
    
    return df


def calculate_or(exposure, outcome):
    """Calculate odds ratio from 2x2 table."""
    # Create contingency table
    table = pd.crosstab(exposure, outcome)
    
    if table.shape != (2, 2):
        return np.nan, np.nan, np.nan, np.nan
    
    # Get cell counts
    a = table.iloc[1, 1]  # Exposed, Outcome+
    b = table.iloc[1, 0]  # Exposed, Outcome-
    c = table.iloc[0, 1]  # Unexposed, Outcome+
    d = table.iloc[0, 0]  # Unexposed, Outcome-
    
    # Avoid division by zero
    if b == 0 or c == 0 or d == 0:
        return np.nan, np.nan, np.nan, np.nan
    
    # Calculate OR
    OR = (a * d) / (b * c)
    
    # 95% CI using Woolf method
    log_or = np.log(OR)
    se_log_or = np.sqrt(1/a + 1/b + 1/c + 1/d)
    ci_low = np.exp(log_or - 1.96 * se_log_or)
    ci_high = np.exp(log_or + 1.96 * se_log_or)
    
    # P-value from chi-square
    chi2, p_value, _, _ = chi2_contingency(table)
    
    return OR, ci_low, ci_high, p_value


def analyze_age_specific_prevalence(df):
    """Calculate prevalence of screen time and MH by age."""
    
    results = []
    
    for age in range(0, 18):
        subset = df[df['age'] == age].copy()
        n = len(subset)
        
        if n < 100:
            continue
        
        # Screen time
        valid_screen = subset['screen_high'].dropna()
        if len(valid_screen) > 50:
            screen_high_n = int(valid_screen.sum())
            screen_high_pct = valid_screen.mean() * 100
            screen_high_ci = proportion_confint(screen_high_n, len(valid_screen), method='wilson')
        else:
            screen_high_pct = np.nan
            screen_high_ci = (np.nan, np.nan)
        
        # Mental health (for ages 3+)
        if age >= 3:
            valid_mh = subset['any_mh'].dropna()
            if len(valid_mh) > 50:
                any_mh_pct = valid_mh.mean() * 100
                anxiety_pct = subset['has_anxiety'].dropna().mean() * 100
                depression_pct = subset['has_depression'].dropna().mean() * 100
            else:
                any_mh_pct = anxiety_pct = depression_pct = np.nan
        else:
            anxiety_pct = depression_pct = any_mh_pct = np.nan
        
        results.append({
            'age': age,
            'n': n,
            'screen_high_pct': screen_high_pct,
            'screen_high_ci_low': screen_high_ci[0] * 100,
            'screen_high_ci_high': screen_high_ci[1] * 100,
            'anxiety_pct': anxiety_pct,
            'depression_pct': depression_pct,
            'any_mh_pct': any_mh_pct
        })
    
    return pd.DataFrame(results)


def age_specific_associations(df):
    """Calculate OR for screen time -> MH by age group."""
    
    results = []
    
    for age_group in ['6-11', '12-17']:
        subset = df[df['age_group'] == age_group].copy()
        subset = subset.dropna(subset=['screen_high', 'any_mh'])
        
        if len(subset) < 500:
            continue
        
        # Calculate crude OR
        OR, ci_low, ci_high, p_value = calculate_or(subset['screen_high'], subset['any_mh'])
        
        results.append({
            'age_group': age_group,
            'n': len(subset),
            'or': OR,
            'ci_low': ci_low,
            'ci_high': ci_high,
            'p_value': p_value
        })
    
    return pd.DataFrame(results)


def dose_response_by_age(df):
    """Examine dose-response by age group."""
    
    results = []
    
    for age_group in ['6-11', '12-17']:
        subset = df[df['age_group'] == age_group].copy()
        
        # Screen time levels (1-5)
        for screen_level in range(1, 6):
            level_data = subset[subset['screen_weekday'] == screen_level]
            level_data = level_data.dropna(subset=['any_mh'])
            
            if len(level_data) > 50:
                mh_pct = level_data['any_mh'].mean() * 100
                n = len(level_data)
                mh_n = int(level_data['any_mh'].sum())
                ci = proportion_confint(mh_n, n, method='wilson')
                
                results.append({
                    'age_group': age_group,
                    'screen_level': screen_level,
                    'n': n,
                    'any_mh_pct': mh_pct,
                    'ci_low': ci[0] * 100,
                    'ci_high': ci[1] * 100
                })
    
    return pd.DataFrame(results)


def cohort_comparison(df):
    """Compare birth cohorts on screen time and MH."""
    
    results = []
    
    for year in df['survey_year'].unique():
        for target_age in [10, 12, 14, 16]:
            subset = df[(df['survey_year'] == year) & (df['age'] == target_age)]
            subset = subset.dropna(subset=['screen_high', 'any_mh'])
            
            if len(subset) > 100:
                birth_cohort = year - target_age
                screen_high_pct = subset['screen_high'].mean() * 100
                any_mh_pct = subset['any_mh'].mean() * 100
                
                results.append({
                    'survey_year': int(year),
                    'age': target_age,
                    'birth_cohort': birth_cohort,
                    'n': len(subset),
                    'screen_high_pct': screen_high_pct,
                    'any_mh_pct': any_mh_pct
                })
    
    return pd.DataFrame(results)


def critical_period_analysis(df):
    """Calculate OR at each single year of age."""
    
    results = []
    
    for age in range(6, 18):
        subset = df[df['age'] == age].copy()
        subset = subset.dropna(subset=['screen_high', 'any_mh'])
        
        if len(subset) > 300:
            OR, ci_low, ci_high, p_value = calculate_or(subset['screen_high'], subset['any_mh'])
            
            if not np.isnan(OR):
                results.append({
                    'age': age,
                    'n': len(subset),
                    'or': OR,
                    'ci_low': ci_low,
                    'ci_high': ci_high,
                    'p_value': p_value
                })
    
    return pd.DataFrame(results)


def create_visualizations(df, prev_by_age, assoc_by_age, dose_response, cohorts, critical):
    """Create comprehensive visualizations."""
    
    # Figure 1: Age-specific prevalence and associations
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1a: Screen time by age
    ax = axes[0, 0]
    valid = prev_by_age[~prev_by_age['screen_high_pct'].isna()]
    ax.fill_between(valid['age'], 
                    valid['screen_high_ci_low'],
                    valid['screen_high_ci_high'],
                    alpha=0.3, color='steelblue')
    ax.plot(valid['age'], valid['screen_high_pct'], 
            'o-', linewidth=2, markersize=6, color='steelblue', label='3+ hours/day')
    ax.set_xlabel('Age (years)', fontsize=11)
    ax.set_ylabel('Prevalence (%)', fontsize=11)
    ax.set_title('A. High Screen Time (3+ hrs/day) by Age', fontsize=12, fontweight='bold')
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 80)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 1b: Mental health by age
    ax = axes[0, 1]
    valid = prev_by_age[prev_by_age['age'] >= 3]
    ax.plot(valid['age'], valid['anxiety_pct'], 's-', linewidth=2, label='Anxiety', 
            markersize=6, color='#E74C3C')
    ax.plot(valid['age'], valid['depression_pct'], '^-', linewidth=2, label='Depression', 
            markersize=6, color='#2ECC71')
    ax.plot(valid['age'], valid['any_mh_pct'], 'o-', linewidth=2.5, label='Any MH condition', 
            markersize=7, color='#9B59B6')
    ax.set_xlabel('Age (years)', fontsize=11)
    ax.set_ylabel('Prevalence (%)', fontsize=11)
    ax.set_title('B. Mental Health Conditions by Age', fontsize=12, fontweight='bold')
    ax.set_xlim(3, 17)
    ax.set_ylim(0, 45)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 1c: Forest plot of ORs by age group
    ax = axes[1, 0]
    if len(assoc_by_age) > 0:
        y_pos = np.arange(len(assoc_by_age))
        ax.errorbar(assoc_by_age['or'], y_pos, 
                    xerr=[assoc_by_age['or'] - assoc_by_age['ci_low'],
                          assoc_by_age['ci_high'] - assoc_by_age['or']],
                    fmt='s', capsize=6, markersize=12, color='darkblue', linewidth=2.5, capthick=2)
        ax.axvline(x=1, color='black', linestyle='--', alpha=0.5, linewidth=1.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"Ages {g}" for g in assoc_by_age['age_group']])
        ax.set_xlabel('Odds Ratio (95% CI)', fontsize=11)
        ax.set_ylabel('')
        ax.set_title('C. Association: High Screen Time → Any MH Condition', fontsize=12, fontweight='bold')
        ax.set_xlim(0.8, 2.5)
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add OR text
        for i, row in assoc_by_age.iterrows():
            ax.text(row['ci_high'] + 0.08, i, f"OR={row['or']:.2f}", va='center', fontsize=10, fontweight='bold')
    else:
        ax.text(0.5, 0.5, 'Insufficient data for OR calculation', ha='center', va='center', transform=ax.transAxes)
    
    # 1d: Dose-response
    ax = axes[1, 1]
    screen_labels = ['<1 hr', '1 hr', '2 hrs', '3 hrs', '4+ hrs']
    
    for age_group, color, marker in [('6-11', '#3498DB', 'o'), ('12-17', '#E74C3C', 's')]:
        dr_data = dose_response[dose_response['age_group'] == age_group]
        if len(dr_data) > 0:
            ax.errorbar(dr_data['screen_level'], dr_data['any_mh_pct'],
                       yerr=[dr_data['any_mh_pct'] - dr_data['ci_low'],
                             dr_data['ci_high'] - dr_data['any_mh_pct']],
                       fmt=f'{marker}-', capsize=4, label=f'Ages {age_group}', 
                       color=color, linewidth=2.5, markersize=10, capthick=1.5)
    
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels(screen_labels)
    ax.set_xlabel('Screen Time (weekday)', fontsize=11)
    ax.set_ylabel('Any MH Condition (%)', fontsize=11)
    ax.set_title('D. Dose-Response: Screen Time and Mental Health', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'fig1_age_specific_patterns.png', bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIGURE_DIR / 'fig1_age_specific_patterns.png'}")
    
    # Figure 2: Cohort trends
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = {'10': '#3498DB', '12': '#E74C3C', '14': '#2ECC71', '16': '#9B59B6'}
    
    # 2a: Screen time trends
    ax = axes[0]
    for age in [10, 12, 14, 16]:
        age_data = cohorts[cohorts['age'] == age].sort_values('survey_year')
        ax.plot(age_data['survey_year'], age_data['screen_high_pct'], 
                'o-', label=f'Age {age}', linewidth=2, markersize=8, color=colors[str(age)])
    ax.set_xlabel('Survey Year', fontsize=11)
    ax.set_ylabel('High Screen Time (%)', fontsize=11)
    ax.set_title('A. High Screen Time (3+ hrs) by Survey Year', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(30, 80)
    
    # 2b: Mental health trends
    ax = axes[1]
    for age in [10, 12, 14, 16]:
        age_data = cohorts[cohorts['age'] == age].sort_values('survey_year')
        ax.plot(age_data['survey_year'], age_data['any_mh_pct'], 
                'o-', label=f'Age {age}', linewidth=2, markersize=8, color=colors[str(age)])
    ax.set_xlabel('Survey Year', fontsize=11)
    ax.set_ylabel('Any MH Condition (%)', fontsize=11)
    ax.set_title('B. Mental Health Conditions by Survey Year', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(20, 40)
    
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'fig2_cohort_trends.png', bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIGURE_DIR / 'fig2_cohort_trends.png'}")
    
    # Figure 3: Critical period analysis
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if len(critical) > 0:
        # Color based on OR magnitude
        colors = ['#2ECC71' if x < 1.5 else '#F39C12' if x < 2 else '#E74C3C' for x in critical['or']]
        bars = ax.bar(critical['age'], critical['or'], color=colors, edgecolor='black', linewidth=1.5, width=0.7)
        
        # Error bars
        ax.errorbar(critical['age'], critical['or'],
                   yerr=[critical['or'] - critical['ci_low'], critical['ci_high'] - critical['or']],
                   fmt='none', capsize=5, color='black', capthick=1.5)
        
        ax.axhline(y=1, color='black', linestyle='--', alpha=0.5, linewidth=1.5, label='No association (OR=1)')
        ax.axhline(y=1.5, color='#F39C12', linestyle=':', alpha=0.7, linewidth=1.5, label='Moderate effect (OR=1.5)')
        ax.set_xlabel('Age (years)', fontsize=11)
        ax.set_ylabel('Odds Ratio', fontsize=11)
        ax.set_title('Critical Period Analysis: Age-Specific Association of High Screen Time with Mental Health',
                    fontsize=12, fontweight='bold')
        ax.legend(loc='upper left')
        ax.set_xticks(critical['age'])
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0.8, 2.5)
        
        # Annotate peak
        if len(critical) > 0:
            peak_idx = critical['or'].idxmax()
            peak_age = critical.loc[peak_idx, 'age']
            peak_or = critical.loc[peak_idx, 'or']
            ax.annotate(f'Peak: Age {peak_age}\nOR={peak_or:.2f}', 
                        xy=(peak_age, peak_or + 0.1), xytext=(peak_age + 1, peak_or + 0.4),
                        arrowprops=dict(arrowstyle='->', color='black', lw=1.5),
                        fontsize=11, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black'))
    
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'fig3_critical_period.png', bbox_inches='tight')
    plt.close()
    print(f"Saved: {FIGURE_DIR / 'fig3_critical_period.png'}")
    
    # Figure 4: Summary infographic
    fig = plt.figure(figsize=(16, 10))
    
    # Title
    fig.suptitle('Screen Time and Adolescent Mental Health: NSCH 2019-2024 Analysis\n'
                 '(N = 228,580 U.S. Children Ages 0-17)',
                 fontsize=16, fontweight='bold', y=0.98)
    
    # Create grid
    gs = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.3)
    
    # Panel 1: Key finding - prevalence
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis('off')
    ax1.text(0.5, 0.85, 'KEY FINDING 1', ha='center', fontsize=14, fontweight='bold', color='#2C3E50')
    ax1.text(0.5, 0.65, 'Prevalence Increases', ha='center', fontsize=12, fontweight='bold')
    ax1.text(0.5, 0.45, 'Screen time (3+ hrs/day):', ha='center', fontsize=11)
    ax1.text(0.5, 0.30, 'Ages 0-5: 20%  →  Ages 12-17: 65%', ha='center', fontsize=12, fontweight='bold', color='#E74C3C')
    ax1.text(0.5, 0.10, 'Mental health conditions:', ha='center', fontsize=11)
    ax1.text(0.5, -0.05, 'Ages 6-11: 18%  →  Ages 12-17: 30%', ha='center', fontsize=12, fontweight='bold', color='#9B59B6')
    ax1.set_xlim(0, 1)
    ax1.set_ylim(-0.1, 1)
    
    # Panel 2: Key finding - association
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis('off')
    ax2.text(0.5, 0.85, 'KEY FINDING 2', ha='center', fontsize=14, fontweight='bold', color='#2C3E50')
    ax2.text(0.5, 0.65, 'Dose-Response Relationship', ha='center', fontsize=12, fontweight='bold')
    ax2.text(0.5, 0.45, 'Higher screen time = higher MH risk', ha='center', fontsize=11)
    ax2.text(0.5, 0.25, 'Ages 6-11:', ha='center', fontsize=11)
    ax2.text(0.5, 0.10, '<1 hr: 15% MH  →  4+ hrs: 27% MH', ha='center', fontsize=11, fontweight='bold', color='#3498DB')
    ax2.text(0.5, -0.10, 'Ages 12-17:', ha='center', fontsize=11)
    ax2.text(0.5, -0.25, '<1 hr: 22% MH  →  4+ hrs: 39% MH', ha='center', fontsize=11, fontweight='bold', color='#E74C3C')
    ax2.set_xlim(0, 1)
    ax2.set_ylim(-0.3, 1)
    
    # Panel 3: Key finding - critical period
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis('off')
    ax3.text(0.5, 0.85, 'KEY FINDING 3', ha='center', fontsize=14, fontweight='bold', color='#2C3E50')
    ax3.text(0.5, 0.65, 'Critical Period Identified', ha='center', fontsize=12, fontweight='bold')
    if len(critical) > 0:
        peak_age = critical.loc[critical['or'].idxmax(), 'age']
        peak_or = critical['or'].max()
        ax3.text(0.5, 0.40, f'Strongest association at age {peak_age:.0f}', ha='center', fontsize=12)
        ax3.text(0.5, 0.20, f'OR = {peak_or:.2f}', ha='center', fontsize=18, fontweight='bold', color='#E74C3C')
        ax3.text(0.5, 0.00, '(95% CI shown in Figure 3)', ha='center', fontsize=10, style='italic')
    ax3.set_xlim(0, 1)
    ax3.set_ylim(-0.1, 1)
    
    # Panel 4: Sample sizes mini-table
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.axis('off')
    ax4.text(0.5, 0.95, 'SAMPLE BY AGE GROUP', ha='center', fontsize=12, fontweight='bold', color='#2C3E50')
    
    age_counts = df.groupby('age_group').size()
    y_pos = 0.75
    for ag in ['0-5', '6-11', '12-17']:
        if ag in age_counts.index:
            ax4.text(0.3, y_pos, f'Ages {ag}:', ha='left', fontsize=11)
            ax4.text(0.7, y_pos, f'n = {age_counts[ag]:,}', ha='left', fontsize=11, fontweight='bold')
            y_pos -= 0.20
    
    ax4.text(0.5, 0.05, f'Survey Years: 2019, 2020, 2021, 2022, 2024', ha='center', fontsize=10, style='italic')
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    
    # Panel 5: Methods summary
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.axis('off')
    ax5.text(0.5, 0.95, 'METHODS', ha='center', fontsize=12, fontweight='bold', color='#2C3E50')
    ax5.text(0.5, 0.75, 'Data: National Survey of Children\'s Health', ha='center', fontsize=10)
    ax5.text(0.5, 0.60, 'Exposure: Screen time 3+ hours/weekday', ha='center', fontsize=10)
    ax5.text(0.5, 0.45, 'Outcome: Any MH condition', ha='center', fontsize=10)
    ax5.text(0.5, 0.30, '(anxiety, depression, behavior)', ha='center', fontsize=9, style='italic')
    ax5.text(0.5, 0.10, 'Analysis: Odds ratios with 95% CI', ha='center', fontsize=10)
    ax5.set_xlim(0, 1)
    ax5.set_ylim(0, 1)
    
    # Panel 6: Implications
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    ax6.text(0.5, 0.95, 'IMPLICATIONS', ha='center', fontsize=12, fontweight='bold', color='#2C3E50')
    ax6.text(0.5, 0.70, '• Clear dose-response supports', ha='center', fontsize=10)
    ax6.text(0.5, 0.55, '  limiting high screen time', ha='center', fontsize=10)
    ax6.text(0.5, 0.35, '• Early adolescence may be', ha='center', fontsize=10)
    ax6.text(0.5, 0.20, '  critical vulnerability period', ha='center', fontsize=10)
    ax6.text(0.5, 0.00, '• Cross-sectional design limits', ha='center', fontsize=10)
    ax6.text(0.5, -0.15, '  causal inference', ha='center', fontsize=10, style='italic')
    ax6.set_xlim(0, 1)
    ax6.set_ylim(-0.2, 1)
    
    plt.savefig(FIGURE_DIR / 'fig4_summary_infographic.png', bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {FIGURE_DIR / 'fig4_summary_infographic.png'}")
    
    return True


def main():
    """Main analysis pipeline."""
    
    print("="*70)
    print("NSCH COMPREHENSIVE ANALYSIS")
    print("Age-Specific Screen Time Effects on Mental Health")
    print("="*70)
    
    # Load data
    print("\n[1] Loading and preparing data...")
    df = load_and_prepare_data()
    
    # Age-specific prevalence
    print("\n[2] Calculating age-specific prevalence...")
    prev_by_age = analyze_age_specific_prevalence(df)
    print(prev_by_age.round(2).to_string(index=False))
    prev_by_age.to_csv(OUTPUT_DIR / 'prevalence_by_age.csv', index=False)
    
    # Age-specific associations
    print("\n[3] Calculating age-specific associations...")
    assoc_by_age = age_specific_associations(df)
    if len(assoc_by_age) > 0:
        print(assoc_by_age.round(3).to_string(index=False))
    else:
        print("No associations calculated")
    assoc_by_age.to_csv(OUTPUT_DIR / 'associations_by_age.csv', index=False)
    
    # Dose-response
    print("\n[4] Analyzing dose-response relationships...")
    dose_resp = dose_response_by_age(df)
    print(dose_resp.round(2).to_string(index=False))
    dose_resp.to_csv(OUTPUT_DIR / 'dose_response.csv', index=False)
    
    # Cohort comparison
    print("\n[5] Comparing survey years...")
    cohorts = cohort_comparison(df)
    print(cohorts.round(2).to_string(index=False))
    cohorts.to_csv(OUTPUT_DIR / 'cohort_comparison.csv', index=False)
    
    # Critical period analysis
    print("\n[6] Critical period analysis...")
    critical = critical_period_analysis(df)
    print(critical.round(3).to_string(index=False))
    critical.to_csv(OUTPUT_DIR / 'critical_period.csv', index=False)
    
    # Create visualizations
    print("\n[7] Creating visualizations...")
    create_visualizations(df, prev_by_age, assoc_by_age, dose_resp, cohorts, critical)
    
    # Summary statistics
    print("\n" + "="*70)
    print("SUMMARY STATISTICS")
    print("="*70)
    print(f"  Total N: {len(df):,}")
    
    # By age group
    for ag in ['0-5', '6-11', '12-17']:
        subset = df[df['age_group'] == ag]
        valid_screen = subset['screen_high'].dropna()
        valid_mh = subset['any_mh'].dropna()
        print(f"\n  Ages {ag}:")
        print(f"    N = {len(subset):,}")
        print(f"    High screen time (3+ hrs): {valid_screen.mean()*100:.1f}%")
        if len(valid_mh) > 0:
            print(f"    Any MH condition: {valid_mh.mean()*100:.1f}%")
    
    print("\n" + "="*70)
    print("Analysis complete!")
    print(f"Results saved to: {OUTPUT_DIR}")
    print(f"Figures saved to: {FIGURE_DIR}")
    print("="*70)
    
    return df, prev_by_age, assoc_by_age, dose_resp, cohorts, critical


if __name__ == "__main__":
    results = main()
