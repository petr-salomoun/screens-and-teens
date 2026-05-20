#!/usr/bin/env python3
"""
YRBSS Comprehensive Analysis: Screen Time and Youth Outcomes
=============================================================

Extends previous YRBSS analyses to cover additional hypotheses:
- Suicide/self-harm
- Cyberbullying
- Substance use
- Risk behaviors
- Physical activity

Uses the analytic_dataset.csv prepared from YRBSS 2023 data.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import statsmodels.formula.api as smf
import warnings
warnings.filterwarnings('ignore')

# Paths
BASE_DIR = Path("/home/salomounp/private/AI/science/screentime")
DATA_FILE = BASE_DIR / "analysis/outputs/analytic_dataset.csv"
OUTPUT_DIR = BASE_DIR / "analysis/outputs/yrbss_comprehensive"
FIGURE_DIR = BASE_DIR / "analysis/figures/yrbss_comprehensive"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """Load and prepare YRBSS analytic dataset."""
    
    print("Loading YRBSS analytic dataset...")
    df = pd.read_csv(DATA_FILE)
    
    # Convert to numeric
    numeric_cols = ['social_media_freq', 'sm_hours_approx', 'age',
                    'sm_intense_binary', 'female_binary', 'lgbq_binary',
                    'any_ace_binary', 'cyberbullied_binary', 'insufficient_sleep_binary',
                    'poor_mh_binary', 'sad_hopeless_binary', 'considered_suicide_binary',
                    'difficulty_concentrating_binary', 'current_alcohol', 'current_marijuana',
                    'current_vaping', 'physically_active', 'attempted_suicide', 'suicide_plan']
    
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Create additional binary variables
    df['suicidal_ideation'] = df['considered_suicide_binary']
    df['suicide_attempt'] = (df['attempted_suicide'] == 1).astype(float) if 'attempted_suicide' in df.columns else np.nan
    df['any_suicidality'] = ((df['considered_suicide_binary'] == 1) | 
                             (df.get('suicide_plan', 0) == 1) |
                             (df.get('attempted_suicide', 0) == 1)).astype(float)
    
    # Substance use binaries
    df['uses_alcohol'] = (df['current_alcohol'] == 1).astype(float) if 'current_alcohol' in df.columns else np.nan
    df['uses_marijuana'] = (df['current_marijuana'] == 1).astype(float) if 'current_marijuana' in df.columns else np.nan
    df['uses_vaping'] = (df['current_vaping'] == 1).astype(float) if 'current_vaping' in df.columns else np.nan
    df['any_substance'] = ((df['uses_alcohol'] == 1) | 
                           (df['uses_marijuana'] == 1) | 
                           (df['uses_vaping'] == 1)).astype(float)
    
    # Screen time categories
    df['sm_cat'] = pd.cut(df['social_media_freq'], 
                          bins=[-1, 1, 3, 5, 8],
                          labels=['None/Low', 'Moderate', 'High', 'Very High'])
    
    print(f"Loaded {len(df):,} records")
    
    return df


def analyze_suicidality(df):
    """Analyze association between screen time and suicidality."""
    
    print("\n" + "="*60)
    print("HYPOTHESIS A3: Screen Time and Suicidality")
    print("="*60)
    
    results = []
    
    # Prevalence by screen time category
    print("\n--- Suicidality Prevalence by Screen Time Category ---")
    outcomes = ['suicidal_ideation', 'any_suicidality']
    
    for outcome in outcomes:
        if outcome in df.columns:
            prev_by_sm = df.groupby('sm_cat')[outcome].agg(['mean', 'count'])
            prev_by_sm['mean'] = prev_by_sm['mean'] * 100
            print(f"\n{outcome}:")
            print(prev_by_sm.to_string())
    
    # Logistic regression: suicidal ideation
    print("\n--- Logistic Regression: Suicidal Ideation ---")
    valid = df[['suicidal_ideation', 'sm_intense_binary', 'female_binary', 'age', 'lgbq_binary', 'any_ace_binary', 'cyberbullied_binary']].dropna()
    
    if len(valid) > 100:
        # Unadjusted
        model1 = smf.logit('suicidal_ideation ~ sm_intense_binary', data=valid).fit(disp=0)
        or1 = np.exp(model1.params['sm_intense_binary'])
        ci1 = np.exp(model1.conf_int().loc['sm_intense_binary'])
        print(f"Unadjusted OR: {or1:.2f} (95% CI: {ci1[0]:.2f}-{ci1[1]:.2f}), p={model1.pvalues['sm_intense_binary']:.4f}")
        
        # Adjusted
        model2 = smf.logit('suicidal_ideation ~ sm_intense_binary + female_binary + age + lgbq_binary + any_ace_binary + cyberbullied_binary', data=valid).fit(disp=0)
        or2 = np.exp(model2.params['sm_intense_binary'])
        ci2 = np.exp(model2.conf_int().loc['sm_intense_binary'])
        print(f"Adjusted OR: {or2:.2f} (95% CI: {ci2[0]:.2f}-{ci2[1]:.2f}), p={model2.pvalues['sm_intense_binary']:.4f}")
        
        results.append({
            'outcome': 'suicidal_ideation',
            'or_unadj': or1,
            'ci_low_unadj': ci1[0],
            'ci_high_unadj': ci1[1],
            'or_adj': or2,
            'ci_low_adj': ci2[0],
            'ci_high_adj': ci2[1],
            'p_adj': model2.pvalues['sm_intense_binary']
        })
    
    # Dose-response
    print("\n--- Dose-Response: Suicidal Ideation by SM Frequency ---")
    dose_response = df.groupby('social_media_freq')['suicidal_ideation'].agg(['mean', 'count']).dropna()
    dose_response['mean'] = dose_response['mean'] * 100
    print(dose_response.to_string())
    
    return pd.DataFrame(results)


def analyze_cyberbullying(df):
    """Analyze cyberbullying as outcome and mediator."""
    
    print("\n" + "="*60)
    print("HYPOTHESIS D1.4: Cyberbullying and Screen Time")
    print("="*60)
    
    results = []
    
    # Cyberbullying prevalence by screen time
    print("\n--- Cyberbullying Prevalence by Screen Time Category ---")
    if 'cyberbullied_binary' in df.columns:
        prev = df.groupby('sm_cat')['cyberbullied_binary'].agg(['mean', 'count'])
        prev['mean'] = prev['mean'] * 100
        print(prev.to_string())
    
    # Logistic regression: cyberbullying
    valid = df[['cyberbullied_binary', 'sm_intense_binary', 'female_binary', 'age']].dropna()
    
    if len(valid) > 100:
        model = smf.logit('cyberbullied_binary ~ sm_intense_binary + female_binary + age', data=valid).fit(disp=0)
        or_sm = np.exp(model.params['sm_intense_binary'])
        ci_sm = np.exp(model.conf_int().loc['sm_intense_binary'])
        print(f"\nOR for intense SM use → cyberbullying: {or_sm:.2f} (95% CI: {ci_sm[0]:.2f}-{ci_sm[1]:.2f})")
        
        results.append({
            'outcome': 'cyberbullied',
            'or': or_sm,
            'ci_low': ci_sm[0],
            'ci_high': ci_sm[1],
            'p': model.pvalues['sm_intense_binary']
        })
    
    # Cyberbullying as mediator for mental health
    print("\n--- Mediation: Does Cyberbullying Mediate SM → Mental Health? ---")
    valid = df[['sad_hopeless_binary', 'sm_intense_binary', 'cyberbullied_binary', 'female_binary', 'age']].dropna()
    
    if len(valid) > 100:
        # Without mediator
        m1 = smf.logit('sad_hopeless_binary ~ sm_intense_binary + female_binary + age', data=valid).fit(disp=0)
        # With mediator
        m2 = smf.logit('sad_hopeless_binary ~ sm_intense_binary + cyberbullied_binary + female_binary + age', data=valid).fit(disp=0)
        
        or1 = np.exp(m1.params['sm_intense_binary'])
        or2 = np.exp(m2.params['sm_intense_binary'])
        
        pct_reduction = ((or1 - or2) / (or1 - 1)) * 100 if or1 > 1 else 0
        
        print(f"OR (SM → sad/hopeless) without mediator: {or1:.2f}")
        print(f"OR (SM → sad/hopeless) with cyberbullying: {or2:.2f}")
        print(f"Reduction in OR: {pct_reduction:.1f}% (suggests partial mediation)")
    
    return pd.DataFrame(results)


def analyze_substance_use(df):
    """Analyze association between screen time and substance use."""
    
    print("\n" + "="*60)
    print("HYPOTHESIS E1: Screen Time and Substance Use")
    print("="*60)
    
    results = []
    
    substances = {
        'uses_alcohol': 'Current Alcohol Use',
        'uses_marijuana': 'Current Marijuana Use',
        'uses_vaping': 'Current Vaping',
        'any_substance': 'Any Substance Use'
    }
    
    for var, label in substances.items():
        if var in df.columns:
            # Prevalence by screen time
            prev = df.groupby('sm_cat')[var].mean() * 100
            print(f"\n{label} by Screen Time:")
            for cat, p in prev.items():
                print(f"  {cat}: {p:.1f}%")
            
            # Logistic regression
            valid = df[[var, 'sm_intense_binary', 'female_binary', 'age']].dropna()
            if len(valid) > 100:
                try:
                    model = smf.logit(f'{var} ~ sm_intense_binary + female_binary + age', data=valid).fit(disp=0)
                    or_sm = np.exp(model.params['sm_intense_binary'])
                    ci_sm = np.exp(model.conf_int().loc['sm_intense_binary'])
                    print(f"  OR (intense SM): {or_sm:.2f} (95% CI: {ci_sm[0]:.2f}-{ci_sm[1]:.2f}), p={model.pvalues['sm_intense_binary']:.4f}")
                    
                    results.append({
                        'outcome': var,
                        'label': label,
                        'or': or_sm,
                        'ci_low': ci_sm[0],
                        'ci_high': ci_sm[1],
                        'p': model.pvalues['sm_intense_binary']
                    })
                except:
                    print(f"  Model failed for {var}")
    
    return pd.DataFrame(results)


def analyze_physical_activity(df):
    """Analyze screen time and physical activity relationship."""
    
    print("\n" + "="*60)
    print("HYPOTHESIS H1.1: Screen Time Displaces Physical Activity")
    print("="*60)
    
    if 'physically_active' not in df.columns:
        print("Physical activity variable not available")
        return pd.DataFrame()
    
    # Prevalence by screen time
    print("\n--- Physical Activity (5+ days/week) by Screen Time ---")
    pa_by_sm = df.groupby('sm_cat')['physically_active'].mean() * 100
    for cat, p in pa_by_sm.items():
        print(f"  {cat}: {p:.1f}%")
    
    # Correlation
    valid = df[['social_media_freq', 'physically_active']].dropna()
    if len(valid) > 100:
        corr = valid['social_media_freq'].corr(valid['physically_active'])
        print(f"\nCorrelation (SM freq vs PA): r = {corr:.3f}")
    
    # Logistic regression
    valid = df[['physically_active', 'sm_intense_binary', 'female_binary', 'age']].dropna()
    if len(valid) > 100:
        model = smf.logit('physically_active ~ sm_intense_binary + female_binary + age', data=valid).fit(disp=0)
        or_sm = np.exp(model.params['sm_intense_binary'])
        ci_sm = np.exp(model.conf_int().loc['sm_intense_binary'])
        print(f"\nOR for intense SM → physical activity: {or_sm:.2f} (95% CI: {ci_sm[0]:.2f}-{ci_sm[1]:.2f})")
        print("(OR < 1 indicates displacement)")
    
    return pd.DataFrame()


def analyze_sex_differences(df):
    """Analyze whether effects differ by sex."""
    
    print("\n" + "="*60)
    print("HYPOTHESIS I3.1: Sex Differences in Screen Time Effects")
    print("="*60)
    
    results = []
    
    # Stratified analysis
    outcomes = ['sad_hopeless_binary', 'suicidal_ideation', 'difficulty_concentrating_binary']
    
    for outcome in outcomes:
        if outcome not in df.columns:
            continue
            
        print(f"\n--- {outcome} ---")
        
        for sex, label in [(1, 'Female'), (0, 'Male')]:
            subset = df[df['female_binary'] == sex]
            valid = subset[[outcome, 'sm_intense_binary', 'age']].dropna()
            
            if len(valid) > 50:
                try:
                    model = smf.logit(f'{outcome} ~ sm_intense_binary + age', data=valid).fit(disp=0)
                    or_sm = np.exp(model.params['sm_intense_binary'])
                    ci_sm = np.exp(model.conf_int().loc['sm_intense_binary'])
                    print(f"  {label}: OR = {or_sm:.2f} (95% CI: {ci_sm[0]:.2f}-{ci_sm[1]:.2f})")
                    
                    results.append({
                        'outcome': outcome,
                        'sex': label,
                        'or': or_sm,
                        'ci_low': ci_sm[0],
                        'ci_high': ci_sm[1]
                    })
                except:
                    pass
    
    # Interaction test
    print("\n--- Interaction Test (Sex × Screen Time) ---")
    valid = df[['sad_hopeless_binary', 'sm_intense_binary', 'female_binary', 'age']].dropna()
    if len(valid) > 100:
        valid['sm_x_female'] = valid['sm_intense_binary'] * valid['female_binary']
        model = smf.logit('sad_hopeless_binary ~ sm_intense_binary + female_binary + sm_x_female + age', data=valid).fit(disp=0)
        
        interaction_or = np.exp(model.params['sm_x_female'])
        interaction_p = model.pvalues['sm_x_female']
        print(f"Interaction OR: {interaction_or:.2f}, p = {interaction_p:.4f}")
        
        if interaction_p < 0.05:
            print("→ Significant sex difference detected")
        else:
            print("→ No significant sex difference")
    
    return pd.DataFrame(results)


def create_summary_figure(df):
    """Create summary visualization."""
    
    print("\n" + "="*60)
    print("Creating Summary Figure")
    print("="*60)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Panel A: Mental health outcomes by SM
    ax = axes[0, 0]
    outcomes = ['sad_hopeless_binary', 'suicidal_ideation', 'difficulty_concentrating_binary']
    outcome_labels = ['Sad/Hopeless', 'Suicidal Ideation', 'Concentration Difficulty']
    sm_cats = ['None/Low', 'Moderate', 'High', 'Very High']
    
    x = np.arange(len(sm_cats))
    width = 0.25
    
    for i, (outcome, label) in enumerate(zip(outcomes, outcome_labels)):
        if outcome in df.columns:
            means = [df[df['sm_cat'] == cat][outcome].mean() * 100 for cat in sm_cats]
            ax.bar(x + i*width, means, width, label=label)
    
    ax.set_xlabel('Social Media Use')
    ax.set_ylabel('Prevalence (%)')
    ax.set_title('A. Mental Health by Screen Time')
    ax.set_xticks(x + width)
    ax.set_xticklabels(sm_cats)
    ax.legend()
    
    # Panel B: Substance use by SM
    ax = axes[0, 1]
    substances = ['uses_alcohol', 'uses_marijuana', 'uses_vaping']
    substance_labels = ['Alcohol', 'Marijuana', 'Vaping']
    
    for i, (sub, label) in enumerate(zip(substances, substance_labels)):
        if sub in df.columns:
            means = [df[df['sm_cat'] == cat][sub].mean() * 100 for cat in sm_cats]
            ax.bar(x + i*width, means, width, label=label)
    
    ax.set_xlabel('Social Media Use')
    ax.set_ylabel('Prevalence (%)')
    ax.set_title('B. Substance Use by Screen Time')
    ax.set_xticks(x + width)
    ax.set_xticklabels(sm_cats)
    ax.legend()
    
    # Panel C: Cyberbullying and suicidality
    ax = axes[1, 0]
    vars_c = ['cyberbullied_binary', 'suicidal_ideation']
    labels_c = ['Cyberbullied', 'Suicidal Ideation']
    
    for i, (var, label) in enumerate(zip(vars_c, labels_c)):
        if var in df.columns:
            means = [df[df['sm_cat'] == cat][var].mean() * 100 for cat in sm_cats]
            ax.bar(x + i*0.35, means, 0.35, label=label)
    
    ax.set_xlabel('Social Media Use')
    ax.set_ylabel('Prevalence (%)')
    ax.set_title('C. Cyberbullying and Suicidality')
    ax.set_xticks(x + 0.175)
    ax.set_xticklabels(sm_cats)
    ax.legend()
    
    # Panel D: Physical activity
    ax = axes[1, 1]
    if 'physically_active' in df.columns:
        means = [df[df['sm_cat'] == cat]['physically_active'].mean() * 100 for cat in sm_cats]
        ax.bar(sm_cats, means, color='green', alpha=0.7)
        ax.set_xlabel('Social Media Use')
        ax.set_ylabel('Physically Active (%)')
        ax.set_title('D. Physical Activity (5+ days/week)')
    
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'yrbss_comprehensive_summary.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {FIGURE_DIR / 'yrbss_comprehensive_summary.png'}")
    plt.close()


def main():
    """Main analysis function."""
    
    print("="*60)
    print("YRBSS COMPREHENSIVE ANALYSIS")
    print("="*60)
    
    # Load data
    df = load_data()
    
    # Run analyses
    suicide_results = analyze_suicidality(df)
    cyberbully_results = analyze_cyberbullying(df)
    substance_results = analyze_substance_use(df)
    pa_results = analyze_physical_activity(df)
    sex_results = analyze_sex_differences(df)
    
    # Create visualizations
    create_summary_figure(df)
    
    # Save results
    all_results = pd.concat([
        suicide_results,
        cyberbully_results,
        substance_results
    ], ignore_index=True)
    
    if len(all_results) > 0:
        all_results.to_csv(OUTPUT_DIR / 'yrbss_comprehensive_results.csv', index=False)
        print(f"\nResults saved to: {OUTPUT_DIR / 'yrbss_comprehensive_results.csv'}")
    
    if len(sex_results) > 0:
        sex_results.to_csv(OUTPUT_DIR / 'yrbss_sex_differences.csv', index=False)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    
    return df


if __name__ == "__main__":
    df = main()
