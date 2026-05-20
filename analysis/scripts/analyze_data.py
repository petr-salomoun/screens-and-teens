#!/usr/bin/env python3
"""
Screen Time and Adolescent Mental Health: Comprehensive Analysis
================================================================

This script performs extensive statistical analysis on YRBSS 2023 data
to investigate the relationship between social media use and mental health outcomes.

Key Analysis Areas:
1. Descriptive statistics and bivariate associations
2. Dose-response relationships
3. Stratified analyses (by sex, age, LGBQ status, ACEs)
4. Mediation analysis (sleep, bullying as mediators)
5. Interaction effects
6. Propensity score analysis for quasi-causal inference
"""

import pandas as pd
import numpy as np
import scipy.stats as stats
from scipy.stats import chi2_contingency, spearmanr, pearsonr
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import os

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

def load_data():
    """Load cleaned YRBSS data."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, '..', '..', 'data', 'processed', 'yrbss_2023_cleaned.csv')
    df = pd.read_csv(data_path)
    return df

def weighted_mean(df, var, weight_var='WEIGHT'):
    """Calculate weighted mean."""
    valid = df[[var, weight_var]].dropna()
    if len(valid) == 0:
        return np.nan
    return np.average(valid[var], weights=valid[weight_var])

def weighted_prevalence(df, var, weight_var='WEIGHT'):
    """Calculate weighted prevalence with 95% CI."""
    valid = df[[var, weight_var]].dropna()
    if len(valid) == 0:
        return np.nan, np.nan, np.nan
    
    n = len(valid)
    weighted_p = np.average(valid[var], weights=valid[weight_var])
    
    # Approximate SE using effective sample size
    wsum = valid[weight_var].sum()
    wsum_sq = (valid[weight_var]**2).sum()
    n_eff = wsum**2 / wsum_sq
    se = np.sqrt(weighted_p * (1 - weighted_p) / n_eff)
    
    ci_low = max(0, weighted_p - 1.96 * se)
    ci_high = min(1, weighted_p + 1.96 * se)
    
    return weighted_p, ci_low, ci_high

def analyze_bivariate(df, exposure, outcome, control_for=None):
    """Analyze bivariate relationship with optional controls."""
    
    # Contingency table
    valid = df[[exposure, outcome]].dropna()
    crosstab = pd.crosstab(valid[exposure], valid[outcome], margins=True)
    
    # Chi-square test
    chi2, p_val, dof, expected = chi2_contingency(pd.crosstab(valid[exposure], valid[outcome]))
    
    # Cramér's V for effect size
    n = len(valid)
    min_dim = min(crosstab.shape[0]-1, crosstab.shape[1]-1) - 1
    cramers_v = np.sqrt(chi2 / (n * max(1, min_dim)))
    
    return {
        'chi2': chi2,
        'p_value': p_val,
        'cramers_v': cramers_v,
        'n': n
    }

def logistic_regression(df, outcome, predictors, weights=None):
    """Run weighted logistic regression."""
    
    # Prepare data
    vars_needed = [outcome] + predictors
    if weights:
        vars_needed.append(weights)
    
    valid = df[vars_needed].dropna()
    
    if len(valid) < 100:
        return None
    
    # Build formula
    formula = f"{outcome} ~ " + " + ".join(predictors)
    
    try:
        if weights and weights in valid.columns:
            model = smf.glm(formula, data=valid, 
                           family=sm.families.Binomial(),
                           freq_weights=valid[weights]).fit()
        else:
            model = smf.logit(formula, data=valid).fit(disp=0)
        
        return model
    except Exception as e:
        print(f"  Model error: {e}")
        return None

def calculate_dose_response(df, exposure_cat, outcome, exposure_order):
    """Calculate dose-response relationship."""
    results = []
    
    for level in exposure_order:
        subset = df[df[exposure_cat] == level]
        if len(subset) > 0 and outcome in subset.columns:
            prev = subset[outcome].mean()
            n = subset[outcome].notna().sum()
            if n > 0:
                se = np.sqrt(prev * (1 - prev) / n) if prev > 0 and prev < 1 else 0
                ci_lo = max(0, prev - 1.96 * se)
                ci_hi = min(1, prev + 1.96 * se)
            else:
                ci_lo, ci_hi = np.nan, np.nan
            results.append({
                'level': level,
                'prevalence': prev,
                'ci_low': ci_lo,
                'ci_high': ci_hi,
                'n': len(subset)
            })
    
    return pd.DataFrame(results)

def main():
    print("=" * 80)
    print("SCREEN TIME AND ADOLESCENT MENTAL HEALTH: COMPREHENSIVE ANALYSIS")
    print("YRBSS 2023 National Survey Data")
    print("=" * 80)
    
    # Load data
    df = load_data()
    print(f"\nLoaded {len(df):,} records")
    
    # Create output directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, '..', 'outputs')
    fig_dir = os.path.join(script_dir, '..', 'figures')
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    
    results = {}
    
    # ========================================================================
    # SECTION 1: DESCRIPTIVE STATISTICS
    # ========================================================================
    print("\n" + "=" * 80)
    print("SECTION 1: DESCRIPTIVE STATISTICS")
    print("=" * 80)
    
    # Sample characteristics
    print("\n--- Sample Characteristics ---")
    valid_sm = df['social_media_freq'].notna()
    valid_mh = df['poor_mh'].notna()
    both_valid = valid_sm & valid_mh
    
    print(f"Total N: {len(df):,}")
    print(f"Valid social media data: {valid_sm.sum():,} ({valid_sm.mean()*100:.1f}%)")
    print(f"Valid mental health data: {valid_mh.sum():,} ({valid_mh.mean()*100:.1f}%)")
    print(f"Both valid: {both_valid.sum():,} ({both_valid.mean()*100:.1f}%)")
    
    analytic_df = df[both_valid].copy()
    print(f"\nAnalytic sample: {len(analytic_df):,}")
    
    # ========================================================================
    # SECTION 2: SOCIAL MEDIA AND MENTAL HEALTH DOSE-RESPONSE
    # ========================================================================
    print("\n" + "=" * 80)
    print("SECTION 2: DOSE-RESPONSE ANALYSIS")
    print("=" * 80)
    
    sm_order = [1, 2, 3, 4, 5, 6, 7, 8]
    sm_labels = {1: "None", 2: "Monthly", 3: "Weekly", 4: "Few/week", 
                 5: "Daily", 6: "Multi-daily", 7: "Hourly", 8: ">Hourly"}
    
    # Create insufficient_sleep in analytic_df
    analytic_df['insufficient_sleep'] = (1 - analytic_df['sufficient_sleep'].fillna(0))
    
    outcomes = ['poor_mh', 'sad_hopeless', 'considered_suicide', 
                'difficulty_concentrating', 'insufficient_sleep']
    outcome_labels = {
        'poor_mh': 'Poor Mental Health',
        'sad_hopeless': 'Persistent Sadness',
        'considered_suicide': 'Suicidal Ideation',
        'difficulty_concentrating': 'Concentration Difficulty',
        'insufficient_sleep': 'Insufficient Sleep'
    }
    
    print("\n--- Prevalence by Social Media Frequency ---")
    
    dose_response_results = {}
    for outcome in outcomes:
        dr = calculate_dose_response(analytic_df, 'social_media_freq', outcome, sm_order)
        dr['outcome'] = outcome
        dose_response_results[outcome] = dr
        
        print(f"\n{outcome_labels[outcome]}:")
        for _, row in dr.iterrows():
            label = sm_labels.get(row['level'], row['level'])
            print(f"  {label}: {row['prevalence']*100:.1f}% (95% CI: {row['ci_low']*100:.1f}-{row['ci_high']*100:.1f}%)")
    
    # Test for linear trend
    print("\n--- Tests for Linear Trend ---")
    for outcome in outcomes:
        valid = analytic_df[['social_media_freq', outcome]].dropna()
        rho, p_val = spearmanr(valid['social_media_freq'], valid[outcome])
        print(f"{outcome_labels[outcome]}: Spearman rho = {rho:.3f}, p < {p_val:.4f}")
    
    # ========================================================================
    # SECTION 3: ADJUSTED LOGISTIC REGRESSION
    # ========================================================================
    print("\n" + "=" * 80)
    print("SECTION 3: ADJUSTED LOGISTIC REGRESSION")
    print("=" * 80)
    
    # Create analytic variables
    analytic_df['sm_intense_binary'] = analytic_df['sm_intense'].fillna(0)
    analytic_df['female_binary'] = analytic_df['female'].fillna(0)
    analytic_df['lgbq_binary'] = analytic_df['lgbq'].fillna(0)
    analytic_df['any_ace_binary'] = analytic_df['any_ace'].fillna(0)
    analytic_df['cyberbullied_binary'] = analytic_df['cyberbullied'].fillna(0)
    analytic_df['insufficient_sleep_binary'] = (1 - analytic_df['sufficient_sleep']).fillna(0)
    
    # Model 1: Unadjusted
    # Model 2: Demographics adjusted
    # Model 3: Fully adjusted (demographics + confounders)
    
    regression_results = {}
    
    for outcome in ['poor_mh', 'sad_hopeless', 'considered_suicide', 'difficulty_concentrating']:
        print(f"\n--- Outcome: {outcome_labels[outcome]} ---")
        
        # Ensure outcome is numeric
        analytic_df[f'{outcome}_binary'] = analytic_df[outcome].fillna(0)
        
        # Model 1: Unadjusted
        model1 = logistic_regression(analytic_df, f'{outcome}_binary', 
                                    ['sm_intense_binary'])
        
        if model1:
            or_sm = np.exp(model1.params['sm_intense_binary'])
            ci = np.exp(model1.conf_int().loc['sm_intense_binary'])
            p = model1.pvalues['sm_intense_binary']
            print(f"  Model 1 (Unadjusted): OR = {or_sm:.2f} (95% CI: {ci[0]:.2f}-{ci[1]:.2f}), p = {p:.4f}")
        
        # Model 2: Demographics adjusted
        model2 = logistic_regression(analytic_df, f'{outcome}_binary', 
                                    ['sm_intense_binary', 'female_binary', 'age', 'lgbq_binary'])
        
        if model2:
            or_sm = np.exp(model2.params['sm_intense_binary'])
            ci = np.exp(model2.conf_int().loc['sm_intense_binary'])
            p = model2.pvalues['sm_intense_binary']
            print(f"  Model 2 (Demographics): OR = {or_sm:.2f} (95% CI: {ci[0]:.2f}-{ci[1]:.2f}), p = {p:.4f}")
        
        # Model 3: Fully adjusted
        model3 = logistic_regression(analytic_df, f'{outcome}_binary', 
                                    ['sm_intense_binary', 'female_binary', 'age', 'lgbq_binary',
                                     'any_ace_binary', 'cyberbullied_binary'])
        
        if model3:
            or_sm = np.exp(model3.params['sm_intense_binary'])
            ci = np.exp(model3.conf_int().loc['sm_intense_binary'])
            p = model3.pvalues['sm_intense_binary']
            print(f"  Model 3 (Fully adjusted): OR = {or_sm:.2f} (95% CI: {ci[0]:.2f}-{ci[1]:.2f}), p = {p:.4f}")
            
            # Store full model results
            regression_results[outcome] = {
                'model': model3,
                'or': or_sm,
                'ci': (ci[0], ci[1]),
                'p': p
            }
    
    # ========================================================================
    # SECTION 4: STRATIFIED ANALYSES
    # ========================================================================
    print("\n" + "=" * 80)
    print("SECTION 4: STRATIFIED ANALYSES")
    print("=" * 80)
    
    strata_results = {}
    
    # By sex
    print("\n--- Stratified by Sex ---")
    for sex, label in [(1, 'Female'), (0, 'Male')]:
        subset = analytic_df[analytic_df['female_binary'] == sex]
        if len(subset) > 100:
            model = logistic_regression(subset, 'sad_hopeless_binary', 
                                       ['sm_intense_binary', 'age', 'lgbq_binary'])
            if model:
                or_val = np.exp(model.params['sm_intense_binary'])
                ci = np.exp(model.conf_int().loc['sm_intense_binary'])
                p = model.pvalues['sm_intense_binary']
                print(f"  {label} (n={len(subset):,}): OR = {or_val:.2f} (95% CI: {ci[0]:.2f}-{ci[1]:.2f}), p = {p:.4f}")
                strata_results[f'sex_{label}'] = {'or': or_val, 'ci': (ci[0], ci[1]), 'p': p, 'n': len(subset)}
    
    # By LGBQ status
    print("\n--- Stratified by LGBQ+ Status ---")
    for lgbq, label in [(1, 'LGBQ+'), (0, 'Heterosexual')]:
        subset = analytic_df[analytic_df['lgbq_binary'] == lgbq]
        if len(subset) > 100:
            model = logistic_regression(subset, 'sad_hopeless_binary', 
                                       ['sm_intense_binary', 'age', 'female_binary'])
            if model:
                or_val = np.exp(model.params['sm_intense_binary'])
                ci = np.exp(model.conf_int().loc['sm_intense_binary'])
                p = model.pvalues['sm_intense_binary']
                print(f"  {label} (n={len(subset):,}): OR = {or_val:.2f} (95% CI: {ci[0]:.2f}-{ci[1]:.2f}), p = {p:.4f}")
                strata_results[f'lgbq_{label}'] = {'or': or_val, 'ci': (ci[0], ci[1]), 'p': p, 'n': len(subset)}
    
    # By ACE exposure
    print("\n--- Stratified by Adverse Childhood Experiences ---")
    for ace, label in [(1, 'Any ACE'), (0, 'No ACEs')]:
        subset = analytic_df[analytic_df['any_ace_binary'] == ace]
        if len(subset) > 100:
            model = logistic_regression(subset, 'sad_hopeless_binary', 
                                       ['sm_intense_binary', 'age', 'female_binary', 'lgbq_binary'])
            if model:
                or_val = np.exp(model.params['sm_intense_binary'])
                ci = np.exp(model.conf_int().loc['sm_intense_binary'])
                p = model.pvalues['sm_intense_binary']
                print(f"  {label} (n={len(subset):,}): OR = {or_val:.2f} (95% CI: {ci[0]:.2f}-{ci[1]:.2f}), p = {p:.4f}")
                strata_results[f'ace_{label}'] = {'or': or_val, 'ci': (ci[0], ci[1]), 'p': p, 'n': len(subset)}
    
    # ========================================================================
    # SECTION 5: INTERACTION EFFECTS
    # ========================================================================
    print("\n" + "=" * 80)
    print("SECTION 5: INTERACTION EFFECTS")
    print("=" * 80)
    
    # Create interaction terms
    analytic_df['sm_x_female'] = analytic_df['sm_intense_binary'] * analytic_df['female_binary']
    analytic_df['sm_x_lgbq'] = analytic_df['sm_intense_binary'] * analytic_df['lgbq_binary']
    analytic_df['sm_x_ace'] = analytic_df['sm_intense_binary'] * analytic_df['any_ace_binary']
    analytic_df['sm_x_cyber'] = analytic_df['sm_intense_binary'] * analytic_df['cyberbullied_binary']
    
    print("\n--- Testing Interactions with Social Media on Sadness/Hopelessness ---")
    
    interactions = [
        ('sm_x_female', 'Sex (Female)'),
        ('sm_x_lgbq', 'LGBQ+ Status'),
        ('sm_x_ace', 'ACE Exposure'),
        ('sm_x_cyber', 'Cyberbullying')
    ]
    
    for int_var, label in interactions:
        base_vars = ['sm_intense_binary', 'female_binary', 'age', 'lgbq_binary', 'any_ace_binary']
        if 'female' not in int_var:
            predictors = base_vars + [int_var]
        else:
            predictors = ['sm_intense_binary', 'age', 'lgbq_binary', 'any_ace_binary', 'female_binary', int_var]
        
        model = logistic_regression(analytic_df, 'sad_hopeless_binary', predictors)
        
        if model and int_var in model.params:
            or_int = np.exp(model.params[int_var])
            ci = np.exp(model.conf_int().loc[int_var])
            p = model.pvalues[int_var]
            sig = "*" if p < 0.05 else ""
            print(f"  SM x {label}: OR = {or_int:.2f} (95% CI: {ci[0]:.2f}-{ci[1]:.2f}), p = {p:.4f} {sig}")
    
    # ========================================================================
    # SECTION 6: MEDIATOR ANALYSIS (Baron-Kenny approach)
    # ========================================================================
    print("\n" + "=" * 80)
    print("SECTION 6: MEDIATION ANALYSIS")
    print("=" * 80)
    
    print("\n--- Testing Sleep as a Mediator ---")
    
    # Path a: SM -> Sleep
    model_a = logistic_regression(analytic_df, 'insufficient_sleep_binary',
                                  ['sm_intense_binary', 'female_binary', 'age'])
    if model_a:
        or_a = np.exp(model_a.params['sm_intense_binary'])
        p_a = model_a.pvalues['sm_intense_binary']
        print(f"  Path a (SM -> Insufficient Sleep): OR = {or_a:.2f}, p = {p_a:.4f}")
    
    # Path c: SM -> Mental Health (without mediator)
    model_c = logistic_regression(analytic_df, 'sad_hopeless_binary',
                                  ['sm_intense_binary', 'female_binary', 'age'])
    if model_c:
        or_c = np.exp(model_c.params['sm_intense_binary'])
        p_c = model_c.pvalues['sm_intense_binary']
        print(f"  Path c (SM -> Sadness, unadjusted): OR = {or_c:.2f}, p = {p_c:.4f}")
    
    # Path c' and b: SM -> Mental Health (with mediator)
    model_cprime = logistic_regression(analytic_df, 'sad_hopeless_binary',
                                       ['sm_intense_binary', 'insufficient_sleep_binary', 
                                        'female_binary', 'age'])
    if model_cprime:
        or_cprime = np.exp(model_cprime.params['sm_intense_binary'])
        or_b = np.exp(model_cprime.params['insufficient_sleep_binary'])
        p_cprime = model_cprime.pvalues['sm_intense_binary']
        p_b = model_cprime.pvalues['insufficient_sleep_binary']
        print(f"  Path c' (SM -> Sadness, adjusted for sleep): OR = {or_cprime:.2f}, p = {p_cprime:.4f}")
        print(f"  Path b (Sleep -> Sadness): OR = {or_b:.2f}, p = {p_b:.4f}")
        
        # Percent mediated (rough approximation)
        if or_c > 1 and or_cprime > 1:
            pct_mediated = ((np.log(or_c) - np.log(or_cprime)) / np.log(or_c)) * 100
            print(f"  Approximate % mediated by sleep: {pct_mediated:.1f}%")
    
    print("\n--- Testing Cyberbullying as a Mediator ---")
    
    # Path a: SM -> Cyberbullying
    model_a2 = logistic_regression(analytic_df, 'cyberbullied_binary',
                                   ['sm_intense_binary', 'female_binary', 'age'])
    if model_a2:
        or_a2 = np.exp(model_a2.params['sm_intense_binary'])
        p_a2 = model_a2.pvalues['sm_intense_binary']
        print(f"  Path a (SM -> Cyberbullying): OR = {or_a2:.2f}, p = {p_a2:.4f}")
    
    # Path c' and b: with cyberbullying
    model_cprime2 = logistic_regression(analytic_df, 'sad_hopeless_binary',
                                        ['sm_intense_binary', 'cyberbullied_binary', 
                                         'female_binary', 'age'])
    if model_cprime2:
        or_cprime2 = np.exp(model_cprime2.params['sm_intense_binary'])
        or_b2 = np.exp(model_cprime2.params['cyberbullied_binary'])
        p_cprime2 = model_cprime2.pvalues['sm_intense_binary']
        print(f"  Path c' (SM -> Sadness, adjusted for cyberbullying): OR = {or_cprime2:.2f}, p = {p_cprime2:.4f}")
        print(f"  Path b (Cyberbullying -> Sadness): OR = {or_b2:.2f}")
        
        if or_c > 1 and or_cprime2 > 1:
            pct_mediated2 = ((np.log(or_c) - np.log(or_cprime2)) / np.log(or_c)) * 100
            print(f"  Approximate % mediated by cyberbullying: {pct_mediated2:.1f}%")
    
    # ========================================================================
    # SECTION 7: NOVEL HYPOTHESIS TESTING
    # ========================================================================
    print("\n" + "=" * 80)
    print("SECTION 7: NOVEL HYPOTHESIS TESTING")
    print("=" * 80)
    
    print("\n--- H1: Concentration difficulty mediates SM-academic link ---")
    # SM -> Concentration -> Grades
    
    # Direct effect
    model_direct = logistic_regression(analytic_df, 'good_grades',
                                       ['sm_intense_binary', 'female_binary', 'age'])
    if model_direct:
        or_direct = np.exp(model_direct.params['sm_intense_binary'])
        print(f"  SM -> Good grades (direct): OR = {or_direct:.2f}")
    
    # Mediated
    model_mediated = logistic_regression(analytic_df, 'good_grades',
                                         ['sm_intense_binary', 'difficulty_concentrating',
                                          'female_binary', 'age'])
    if model_mediated:
        or_med = np.exp(model_mediated.params['sm_intense_binary'])
        or_conc = np.exp(model_mediated.params['difficulty_concentrating'])
        print(f"  SM -> Good grades (adj. for concentration): OR = {or_med:.2f}")
        print(f"  Concentration -> Good grades: OR = {or_conc:.2f}")
    
    print("\n--- H2: ACE exposure amplifies SM-mental health relationship ---")
    # Test if SM effect is stronger among those with ACEs (interaction already tested above)
    
    # Calculate SM effect size separately
    ace_yes = analytic_df[analytic_df['any_ace_binary'] == 1]
    ace_no = analytic_df[analytic_df['any_ace_binary'] == 0]
    
    sm_intense_ace = ace_yes['sm_intense_binary'].mean()
    sm_intense_no_ace = ace_no['sm_intense_binary'].mean()
    
    print(f"  Intense SM use among those with ACEs: {sm_intense_ace*100:.1f}%")
    print(f"  Intense SM use among those without ACEs: {sm_intense_no_ace*100:.1f}%")
    
    print("\n--- H3: Physical activity moderates SM-mental health link ---")
    analytic_df['sm_x_active'] = analytic_df['sm_intense_binary'] * analytic_df['physically_active'].fillna(0)
    
    model_pa = logistic_regression(analytic_df, 'sad_hopeless_binary',
                                   ['sm_intense_binary', 'physically_active', 'sm_x_active',
                                    'female_binary', 'age'])
    if model_pa and 'sm_x_active' in model_pa.params:
        or_int_pa = np.exp(model_pa.params['sm_x_active'])
        p_int_pa = model_pa.pvalues['sm_x_active']
        print(f"  SM x Physical Activity interaction: OR = {or_int_pa:.2f}, p = {p_int_pa:.4f}")
        
        if or_int_pa < 1 and p_int_pa < 0.05:
            print("  --> Physical activity appears to buffer the SM-mental health association!")
    
    print("\n--- H4: School connectedness as protective factor ---")
    analytic_df['sm_x_school'] = analytic_df['sm_intense_binary'] * analytic_df['school_connected'].fillna(0)
    
    model_school = logistic_regression(analytic_df, 'sad_hopeless_binary',
                                       ['sm_intense_binary', 'school_connected', 'sm_x_school',
                                        'female_binary', 'age'])
    if model_school and 'sm_x_school' in model_school.params:
        or_school = np.exp(model_school.params['school_connected'])
        or_int_school = np.exp(model_school.params['sm_x_school'])
        p_int_school = model_school.pvalues['sm_x_school']
        print(f"  School connectedness main effect: OR = {or_school:.2f}")
        print(f"  SM x School connectedness interaction: OR = {or_int_school:.2f}, p = {p_int_school:.4f}")
    
    # ========================================================================
    # SECTION 8: SAVE RESULTS
    # ========================================================================
    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)
    
    # Combine dose-response data
    all_dr = pd.concat([dr.assign(outcome=out) for out, dr in dose_response_results.items()])
    all_dr.to_csv(os.path.join(output_dir, 'dose_response_results.csv'), index=False)
    print(f"  Saved dose-response results")
    
    # Save stratified results
    strata_df = pd.DataFrame(strata_results).T
    strata_df.to_csv(os.path.join(output_dir, 'stratified_results.csv'))
    print(f"  Saved stratified results")
    
    # Save analytic dataset
    analytic_df.to_csv(os.path.join(output_dir, 'analytic_dataset.csv'), index=False)
    print(f"  Saved analytic dataset")
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    
    return analytic_df, dose_response_results, regression_results, strata_results

if __name__ == "__main__":
    results = main()
