#!/usr/bin/env python3
"""
NHANES Physical Health Analysis: Screen Time and Metabolic Outcomes
===================================================================

Analyzes relationships between sedentary behavior/screen time and 
physical health outcomes (BMI, metabolic markers) using NHANES 2017-2020 data.

Key Hypotheses:
H1: Higher sedentary time is associated with higher BMI
H2: Higher sedentary time is associated with worse metabolic markers
H3: Associations differ by age group (youth vs adults)
H4: Physical activity moderates screen time effects
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from scipy.stats import pearsonr, spearmanr
import statsmodels.api as sm
import statsmodels.formula.api as smf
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
DATA_DIR = BASE_DIR / "data/raw/nhanes"
OUTPUT_DIR = BASE_DIR / "analysis/outputs/nhanes"
FIGURE_DIR = BASE_DIR / "analysis/figures/nhanes"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_nhanes_data():
    """Load all NHANES XPT files and merge."""
    
    print("Loading NHANES data files...")
    
    # Demographics
    demo = pd.read_sas(DATA_DIR / "P_DEMO.xpt")
    print(f"  Demographics: {len(demo):,} records")
    
    # Physical activity (includes sedentary time)
    paq = pd.read_sas(DATA_DIR / "P_PAQ.xpt")
    print(f"  Physical Activity: {len(paq):,} records")
    
    # Youth physical activity
    paqy = pd.read_sas(DATA_DIR / "P_PAQY.xpt")
    print(f"  Youth Physical Activity: {len(paqy):,} records")
    
    # Body measures (BMI)
    bmx = pd.read_sas(DATA_DIR / "P_BMX.xpt")
    print(f"  Body Measures: {len(bmx):,} records")
    
    # Depression screener
    dpq = pd.read_sas(DATA_DIR / "P_DPQ.xpt")
    print(f"  Depression Screener: {len(dpq):,} records")
    
    # Sleep
    slq = pd.read_sas(DATA_DIR / "P_SLQ.xpt")
    print(f"  Sleep: {len(slq):,} records")
    
    # Laboratory data
    glu = pd.read_sas(DATA_DIR / "P_GLU.xpt")
    print(f"  Glucose: {len(glu):,} records")
    
    ins = pd.read_sas(DATA_DIR / "P_INS.xpt")
    print(f"  Insulin: {len(ins):,} records")
    
    trigly = pd.read_sas(DATA_DIR / "P_TRIGLY.xpt")
    print(f"  Triglycerides/LDL: {len(trigly):,} records")
    
    hdl = pd.read_sas(DATA_DIR / "P_HDL.xpt")
    print(f"  HDL: {len(hdl):,} records")
    
    tchol = pd.read_sas(DATA_DIR / "P_TCHOL.xpt")
    print(f"  Total Cholesterol: {len(tchol):,} records")
    
    hscrp = pd.read_sas(DATA_DIR / "P_HSCRP.xpt")
    print(f"  CRP: {len(hscrp):,} records")
    
    # Merge all files on SEQN
    df = demo.copy()
    df = df.merge(paq, on='SEQN', how='left')
    df = df.merge(paqy, on='SEQN', how='left')
    df = df.merge(bmx, on='SEQN', how='left')
    df = df.merge(dpq, on='SEQN', how='left')
    df = df.merge(slq, on='SEQN', how='left')
    df = df.merge(glu, on='SEQN', how='left')
    df = df.merge(ins, on='SEQN', how='left')
    df = df.merge(trigly, on='SEQN', how='left')
    df = df.merge(hdl, on='SEQN', how='left')
    df = df.merge(tchol, on='SEQN', how='left')
    df = df.merge(hscrp, on='SEQN', how='left')
    
    print(f"\nMerged dataset: {len(df):,} records, {len(df.columns)} columns")
    
    return df


def prepare_variables(df):
    """Create derived variables for analysis."""
    
    print("\nPreparing variables...")
    
    # Demographics
    df['age'] = df['RIDAGEYR']
    df['female'] = (df['RIAGENDR'] == 2).astype(float)
    
    # Race/ethnicity (simplified)
    # 1=Mexican American, 2=Other Hispanic, 3=Non-Hispanic White, 4=Non-Hispanic Black, 6=Non-Hispanic Asian, 7=Other
    df['race_eth'] = df['RIDRETH3'].map({
        1: 'Mexican American',
        2: 'Other Hispanic', 
        3: 'Non-Hispanic White',
        4: 'Non-Hispanic Black',
        6: 'Non-Hispanic Asian',
        7: 'Other/Multi-Racial'
    })
    
    # Age groups
    df['age_group'] = pd.cut(df['age'], 
                             bins=[0, 5, 11, 17, 30, 50, 120],
                             labels=['0-5', '6-11', '12-17', '18-29', '30-49', '50+'])
    
    df['youth'] = (df['age'] <= 17).astype(float)
    df['adolescent'] = ((df['age'] >= 12) & (df['age'] <= 17)).astype(float)
    
    # Sedentary time (PAD680 = minutes of sedentary activity per day)
    # Values: 0-1320 minutes, 7777=Refused, 9999=Don't know
    df['sedentary_min'] = df['PAD680'].replace({7777: np.nan, 9999: np.nan})
    df['sedentary_hours'] = df['sedentary_min'] / 60
    
    # Create sedentary time categories
    df['sedentary_cat'] = pd.cut(df['sedentary_hours'],
                                  bins=[0, 2, 4, 6, 8, 24],
                                  labels=['<2h', '2-4h', '4-6h', '6-8h', '8+h'])
    
    # High sedentary (6+ hours)
    df['high_sedentary'] = (df['sedentary_hours'] >= 6).astype(float)
    
    # Physical activity - vigorous (PAQ605-PAQ660)
    # PAQ605: Vigorous work activity (1=Yes, 2=No)
    # PAD615: Minutes of vigorous work per day
    # PAQ650: Vigorous recreational activities (1=Yes, 2=No)  
    # PAD660: Minutes of vigorous recreation per day
    
    df['vigorous_work'] = (df.get('PAQ605', pd.Series()) == 1).astype(float)
    df['vigorous_rec'] = (df.get('PAQ650', pd.Series()) == 1).astype(float)
    df['any_vigorous'] = ((df['vigorous_work'] == 1) | (df['vigorous_rec'] == 1)).astype(float)
    
    # Moderate activity (PAQ610, PAQ655, PAQ665)
    df['moderate_work'] = (df.get('PAQ610', pd.Series()) == 1).astype(float)
    df['moderate_rec'] = (df.get('PAQ655', pd.Series()) == 1).astype(float)
    df['active_transport'] = (df.get('PAQ665', pd.Series()) == 1).astype(float)
    
    # Physical activity index (simplified)
    df['physically_active'] = (df['any_vigorous'] == 1) | (df['moderate_rec'] == 1)
    df['physically_active'] = df['physically_active'].astype(float)
    
    # Youth physical activity (PAQY)
    # PAQ706 = # days physically active 60+ min in past 7 days
    df['youth_active_days'] = df.get('PAQ706', pd.Series()).replace({77: np.nan, 99: np.nan})
    df['youth_meets_guidelines'] = (df['youth_active_days'] >= 5).astype(float)  # CDC: 5+ days
    
    # Body measures
    df['bmi'] = df['BMXBMI']
    df['waist_circ'] = df['BMXWAIST']
    df['weight'] = df['BMXWT']
    df['height'] = df['BMXHT']
    
    # BMI categories for adults
    df['bmi_cat'] = pd.cut(df['bmi'],
                           bins=[0, 18.5, 25, 30, 100],
                           labels=['Underweight', 'Normal', 'Overweight', 'Obese'])
    
    # Obesity indicator
    df['obese'] = (df['bmi'] >= 30).astype(float)
    df['overweight'] = (df['bmi'] >= 25).astype(float)
    
    # Youth BMI percentile (simplified - using adult cutoffs for now)
    # In proper analysis would use CDC growth charts
    
    # Metabolic markers
    df['fasting_glucose'] = df['LBXGLU']  # mg/dL
    df['insulin'] = df['LBXIN']  # uU/mL
    df['triglycerides'] = df['LBXTR']  # mg/dL
    df['ldl_cholesterol'] = df['LBDLDL']  # mg/dL
    df['hdl_cholesterol'] = df['LBDHDD']  # mg/dL
    df['total_cholesterol'] = df['LBXTC']  # mg/dL
    df['crp'] = df['LBXHSCRP']  # mg/L
    
    # HOMA-IR (insulin resistance)
    # HOMA-IR = (fasting glucose × fasting insulin) / 405
    df['homa_ir'] = (df['fasting_glucose'] * df['insulin']) / 405
    
    # Metabolic syndrome components (simplified)
    # High TG: >=150 mg/dL
    df['high_tg'] = (df['triglycerides'] >= 150).astype(float)
    # Low HDL: <40 (men) or <50 (women)
    df['low_hdl'] = np.where(df['female'] == 1, 
                              df['hdl_cholesterol'] < 50,
                              df['hdl_cholesterol'] < 40).astype(float)
    # High glucose: >=100 mg/dL
    df['high_glucose'] = (df['fasting_glucose'] >= 100).astype(float)
    # High waist circumference
    df['high_waist'] = np.where(df['female'] == 1,
                                 df['waist_circ'] >= 88,
                                 df['waist_circ'] >= 102).astype(float)
    
    # Sleep
    # SLD012 = Sleep hours on weekdays/workdays
    df['sleep_hours'] = df.get('SLD012', pd.Series())
    df['short_sleep'] = (df['sleep_hours'] < 7).astype(float)
    
    # Depression (PHQ-9)
    # DPQ010-DPQ090 are individual items (0-3 scale)
    phq_items = ['DPQ010', 'DPQ020', 'DPQ030', 'DPQ040', 'DPQ050', 
                 'DPQ060', 'DPQ070', 'DPQ080', 'DPQ090']
    for item in phq_items:
        if item in df.columns:
            df[item] = df[item].replace({7: np.nan, 9: np.nan})
    
    df['phq9_score'] = df[[c for c in phq_items if c in df.columns]].sum(axis=1, min_count=9)
    df['depression_moderate'] = (df['phq9_score'] >= 10).astype(float)
    df['depression_any'] = (df['phq9_score'] >= 5).astype(float)
    
    print(f"Variables prepared. Valid sedentary time: {df['sedentary_hours'].notna().sum():,}")
    
    return df


def descriptive_statistics(df):
    """Generate descriptive statistics."""
    
    print("\n" + "="*60)
    print("DESCRIPTIVE STATISTICS")
    print("="*60)
    
    # Overall sample
    print(f"\nTotal sample: N = {len(df):,}")
    print(f"Age range: {df['age'].min():.0f} - {df['age'].max():.0f}")
    print(f"Female: {df['female'].mean()*100:.1f}%")
    
    # By age group
    print("\n--- By Age Group ---")
    age_stats = df.groupby('age_group').agg({
        'SEQN': 'count',
        'female': 'mean',
        'sedentary_hours': ['mean', 'median', 'std'],
        'bmi': ['mean', 'std'],
        'obese': 'mean'
    }).round(2)
    print(age_stats.to_string())
    
    # Screen time distribution
    print("\n--- Sedentary Time Distribution ---")
    print(f"Mean: {df['sedentary_hours'].mean():.1f} hours/day")
    print(f"Median: {df['sedentary_hours'].median():.1f} hours/day")
    print(f"SD: {df['sedentary_hours'].std():.1f}")
    print(f"Range: {df['sedentary_hours'].min():.1f} - {df['sedentary_hours'].max():.1f}")
    
    # Sedentary by category
    print("\n--- Sedentary Time Categories ---")
    sed_cat = df['sedentary_cat'].value_counts(normalize=True).sort_index() * 100
    for cat, pct in sed_cat.items():
        print(f"  {cat}: {pct:.1f}%")
    
    # BMI statistics
    print("\n--- BMI Statistics (Adults 20+) ---")
    adults = df[df['age'] >= 20]
    print(f"Mean BMI: {adults['bmi'].mean():.1f}")
    print(f"Overweight: {adults['overweight'].mean()*100:.1f}%")
    print(f"Obese: {adults['obese'].mean()*100:.1f}%")
    
    # Save summary
    summary = {
        'total_n': len(df),
        'valid_sedentary': df['sedentary_hours'].notna().sum(),
        'valid_bmi': df['bmi'].notna().sum(),
        'mean_sedentary': df['sedentary_hours'].mean(),
        'median_sedentary': df['sedentary_hours'].median(),
        'mean_bmi': df['bmi'].mean(),
        'pct_obese': df['obese'].mean() * 100
    }
    
    return summary


def analyze_sedentary_bmi(df):
    """Analyze relationship between sedentary time and BMI."""
    
    print("\n" + "="*60)
    print("HYPOTHESIS 1: Sedentary Time and BMI")
    print("="*60)
    
    # Filter to valid data
    analysis_df = df[df['sedentary_hours'].notna() & df['bmi'].notna()].copy()
    print(f"\nAnalysis sample: N = {len(analysis_df):,}")
    
    # Correlation
    r, p = pearsonr(analysis_df['sedentary_hours'], analysis_df['bmi'])
    rho, p_rho = spearmanr(analysis_df['sedentary_hours'], analysis_df['bmi'])
    
    print(f"\n--- Correlations ---")
    print(f"Pearson r: {r:.3f} (p = {p:.4f})")
    print(f"Spearman rho: {rho:.3f} (p = {p_rho:.4f})")
    
    # Mean BMI by sedentary category
    print("\n--- Mean BMI by Sedentary Category ---")
    bmi_by_sed = analysis_df.groupby('sedentary_cat')['bmi'].agg(['mean', 'std', 'count'])
    print(bmi_by_sed.to_string())
    
    # Obesity prevalence by sedentary category
    print("\n--- Obesity Prevalence by Sedentary Category ---")
    obesity_by_sed = analysis_df.groupby('sedentary_cat')['obese'].mean() * 100
    for cat, prev in obesity_by_sed.items():
        print(f"  {cat}: {prev:.1f}%")
    
    # Regression analysis (adults 20+)
    adults = analysis_df[analysis_df['age'] >= 20].copy()
    
    # Simple regression
    model1 = smf.ols('bmi ~ sedentary_hours', data=adults).fit()
    print(f"\n--- Simple Regression (Adults, N={len(adults):,}) ---")
    print(f"BMI = {model1.params['Intercept']:.2f} + {model1.params['sedentary_hours']:.3f} * sedentary_hours")
    print(f"R-squared: {model1.rsquared:.4f}")
    print(f"P-value: {model1.pvalues['sedentary_hours']:.4f}")
    
    # Adjusted regression
    model2 = smf.ols('bmi ~ sedentary_hours + age + female + C(race_eth)', data=adults).fit()
    print(f"\n--- Adjusted Regression ---")
    print(f"Sedentary effect: {model2.params['sedentary_hours']:.3f} BMI units per hour")
    print(f"95% CI: ({model2.conf_int().loc['sedentary_hours', 0]:.3f}, {model2.conf_int().loc['sedentary_hours', 1]:.3f})")
    print(f"P-value: {model2.pvalues['sedentary_hours']:.4f}")
    print(f"R-squared: {model2.rsquared:.4f}")
    
    # Logistic regression for obesity
    adults['obese_int'] = adults['obese'].astype(int)
    model3 = smf.logit('obese_int ~ sedentary_hours + age + female', data=adults).fit(disp=0)
    
    or_sed = np.exp(model3.params['sedentary_hours'])
    ci_low = np.exp(model3.conf_int().loc['sedentary_hours', 0])
    ci_high = np.exp(model3.conf_int().loc['sedentary_hours', 1])
    
    print(f"\n--- Logistic Regression: Obesity ---")
    print(f"OR per 1 hour sedentary: {or_sed:.3f}")
    print(f"95% CI: ({ci_low:.3f}, {ci_high:.3f})")
    print(f"P-value: {model3.pvalues['sedentary_hours']:.4f}")
    
    results = {
        'pearson_r': r,
        'pearson_p': p,
        'spearman_rho': rho,
        'linear_beta': model2.params['sedentary_hours'],
        'linear_ci_low': model2.conf_int().loc['sedentary_hours', 0],
        'linear_ci_high': model2.conf_int().loc['sedentary_hours', 1],
        'obesity_or': or_sed,
        'obesity_ci_low': ci_low,
        'obesity_ci_high': ci_high
    }
    
    return results


def analyze_sedentary_metabolic(df):
    """Analyze relationship between sedentary time and metabolic markers."""
    
    print("\n" + "="*60)
    print("HYPOTHESIS 2: Sedentary Time and Metabolic Markers")
    print("="*60)
    
    # Adults with lab data
    adults = df[(df['age'] >= 20) & df['sedentary_hours'].notna()].copy()
    
    metabolic_vars = {
        'fasting_glucose': 'Fasting Glucose (mg/dL)',
        'insulin': 'Insulin (uU/mL)',
        'homa_ir': 'HOMA-IR',
        'triglycerides': 'Triglycerides (mg/dL)',
        'hdl_cholesterol': 'HDL Cholesterol (mg/dL)',
        'total_cholesterol': 'Total Cholesterol (mg/dL)',
        'crp': 'C-Reactive Protein (mg/L)'
    }
    
    results = []
    
    print("\n--- Correlations with Sedentary Time ---")
    for var, label in metabolic_vars.items():
        valid = adults[[var, 'sedentary_hours']].dropna()
        if len(valid) > 100:
            r, p = pearsonr(valid[var], valid['sedentary_hours'])
            print(f"{label}: r = {r:.3f} (p = {p:.4f}, n = {len(valid):,})")
            results.append({'variable': var, 'label': label, 'r': r, 'p': p, 'n': len(valid)})
    
    # Regression for key markers
    print("\n--- Adjusted Associations ---")
    for var in ['homa_ir', 'triglycerides', 'hdl_cholesterol', 'crp']:
        valid = adults[['sedentary_hours', var, 'age', 'female', 'bmi']].dropna()
        if len(valid) > 100:
            # Log transform skewed variables
            if var in ['homa_ir', 'triglycerides', 'crp', 'insulin']:
                valid[f'{var}_log'] = np.log1p(valid[var])
                outcome = f'{var}_log'
            else:
                outcome = var
            
            model = smf.ols(f'{outcome} ~ sedentary_hours + age + female + bmi', data=valid).fit()
            print(f"\n{metabolic_vars[var]}:")
            print(f"  Beta: {model.params['sedentary_hours']:.4f}")
            print(f"  P-value: {model.pvalues['sedentary_hours']:.4f}")
            print(f"  R-squared: {model.rsquared:.4f}")
    
    return results


def analyze_age_differences(df):
    """Analyze whether associations differ by age group."""
    
    print("\n" + "="*60)
    print("HYPOTHESIS 3: Age-Specific Associations")
    print("="*60)
    
    results = []
    
    # Note: NHANES PAD680 (sedentary time) is only asked to adults 18+
    # So we compare younger adults vs older adults
    young_adults = df[(df['age'] >= 18) & (df['age'] <= 35) & 
               df['sedentary_hours'].notna() & df['bmi'].notna()].copy()
    older_adults = df[(df['age'] >= 50) & (df['age'] <= 65) & 
                df['sedentary_hours'].notna() & df['bmi'].notna()].copy()
    
    print(f"\nYoung Adults (18-35): N = {len(young_adults):,}")
    print(f"Older Adults (50-65): N = {len(older_adults):,}")
    
    # Check if we have enough data
    if len(young_adults) < 10 or len(older_adults) < 10:
        print("Insufficient data for age comparison")
        return {'r_youth': np.nan, 'r_adult': np.nan, 'p_diff': np.nan,
                'interaction_effect': np.nan, 'interaction_p': np.nan}
    
    # Correlations by group
    r_young, p_young = pearsonr(young_adults['sedentary_hours'], young_adults['bmi'])
    r_older, p_older = pearsonr(older_adults['sedentary_hours'], older_adults['bmi'])
    
    print(f"\n--- Sedentary-BMI Correlation by Age ---")
    print(f"Young Adults (18-35): r = {r_young:.3f} (p = {p_young:.4f})")
    print(f"Older Adults (50-65): r = {r_older:.3f} (p = {p_older:.4f})")
    
    # Fisher's z-test for difference in correlations
    z_young = np.arctanh(r_young)
    z_older = np.arctanh(r_older)
    se_diff = np.sqrt(1/(len(young_adults)-3) + 1/(len(older_adults)-3))
    z_diff = (z_young - z_older) / se_diff
    p_diff = 2 * (1 - stats.norm.cdf(abs(z_diff)))
    
    print(f"Difference test: z = {z_diff:.2f}, p = {p_diff:.4f}")
    
    # Mean sedentary time by age
    print("\n--- Mean Sedentary Time by Age Group ---")
    for group in ['18-29', '30-49', '50+']:
        subset = df[df['age_group'] == group]
        if len(subset) > 0:
            mean_sed = subset['sedentary_hours'].mean()
            n_valid = subset['sedentary_hours'].notna().sum()
            if n_valid > 0:
                print(f"  {group}: {mean_sed:.1f} hours/day (n={n_valid:,})")
    
    # Regression with age interaction
    valid = df[(df['age'] >= 18) & df['sedentary_hours'].notna() & df['bmi'].notna()].copy()
    valid['age_centered'] = valid['age'] - valid['age'].mean()
    
    model = smf.ols('bmi ~ sedentary_hours * age_centered + female', data=valid).fit()
    
    print(f"\n--- Interaction Model (Age × Sedentary) ---")
    print(f"Main effect (sedentary): {model.params['sedentary_hours']:.4f}")
    print(f"Interaction: {model.params['sedentary_hours:age_centered']:.4f}")
    print(f"Interaction p-value: {model.pvalues['sedentary_hours:age_centered']:.4f}")
    
    results = {
        'r_youth': r_young,
        'r_adult': r_older,
        'p_diff': p_diff,
        'interaction_effect': model.params['sedentary_hours:age_centered'],
        'interaction_p': model.pvalues['sedentary_hours:age_centered']
    }
    
    return results


def analyze_physical_activity_moderation(df):
    """Test whether physical activity moderates sedentary effects."""
    
    print("\n" + "="*60)
    print("HYPOTHESIS 4: Physical Activity as Moderator")
    print("="*60)
    
    adults = df[(df['age'] >= 20) & 
                df['sedentary_hours'].notna() & 
                df['bmi'].notna() &
                df['physically_active'].notna()].copy()
    
    print(f"\nAnalysis sample: N = {len(adults):,}")
    print(f"Physically active: {adults['physically_active'].mean()*100:.1f}%")
    
    # Stratified analysis
    active = adults[adults['physically_active'] == 1]
    inactive = adults[adults['physically_active'] == 0]
    
    print("\n--- Sedentary-BMI Association by Activity Level ---")
    
    r_active, p_active = pearsonr(active['sedentary_hours'], active['bmi'])
    r_inactive, p_inactive = pearsonr(inactive['sedentary_hours'], inactive['bmi'])
    
    print(f"Active: r = {r_active:.3f} (p = {p_active:.4f}, n = {len(active):,})")
    print(f"Inactive: r = {r_inactive:.3f} (p = {p_inactive:.4f}, n = {len(inactive):,})")
    
    # Interaction model
    model = smf.ols('bmi ~ sedentary_hours * physically_active + age + female', data=adults).fit()
    
    print(f"\n--- Interaction Model ---")
    print(f"Sedentary effect (inactive ref): {model.params['sedentary_hours']:.4f}")
    print(f"Interaction: {model.params['sedentary_hours:physically_active']:.4f}")
    print(f"Interaction p-value: {model.pvalues['sedentary_hours:physically_active']:.4f}")
    
    # Simple slopes
    sed_effect_inactive = model.params['sedentary_hours']
    sed_effect_active = model.params['sedentary_hours'] + model.params['sedentary_hours:physically_active']
    
    print(f"\n--- Simple Slopes ---")
    print(f"Sedentary effect when inactive: {sed_effect_inactive:.4f} BMI per hour")
    print(f"Sedentary effect when active: {sed_effect_active:.4f} BMI per hour")
    
    results = {
        'r_active': r_active,
        'r_inactive': r_inactive,
        'interaction': model.params['sedentary_hours:physically_active'],
        'interaction_p': model.pvalues['sedentary_hours:physically_active'],
        'effect_inactive': sed_effect_inactive,
        'effect_active': sed_effect_active
    }
    
    return results


def create_visualizations(df):
    """Create publication-quality figures."""
    
    print("\n" + "="*60)
    print("Creating Visualizations")
    print("="*60)
    
    # Figure 1: Sedentary time by age group
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Panel A: Distribution of sedentary time
    ax = axes[0, 0]
    valid = df[df['sedentary_hours'].notna() & (df['sedentary_hours'] < 20)]
    ax.hist(valid['sedentary_hours'], bins=30, edgecolor='white', alpha=0.7)
    ax.axvline(valid['sedentary_hours'].mean(), color='red', linestyle='--', label=f'Mean: {valid["sedentary_hours"].mean():.1f}h')
    ax.axvline(valid['sedentary_hours'].median(), color='blue', linestyle='--', label=f'Median: {valid["sedentary_hours"].median():.1f}h')
    ax.set_xlabel('Sedentary Time (hours/day)')
    ax.set_ylabel('Frequency')
    ax.set_title('A. Distribution of Sedentary Time')
    ax.legend()
    
    # Panel B: Sedentary time by age group
    ax = axes[0, 1]
    age_means = df.groupby('age_group')['sedentary_hours'].mean()
    age_groups = ['6-11', '12-17', '18-29', '30-49', '50+']
    means = [age_means.get(g, np.nan) for g in age_groups]
    ax.bar(age_groups, means, color='steelblue', edgecolor='white')
    ax.set_xlabel('Age Group')
    ax.set_ylabel('Mean Sedentary Time (hours/day)')
    ax.set_title('B. Sedentary Time by Age Group')
    
    # Panel C: Sedentary time vs BMI scatter
    ax = axes[1, 0]
    valid = df[df['sedentary_hours'].notna() & df['bmi'].notna() & (df['age'] >= 20)].sample(min(5000, len(df)))
    ax.scatter(valid['sedentary_hours'], valid['bmi'], alpha=0.3, s=10)
    # Add trend line
    z = np.polyfit(valid['sedentary_hours'], valid['bmi'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(valid['sedentary_hours'].min(), valid['sedentary_hours'].max(), 100)
    ax.plot(x_line, p(x_line), 'r-', linewidth=2, label='Trend')
    ax.set_xlabel('Sedentary Time (hours/day)')
    ax.set_ylabel('BMI (kg/m²)')
    ax.set_title('C. Sedentary Time vs BMI (Adults)')
    r, _ = pearsonr(valid['sedentary_hours'], valid['bmi'])
    ax.text(0.05, 0.95, f'r = {r:.3f}', transform=ax.transAxes, fontsize=10, va='top')
    
    # Panel D: Obesity prevalence by sedentary category
    ax = axes[1, 1]
    adults = df[(df['age'] >= 20) & df['obese'].notna()]
    obesity_by_sed = adults.groupby('sedentary_cat')['obese'].mean() * 100
    cats = ['<2h', '2-4h', '4-6h', '6-8h', '8+h']
    vals = [obesity_by_sed.get(c, np.nan) for c in cats]
    ax.bar(cats, vals, color='coral', edgecolor='white')
    ax.set_xlabel('Sedentary Time Category')
    ax.set_ylabel('Obesity Prevalence (%)')
    ax.set_title('D. Obesity Prevalence by Sedentary Time')
    
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'fig1_sedentary_bmi_overview.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {FIGURE_DIR / 'fig1_sedentary_bmi_overview.png'}")
    plt.close()
    
    # Figure 2: Metabolic markers
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    adults = df[(df['age'] >= 20)]
    
    metabolic_plots = [
        ('homa_ir', 'HOMA-IR (Insulin Resistance)', axes[0, 0]),
        ('triglycerides', 'Triglycerides (mg/dL)', axes[0, 1]),
        ('hdl_cholesterol', 'HDL Cholesterol (mg/dL)', axes[1, 0]),
        ('crp', 'C-Reactive Protein (mg/L)', axes[1, 1])
    ]
    
    for var, label, ax in metabolic_plots:
        valid = adults[[var, 'sedentary_cat']].dropna()
        if len(valid) > 100:
            cats = ['<2h', '2-4h', '4-6h', '6-8h', '8+h']
            means = [valid[valid['sedentary_cat'] == c][var].mean() for c in cats]
            ax.bar(cats, means, color='teal', edgecolor='white')
            ax.set_xlabel('Sedentary Time Category')
            ax.set_ylabel(label)
            ax.set_title(label.split('(')[0].strip())
    
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'fig2_sedentary_metabolic.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {FIGURE_DIR / 'fig2_sedentary_metabolic.png'}")
    plt.close()
    
    # Figure 3: Age-stratified associations (young vs older adults)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Young adults
    ax = axes[0]
    young_adults = df[(df['age'] >= 18) & (df['age'] <= 35) & df['sedentary_hours'].notna() & df['bmi'].notna()]
    if len(young_adults) > 10:
        ax.scatter(young_adults['sedentary_hours'], young_adults['bmi'], alpha=0.3, s=10)
        z = np.polyfit(young_adults['sedentary_hours'], young_adults['bmi'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(young_adults['sedentary_hours'].min(), young_adults['sedentary_hours'].max(), 100)
        ax.plot(x_line, p(x_line), 'r-', linewidth=2)
        r, _ = pearsonr(young_adults['sedentary_hours'], young_adults['bmi'])
        ax.set_xlabel('Sedentary Time (hours/day)')
        ax.set_ylabel('BMI (kg/m²)')
        ax.set_title(f'Young Adults (18-35 years)\nr = {r:.3f}')
    else:
        ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Young Adults (18-35 years)')
    
    # Older adults
    ax = axes[1]
    older_adults = df[(df['age'] >= 50) & (df['age'] <= 65) & df['sedentary_hours'].notna() & df['bmi'].notna()]
    if len(older_adults) > 10:
        ax.scatter(older_adults['sedentary_hours'], older_adults['bmi'], alpha=0.3, s=10)
        z = np.polyfit(older_adults['sedentary_hours'], older_adults['bmi'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(older_adults['sedentary_hours'].min(), older_adults['sedentary_hours'].max(), 100)
        ax.plot(x_line, p(x_line), 'r-', linewidth=2)
        r, _ = pearsonr(older_adults['sedentary_hours'], older_adults['bmi'])
        ax.set_xlabel('Sedentary Time (hours/day)')
        ax.set_ylabel('BMI (kg/m²)')
        ax.set_title(f'Older Adults (50-65 years)\nr = {r:.3f}')
    else:
        ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Older Adults (50-65 years)')
    
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'fig3_age_stratified.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {FIGURE_DIR / 'fig3_age_stratified.png'}")
    plt.close()
    
    print("Visualizations complete.")


def save_results(all_results, df):
    """Save analysis results to files."""
    
    # Create summary CSV
    summary_df = pd.DataFrame([{
        'hypothesis': 'H1: Sedentary-BMI',
        'correlation_r': all_results['h1']['pearson_r'],
        'linear_beta': all_results['h1']['linear_beta'],
        'linear_ci': f"({all_results['h1']['linear_ci_low']:.3f}, {all_results['h1']['linear_ci_high']:.3f})",
        'obesity_or': all_results['h1']['obesity_or'],
        'obesity_ci': f"({all_results['h1']['obesity_ci_low']:.3f}, {all_results['h1']['obesity_ci_high']:.3f})"
    }, {
        'hypothesis': 'H3: Youth vs Adult',
        'correlation_r': f"Youth: {all_results['h3']['r_youth']:.3f}, Adult: {all_results['h3']['r_adult']:.3f}",
        'linear_beta': all_results['h3']['interaction_effect'],
        'linear_ci': 'N/A',
        'obesity_or': 'N/A',
        'obesity_ci': 'N/A'
    }, {
        'hypothesis': 'H4: PA Moderation',
        'correlation_r': f"Active: {all_results['h4']['r_active']:.3f}, Inactive: {all_results['h4']['r_inactive']:.3f}",
        'linear_beta': all_results['h4']['interaction'],
        'linear_ci': f"p = {all_results['h4']['interaction_p']:.4f}",
        'obesity_or': 'N/A',
        'obesity_ci': 'N/A'
    }])
    
    summary_df.to_csv(OUTPUT_DIR / 'nhanes_hypothesis_results.csv', index=False)
    print(f"\nSaved: {OUTPUT_DIR / 'nhanes_hypothesis_results.csv'}")
    
    # Save descriptive stats
    desc_stats = df.groupby('age_group').agg({
        'SEQN': 'count',
        'sedentary_hours': ['mean', 'std'],
        'bmi': ['mean', 'std'],
        'obese': 'mean',
        'fasting_glucose': 'mean',
        'triglycerides': 'mean'
    }).round(2)
    desc_stats.to_csv(OUTPUT_DIR / 'nhanes_descriptive_stats.csv')
    print(f"Saved: {OUTPUT_DIR / 'nhanes_descriptive_stats.csv'}")


def main():
    """Main analysis function."""
    
    print("="*60)
    print("NHANES Physical Health Analysis")
    print("Screen Time/Sedentary Behavior and Metabolic Outcomes")
    print("="*60)
    
    # Load data
    df = load_nhanes_data()
    
    # Prepare variables
    df = prepare_variables(df)
    
    # Descriptive statistics
    desc_results = descriptive_statistics(df)
    
    # Hypothesis testing
    h1_results = analyze_sedentary_bmi(df)
    h2_results = analyze_sedentary_metabolic(df)
    h3_results = analyze_age_differences(df)
    h4_results = analyze_physical_activity_moderation(df)
    
    # Compile results
    all_results = {
        'descriptive': desc_results,
        'h1': h1_results,
        'h2': h2_results,
        'h3': h3_results,
        'h4': h4_results
    }
    
    # Create visualizations
    create_visualizations(df)
    
    # Save results
    save_results(all_results, df)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print(f"\nResults saved to: {OUTPUT_DIR}")
    print(f"Figures saved to: {FIGURE_DIR}")
    
    return all_results


if __name__ == "__main__":
    results = main()
