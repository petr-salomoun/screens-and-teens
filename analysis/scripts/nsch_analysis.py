#!/usr/bin/env python3
"""
NSCH Multi-Year Analysis: Screen Time and Mental Health Across Development
============================================================================

This script analyzes the National Survey of Children's Health (NSCH) 2019-2024
to examine age-specific patterns of screen time and mental health associations.

Key Features:
- Cross-sectional pooled analysis (pseudo-cohort approach)
- Age-specific associations (ages 0-5, 6-11, 12-17)
- Developmental trajectory modeling
- Effect modification by age, sex, and SES
- Comprehensive visualization with embedded figures

Author: Automated Research System
Date: May 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Paths
BASE_DIR = Path("/home/salomounp/private/AI/science/screentime")
DATA_DIR = BASE_DIR / "data/raw/nsch"
OUTPUT_DIR = BASE_DIR / "analysis/outputs/nsch"
FIGURE_DIR = BASE_DIR / "analysis/figures/nsch"

# Create output directories
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def load_nsch_data():
    """Load and combine NSCH data files across years."""
    
    # Available years with their files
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
            print(f"Loading {year} data from {filename}...")
            try:
                df = pd.read_stata(filepath, convert_categoricals=False)
                df['survey_year'] = year
                all_data.append(df)
                print(f"  Loaded {len(df):,} records")
            except Exception as e:
                print(f"  Error loading {filename}: {e}")
        else:
            print(f"  File not found: {filename}")
    
    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        print(f"\nTotal combined records: {len(combined):,}")
        return combined
    else:
        raise FileNotFoundError("No NSCH data files found")


def explore_variables(df):
    """Explore available variables related to screen time and mental health."""
    
    # Common variable patterns for screen time
    screen_patterns = ['screen', 'tv', 'video', 'computer', 'media', 'device', 
                       'hour', 'time', 'SC_']
    
    # Common variable patterns for mental health
    mh_patterns = ['anxiety', 'depress', 'mental', 'behav', 'emotion', 
                   'K2Q30', 'K2Q31', 'K2Q32', 'K2Q33', 'K2Q34', 'K2Q35',
                   'K7Q30', 'K7Q31', 'K7Q32', 'K7Q33']
    
    # Age/demographic patterns
    demo_patterns = ['age', 'sex', 'race', 'income', 'SC_AGE', 'SC_SEX']
    
    # Find matching columns
    all_cols = df.columns.tolist()
    
    screen_cols = [c for c in all_cols if any(p.lower() in c.lower() for p in screen_patterns)]
    mh_cols = [c for c in all_cols if any(p.lower() in c.lower() for p in mh_patterns)]
    demo_cols = [c for c in all_cols if any(p.lower() in c.lower() for p in demo_patterns)]
    
    print("\n" + "="*60)
    print("VARIABLE EXPLORATION")
    print("="*60)
    
    print(f"\nTotal columns: {len(all_cols)}")
    print(f"Potential screen time columns: {len(screen_cols)}")
    print(f"Potential mental health columns: {len(mh_cols)}")
    print(f"Potential demographic columns: {len(demo_cols)}")
    
    # Save variable lists
    with open(OUTPUT_DIR / "variable_exploration.txt", 'w') as f:
        f.write("NSCH Variable Exploration\n")
        f.write("="*60 + "\n\n")
        
        f.write("SCREEN TIME RELATED:\n")
        for col in sorted(screen_cols):
            f.write(f"  {col}\n")
        
        f.write("\nMENTAL HEALTH RELATED:\n")
        for col in sorted(mh_cols):
            f.write(f"  {col}\n")
        
        f.write("\nDEMOGRAPHIC RELATED:\n")
        for col in sorted(demo_cols):
            f.write(f"  {col}\n")
    
    return screen_cols, mh_cols, demo_cols


def identify_key_variables(df):
    """Identify the key variables for analysis across years."""
    
    # Key variables to look for (NSCH naming conventions)
    key_vars = {
        # Demographics
        'age': ['SC_AGE_YEARS', 'SC_AGE_LT6', 'SC_AGE_6_11', 'SC_AGE_12_17', 
                'AGE3_0_5', 'AGE3_6_11', 'AGE3_12_17', 'AGEYR_CHILD'],
        'sex': ['SC_SEX', 'SEX_0', 'SEX_1_2'],
        'race': ['SC_RACE_R', 'SC_RACER', 'RACE4'],
        'income': ['POVLEV4_1718', 'FPL_I1', 'POVLEV_1718', 'POVLEVEL'],
        
        # Screen time
        'screen_weekday': ['SCREENTIME', 'SCREENTIME_WKD', 'SCRNTIMEW', 
                          'K10Q11', 'HOURS_TV', 'SCRNTIME'],
        'screen_weekend': ['SCREENTIME_WKND', 'SCRNTIMEWKND', 'K10Q12'],
        
        # Mental health outcomes
        'anxiety_current': ['K2Q31A', 'K2Q31_1', 'ANXCURR_1718', 'ANXIETY_CUR'],
        'anxiety_ever': ['K2Q31B', 'K2Q31_2', 'ANXEVER_1718', 'ANXIETY'],
        'depression_current': ['K2Q32A', 'K2Q32_1', 'DEPCURR_1718', 'DEPRES_CUR'],
        'depression_ever': ['K2Q32B', 'K2Q32_2', 'DEPEVER_1718', 'DEPRESSION'],
        'behavior_current': ['K2Q33A', 'K2Q33_1', 'BEHCURR_1718', 'BEHAVIOR_CUR'],
        'behavior_ever': ['K2Q33B', 'K2Q33_2', 'BEHEVER_1718', 'BEHAVIOR'],
        'adhd_current': ['K2Q31A', 'ADDCURR_1718', 'ADHD_CUR'],
        'adhd_ever': ['K2Q31B', 'ADDEVER_1718', 'ADHD'],
        
        # ACEs
        'ace_count': ['ACE_1718', 'ACE1PLUS_1718', 'ACES'],
        
        # Weights
        'weight': ['FWC', 'FWC_1718', 'WEIGHT'],
    }
    
    found_vars = {}
    cols = df.columns.tolist()
    cols_upper = [c.upper() for c in cols]
    
    for category, possibilities in key_vars.items():
        for var in possibilities:
            var_upper = var.upper()
            # Check exact match
            if var in cols:
                found_vars[category] = var
                break
            # Check case-insensitive match
            elif var_upper in cols_upper:
                idx = cols_upper.index(var_upper)
                found_vars[category] = cols[idx]
                break
    
    print("\n" + "="*60)
    print("KEY VARIABLES IDENTIFIED")
    print("="*60)
    for cat, var in found_vars.items():
        print(f"  {cat}: {var}")
    
    # List missing categories
    missing = [cat for cat in key_vars.keys() if cat not in found_vars]
    if missing:
        print(f"\nMissing categories: {missing}")
    
    return found_vars


def analyze_age_specific_patterns(df, var_map):
    """Analyze screen time and mental health patterns by age group."""
    
    print("\n" + "="*60)
    print("AGE-SPECIFIC ANALYSIS")
    print("="*60)
    
    # Try to identify age variable
    age_var = None
    for col in df.columns:
        if 'SC_AGE' in col.upper() and 'YEARS' in col.upper():
            age_var = col
            break
        elif 'AGEYR' in col.upper():
            age_var = col
            break
    
    if age_var is None:
        # Try SC_AGE_YEARS directly
        possible_age = ['SC_AGE_YEARS', 'AGEYR_CHILD', 'SC_AGE']
        for pa in possible_age:
            if pa in df.columns:
                age_var = pa
                break
    
    if age_var is None:
        print("Could not identify age variable")
        return None
    
    print(f"Using age variable: {age_var}")
    
    # Create age groups
    df['age_group'] = pd.cut(df[age_var], 
                             bins=[-1, 5, 11, 17],
                             labels=['0-5', '6-11', '12-17'])
    
    # Summary by age group
    age_summary = df.groupby('age_group').agg({
        age_var: ['count', 'mean', 'std']
    }).round(2)
    
    print("\nSample by age group:")
    print(age_summary)
    
    return df


def main():
    """Main analysis pipeline."""
    
    print("="*60)
    print("NSCH MULTI-YEAR ANALYSIS")
    print("Screen Time and Mental Health Across Development")
    print("="*60)
    
    # Load data
    print("\n[1] LOADING DATA")
    df = load_nsch_data()
    
    # Explore variables
    print("\n[2] EXPLORING VARIABLES")
    screen_cols, mh_cols, demo_cols = explore_variables(df)
    
    # Identify key variables
    print("\n[3] IDENTIFYING KEY VARIABLES")
    var_map = identify_key_variables(df)
    
    # Get column info
    print("\n[4] SAMPLE COLUMN NAMES")
    sample_cols = df.columns[:50].tolist()
    print("First 50 columns:")
    for i, col in enumerate(sample_cols):
        print(f"  {i+1:2d}. {col}")
    
    # Check data types
    print("\n[5] DATA TYPES")
    print(df.dtypes.value_counts())
    
    # Check year distribution
    print("\n[6] YEAR DISTRIBUTION")
    print(df['survey_year'].value_counts().sort_index())
    
    # Look for specific NSCH variables
    print("\n[7] SEARCHING FOR SPECIFIC NSCH VARIABLES")
    
    # Common NSCH 2019+ screen time variables
    screen_candidates = [
        'SCREENTIME', 'K10Q11', 'K10Q12',  # Screen time questions
        'SC_CSHCN', 'SC_K2Q10', 'SC_K2Q11',
        'SCREENTM', 'SCRNTIME', 'SCREENTIME_WKD', 'SCREENTIME_WKND'
    ]
    
    found_screen = []
    for sc in screen_candidates:
        matches = [c for c in df.columns if sc.upper() in c.upper()]
        if matches:
            found_screen.extend(matches)
    
    print(f"Screen time variables found: {list(set(found_screen))}")
    
    # Mental health variables
    mh_candidates = ['K2Q31', 'K2Q32', 'K2Q33', 'K2Q34', 'K2Q35', 'K7Q30']
    
    found_mh = []
    for mh in mh_candidates:
        matches = [c for c in df.columns if mh in c.upper()]
        if matches:
            found_mh.extend(matches)
    
    print(f"Mental health variables found: {list(set(found_mh))}")
    
    # Save summary
    summary = {
        'total_records': len(df),
        'total_variables': len(df.columns),
        'years': df['survey_year'].unique().tolist(),
        'screen_vars': list(set(found_screen)),
        'mh_vars': list(set(found_mh))
    }
    
    # Write summary to file
    with open(OUTPUT_DIR / "data_summary.txt", 'w') as f:
        f.write("NSCH Data Summary\n")
        f.write("="*60 + "\n\n")
        for key, val in summary.items():
            f.write(f"{key}: {val}\n")
    
    print(f"\nSummary saved to {OUTPUT_DIR / 'data_summary.txt'}")
    
    return df, summary


if __name__ == "__main__":
    df, summary = main()
    print("\n" + "="*60)
    print("Initial exploration complete!")
    print("="*60)
