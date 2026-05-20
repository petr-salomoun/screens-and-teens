#!/usr/bin/env python3
"""NHANES cognitive analysis

Loads DSST (CFDDS) and physical activity (PAD680, PAQ706/PAQ710) from NHANES
merges with demographics and fits regression models testing whether sedentary
time predicts DSST score and whether the association differs by age group.

Saves results and figures to analysis/outputs/nhanes_cognitive and analysis/figures/nhanes_cognitive
"""
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

plt.style.use('seaborn-v0_8-whitegrid')
warnings.filterwarnings('ignore')


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'data' / 'raw' / 'nhanes_cognitive'
OUT_DIR = ROOT / 'analysis' / 'outputs' / 'nhanes_cognitive'
FIG_DIR = ROOT / 'analysis' / 'figures' / 'nhanes_cognitive'

OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def read_xpt(path: Path):
    print(f'Reading {path}')
    return pd.read_sas(str(path), format='xport')


def main():
    # Files
    cfq_g = DATA_DIR / 'P_CFQ.xpt'  # 2011-2012 cognitive? named P_CFQ
    cfq_h = DATA_DIR / 'CFQ_H.xpt'  # 2013-2014
    demo_g = DATA_DIR / 'DEMO_G.xpt'
    demo_h = DATA_DIR / 'DEMO_H.xpt'
    paq_g = DATA_DIR / 'PAQ_G.xpt'
    paq_h = DATA_DIR / 'PAQ_H.xpt'

    # Read
    df_cfq_g = read_xpt(cfq_g)
    df_cfq_h = read_xpt(cfq_h)
    df_demo_g = read_xpt(demo_g)
    df_demo_h = read_xpt(demo_h)
    df_paq_g = read_xpt(paq_g)
    df_paq_h = read_xpt(paq_h)

    print('\nCFQ_G columns:', ', '.join(df_cfq_g.columns[:50]))
    print('CFQ_H columns:', ', '.join(df_cfq_h.columns[:50]))

    # Standardize column names to strings
    for df in [df_cfq_g, df_cfq_h, df_demo_g, df_demo_h, df_paq_g, df_paq_h]:
        df.columns = [str(c) for c in df.columns]

    # Keep relevant vars
    # DSST variable documented as CFDDS or CFDDSCORE or CFDDS; check available names
    possible_dsst = ['CFDDS', 'CFDDSTOT', 'CFDDS', 'CFDDSCORE', 'CFDDS_TOT', 'CFDDSCORE']
    dsst_cols_g = [c for c in df_cfq_g.columns if any(p in c for p in possible_dsst)]
    dsst_cols_h = [c for c in df_cfq_h.columns if any(p in c for p in possible_dsst)]
    print('Possible DSST columns found G:', dsst_cols_g)
    print('Possible DSST columns found H:', dsst_cols_h)

    # prefer CFDDS if present
    dsst_col = None
    for name in ['CFDDS', 'CFDDS', 'CFDDSTOT', 'CFDDS_TOT', 'CFDDSCORE']:
        if name in df_cfq_g.columns:
            dsst_col = name
            break
        if name in df_cfq_h.columns:
            dsst_col = name
            break
    # fallback: take first matching
    if dsst_col is None:
        for lst in (dsst_cols_g, dsst_cols_h):
            if lst:
                dsst_col = lst[0]
                break

    if dsst_col is None:
        raise RuntimeError('Could not find DSST column (CFDDS) in CFQ files')

    print(f'Using DSST column: {dsst_col}')

    # Select SEQN and DSST from CFQ files
    df_cfq = pd.concat([
        df_cfq_g[['SEQN', dsst_col]].rename(columns={dsst_col: 'DSST'}),
        df_cfq_h[['SEQN', dsst_col]].rename(columns={dsst_col: 'DSST'})],
        ignore_index=True,
    )

    # Demographics: SEQN, RIDAGEYR, RIAGENDR, DMDEDUC2, INDFMPIR
    demo_cols = ['SEQN', 'RIDAGEYR', 'RIAGENDR', 'DMDEDUC2', 'INDFMPIR']
    df_demo = pd.concat([
        df_demo_g[[c for c in demo_cols if c in df_demo_g.columns]],
        df_demo_h[[c for c in demo_cols if c in df_demo_h.columns]],
    ], ignore_index=True)

    # PAQ: look for PAD680, PAQ706, PAQ710, PAQ715, PAQ706/710
    paq_cols = ['SEQN', 'PAD680', 'PAQ706', 'PAQ710', 'PAQ715', 'PAQ706']
    df_paq = pd.concat([
        df_paq_g[[c for c in paq_cols if c in df_paq_g.columns]],
        df_paq_h[[c for c in paq_cols if c in df_paq_h.columns]],
    ], ignore_index=True)

    # Merge on SEQN
    df = df_cfq.merge(df_demo, on='SEQN', how='left').merge(df_paq, on='SEQN', how='left')

    print(f'Merged dataframe shape: {df.shape}')

    # Create sedentary variable: prefer PAD680 (minutes per day). If missing and PAQ706/PAQ710 present (hours), convert to minutes
    df['sed_min'] = pd.to_numeric(df.get('PAD680'), errors='coerce')
    # If PAQ706/710 present, they may represent hours per day watching TV/computer - sum them where PAD680 is missing
    # Compute PAQ hours sum from available PAQ columns (convert to numeric first)
    paq_candidates = ['PAQ706', 'PAQ710', 'PAQ715']
    available_paq_cols = [c for c in paq_candidates if c in df.columns]
    if available_paq_cols:
        for c in available_paq_cols:
            try:
                # Use .values to ensure array-like input to to_numeric
                df[c] = pd.to_numeric(df[c].values, errors='coerce')
            except Exception:
                # fallback: coerce via astype if possible
                try:
                    df[c] = df[c].astype(float)
                except Exception:
                    df[c] = pd.Series([np.nan] * len(df), index=df.index)
        df['paq_hours_sum'] = df[available_paq_cols].sum(axis=1, skipna=True)
        # if sed_min missing, fill with paq_hours_sum*60
        mask = df['sed_min'].isna() & df['paq_hours_sum'].notna()
        df.loc[mask, 'sed_min'] = df.loc[mask, 'paq_hours_sum'] * 60

    # Keep analytic variables
    analysis_vars = ['SEQN', 'DSST', 'sed_min', 'RIDAGEYR', 'RIAGENDR', 'DMDEDUC2', 'INDFMPIR']
    for v in analysis_vars:
        if v not in df.columns:
            df[v] = np.nan

    df = df[analysis_vars]

    # Drop rows with missing DSST or sed_min
    df['DSST'] = pd.to_numeric(df['DSST'], errors='coerce')
    df['sed_min'] = pd.to_numeric(df['sed_min'], errors='coerce')
    df['RIDAGEYR'] = pd.to_numeric(df['RIDAGEYR'], errors='coerce')

    df_clean = df.dropna(subset=['DSST', 'sed_min', 'RIDAGEYR'])
    print(f'Complete cases (DSST, sed_min, age): {df_clean.shape[0]}')

    # Create age group: youth < 20 (NHANES uses youth definitions) else adult
    df_clean['age_group'] = np.where(df_clean['RIDAGEYR'] < 20, 'youth', 'adult')

    # Covariates: sex (RIAGENDR), education (DMDEDUC2), income (INDFMPIR)
    df_clean['sex'] = df_clean['RIAGENDR']
    df_clean['educ'] = df_clean['DMDEDUC2']
    df_clean['income_pir'] = df_clean['INDFMPIR']

    # Descriptives
    descr = df_clean[['DSST', 'sed_min', 'RIDAGEYR']].describe()
    print('\nDescriptive statistics:')
    print(descr)

    # Correlation
    corr = df_clean[['DSST', 'sed_min']].corr().iloc[0,1]
    print(f'Pearson correlation DSST vs sed_min: {corr:.4f}')

    # Linear model: DSST ~ sed_min + age + sex + educ + income
    # Convert sex to categorical if numeric
    df_clean['sex_cat'] = df_clean['sex'].astype('category')
    df_clean['educ_cat'] = df_clean['educ'].astype('category')

    formula = 'DSST ~ sed_min + RIDAGEYR + C(sex_cat) + C(educ_cat) + income_pir'
    model = smf.ols(formula=formula, data=df_clean).fit()
    print('\nLinear model results:')
    print(model.summary())

    # Test H1: coefficient for sed_min
    coef = model.params.get('sed_min', np.nan)
    pval = model.pvalues.get('sed_min', np.nan)
    print(f"Sedentary minutes coefficient: {coef:.6f}, p-value: {pval:.6g}")

    # Interaction with age group: include interaction term
    df_clean['youth_flag'] = (df_clean['age_group'] == 'youth').astype(int)
    formula_int = 'DSST ~ sed_min * youth_flag + RIDAGEYR + C(sex_cat) + C(educ_cat) + income_pir'
    model_int = smf.ols(formula=formula_int, data=df_clean).fit()
    print('\nInteraction model results (sed_min * youth_flag):')
    print(model_int.summary())

    # Test whether interaction term significant
    inter_name = 'sed_min:youth_flag'
    inter_coef = model_int.params.get(inter_name, np.nan)
    inter_p = model_int.pvalues.get(inter_name, np.nan)
    print(f'Interaction coefficient ({inter_name}): {inter_coef:.6f}, p-value: {inter_p:.6g}')

    # Visualization: scatter plot sed_min vs DSST
    sns.set_style('whitegrid')
    fig1, ax1 = plt.subplots(figsize=(8,6))
    sns.scatterplot(data=df_clean.sample(min(2000, len(df_clean)), random_state=0), x='sed_min', y='DSST', hue='age_group', alpha=0.6, ax=ax1)
    sns.regplot(data=df_clean, x='sed_min', y='DSST', scatter=False, ax=ax1, color='black', line_kws={'linewidth':1})
    ax1.set_xlabel('Sedentary minutes per day')
    ax1.set_ylabel('DSST score')
    ax1.set_title('DSST vs Sedentary Time (NHANES)')
    fig1.tight_layout()
    fig1_path = FIG_DIR / 'dsst_vs_sedentary_scatter.png'
    fig1.savefig(fig1_path, dpi=300)
    print(f'Saved figure: {fig1_path}')

    # Bar chart: mean DSST by sedentary time quartile
    df_clean['sed_q'] = pd.qcut(df_clean['sed_min'], 4, labels=['Q1','Q2','Q3','Q4'])
    means = df_clean.groupby('sed_q')['DSST'].agg(['mean','count','std']).reset_index()
    fig2, ax2 = plt.subplots(figsize=(8,6))
    sns.barplot(data=means, x='sed_q', y='mean', ax=ax2, palette='viridis')
    ax2.set_xlabel('Sedentary time quartile')
    ax2.set_ylabel('Mean DSST score')
    ax2.set_title('Mean DSST by Sedentary Time Quartile')
    for i, row in means.iterrows():
        ax2.text(i, row['mean'], f"{row['mean']:.2f} (n={int(row['count'])})", ha='center', va='bottom')
    fig2.tight_layout()
    fig2_path = FIG_DIR / 'dsst_by_sedentary_quartile.png'
    fig2.savefig(fig2_path, dpi=300)
    print(f'Saved figure: {fig2_path}')

    # Save cleaned data and model summaries
    df_clean.to_csv(OUT_DIR / 'nhanes_cognitive_clean.csv', index=False)
    with open(OUT_DIR / 'model_results.txt', 'w') as f:
        f.write('Linear model summary:\n')
        f.write(model.summary().as_text())
        f.write('\n\nInteraction model summary:\n')
        f.write(model_int.summary().as_text())

    print(f'Saved cleaned data and model summaries to {OUT_DIR}')


if __name__ == '__main__':
    main()
