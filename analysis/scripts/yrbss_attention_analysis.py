#!/usr/bin/env python3
"""YRBS Attention Analysis

Loads the analytic dataset and performs logistic regression analyses testing
associations between intense social media use and several mental health /
attention outcomes, plus frequency-specific analyses and interactions.

Saves results and figures to the outputs folders.
"""
import os
import sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def or_ci_from_result(res, term):
    coef = res.params.get(term)
    se = res.bse.get(term)
    if coef is None:
        return (np.nan, np.nan, np.nan)
    ci = res.conf_int().loc[term]
    or_ = np.exp(coef)
    ci_lo = np.exp(ci[0])
    ci_hi = np.exp(ci[1])
    return (or_, ci_lo, ci_hi)


def run():
    root = '/home/salomounp/private/AI/science/screentime'
    data_path = os.path.join(root, 'analysis/outputs/analytic_dataset.csv')
    out_dir = os.path.join(root, 'analysis/outputs/attention_analysis')
    fig_dir = os.path.join(root, 'analysis/figures/attention')
    ensure_dir(out_dir)
    ensure_dir(fig_dir)

    print('Loading dataset:', data_path)
    df = pd.read_csv(data_path, dtype=str)

    # Convert relevant columns to numeric where appropriate
    numeric_cols = ['social_media_freq', 'sm_hours_approx', 'age',
                    'sm_intense_binary', 'female_binary', 'lgbq_binary',
                    'any_ace_binary', 'cyberbullied_binary', 'insufficient_sleep_binary',
                    'difficulty_concentrating_binary', 'sad_hopeless_binary',
                    'poor_mh_binary', 'considered_suicide_binary']
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    # Covariates to use in adjusted models
    covariates = ['female_binary', 'lgbq_binary', 'any_ace_binary',
                  'cyberbullied_binary', 'insufficient_sleep_binary', 'age', 'sm_hours_approx']
    covariates = [c for c in covariates if c in df.columns]

    # H5: Compare ORs of sm_intense_binary with four outcomes
    outcomes = ['difficulty_concentrating_binary', 'sad_hopeless_binary',
                'poor_mh_binary', 'considered_suicide_binary']
    h5_results = []
    h5_text = []
    for outcome in outcomes:
        if outcome not in df.columns:
            print('Missing column:', outcome)
            continue
        cols = ['sm_intense_binary'] + covariates + [outcome]
        d = df[cols].dropna()
        if d.shape[0] == 0:
            print('No data for', outcome)
            continue
        formula = f"{outcome} ~ sm_intense_binary"
        if covariates:
            formula += ' + ' + ' + '.join(covariates)
        try:
            res = smf.logit(formula, data=d).fit(disp=False)
        except Exception as e:
            print('Model failed for', outcome, e)
            continue
        or_, lo, hi = or_ci_from_result(res, 'sm_intense_binary')
        h5_results.append({'outcome': outcome, 'or': or_, 'ci_lo': lo, 'ci_hi': hi, 'n': d.shape[0]})
        h5_text.append(f"Outcome: {outcome}\n{res.summary()}\n\nOR(sm_intense_binary)={or_:.3f} 95%CI=({lo:.3f},{hi:.3f})\n")

    # Save H5 results
    h5_df = pd.DataFrame(h5_results)
    h5_csv = os.path.join(out_dir, 'h5_or_results.csv')
    h5_df.to_csv(h5_csv, index=False)
    print('\nH5 results saved to', h5_csv)

    # Forest plot for H5
    if not h5_df.empty:
        plt.figure(figsize=(6, 3 + 0.6 * len(h5_df)))
        sns.set_style('whitegrid')
        y = np.arange(len(h5_df))
        plt.errorbar(h5_df['or'], y, xerr=[h5_df['or'] - h5_df['ci_lo'], h5_df['ci_hi'] - h5_df['or']], fmt='o')
        plt.yticks(y, h5_df['outcome'])
        plt.axvline(1, color='grey', linestyle='--')
        plt.xlabel('Odds Ratio (sm_intense_binary)')
        plt.title('H5: OR of intense social media use for outcomes')
        plt.tight_layout()
        figpath = os.path.join(fig_dir, 'h5_forest_sm_intense.png')
        plt.savefig(figpath, dpi=150)
        plt.close()
        print('H5 forest plot saved to', figpath)

    # Save full model summaries
    full_text_path = os.path.join(out_dir, 'h5_model_summaries.txt')
    with open(full_text_path, 'w') as f:
        f.write('\n\n'.join(h5_text))
    print('H5 model summaries saved to', full_text_path)

    # H6: concentration difficulties by social_media_freq (1-8)
    freq_col = 'social_media_freq'
    outcome = 'difficulty_concentrating_binary'
    if freq_col not in df.columns or outcome not in df.columns:
        print('Missing columns for H6')
    else:
        sub = df[[freq_col, outcome] + covariates].copy()
        sub[freq_col] = pd.to_numeric(sub[freq_col], errors='coerce')
        sub = sub.dropna(subset=[freq_col, outcome])
        # Prevalence at each level
        preval = sub.groupby(freq_col)[outcome].agg(['mean', 'count']).reset_index()
        preval.columns = [freq_col, 'prevalence', 'n']
        preval_path = os.path.join(out_dir, 'h6_prevalence_by_freq.csv')
        preval.to_csv(preval_path, index=False)
        print('\nH6 prevalence by social_media_freq saved to', preval_path)

        # OR at each level: categorical predictor with reference 1
        sub = sub.dropna()
        sub[freq_col] = sub[freq_col].astype(int)
        sub = sub[sub[freq_col].between(1, 8)]
        sub[f'{freq_col}_cat'] = sub[freq_col].astype('category')
        # Ensure reference is 1 (use integer categories)
        sub[f'{freq_col}_cat'] = sub[f'{freq_col}_cat'].cat.reorder_categories(list(range(1,9)))
        # Use C(social_media_freq_cat) in formula
        formula = f"{outcome} ~ C({freq_col}_cat)"
        if covariates:
            formula += ' + ' + ' + '.join(covariates)
        try:
            res_freq = smf.logit(formula, data=sub).fit(disp=False)
            # extract ORs for each level vs ref
            params = res_freq.params
            conf = res_freq.conf_int()
            rows = []
            for lvl in sorted(sub[freq_col].unique()):
                term = f"C({freq_col}_cat)[T.{lvl}]"
                if term in params.index:
                    coef = params[term]
                    ci = conf.loc[term]
                    rows.append({'freq': int(lvl), 'or': np.exp(coef), 'ci_lo': np.exp(ci[0]), 'ci_hi': np.exp(ci[1])})
                else:
                    # reference level
                    rows.append({'freq': int(lvl), 'or': 1.0, 'ci_lo': 1.0, 'ci_hi': 1.0})
            freq_or_df = pd.DataFrame(rows)
            freq_or_path = os.path.join(out_dir, 'h6_or_by_freq.csv')
            freq_or_df.to_csv(freq_or_path, index=False)
            print('H6 OR by frequency saved to', freq_or_path)
        except Exception as e:
            print('H6 frequency model failed:', e)

        # Test disproportionate jump: compare 7-8 vs 5-6
        sub2 = sub[sub[freq_col].isin([5,6,7,8])].copy()
        sub2['sm_group'] = sub2[freq_col].apply(lambda x: '5-6' if x in [5,6] else '7-8')
        sub2['sm_group'] = pd.Categorical(sub2['sm_group'], categories=['5-6','7-8'])
        formula = f"{outcome} ~ C(sm_group)"
        if covariates:
            formula += ' + ' + ' + '.join(covariates)
        try:
            res_jump = smf.logit(formula, data=sub2.dropna()).fit(disp=False)
            coef_term = 'C(sm_group)[T.7-8]'
            jump_or, jump_lo, jump_hi = (np.nan, np.nan, np.nan)
            if coef_term in res_jump.params.index:
                jump_or = np.exp(res_jump.params[coef_term])
                ci = res_jump.conf_int().loc[coef_term]
                jump_lo = np.exp(ci[0]); jump_hi = np.exp(ci[1])
            jump_text = f"H6 jump test (7-8 vs 5-6): OR={jump_or} 95%CI=({jump_lo},{jump_hi})\n{res_jump.summary()}"
            print('\n' + jump_text)
            with open(os.path.join(out_dir, 'h6_jump_test.txt'), 'w') as f:
                f.write(jump_text)
        except Exception as e:
            print('H6 jump test failed:', e)

        # Plot prevalence by freq
        plt.figure(figsize=(8,4))
        sns.barplot(data=preval, x=freq_col, y='prevalence', color='C0')
        plt.ylim(0, preval['prevalence'].max() * 1.1)
        plt.ylabel('Prevalence of concentration difficulties')
        plt.title('Prevalence by social_media_freq')
        plt.tight_layout()
        ppath = os.path.join(fig_dir, 'h6_prevalence_by_freq.png')
        plt.savefig(ppath, dpi=150)
        plt.close()
        print('H6 prevalence figure saved to', ppath)

    # Interaction tests for concentration difficulties
    interactions_text = []
    if outcome in df.columns and 'social_media_freq' in df.columns:
        di = df[[outcome, 'social_media_freq', 'female_binary', 'age'] + covariates].copy()
        di['social_media_freq'] = pd.to_numeric(di['social_media_freq'], errors='coerce')
        di = di.dropna(subset=[outcome, 'social_media_freq'])

        # Interaction: sm_freq * female
        if 'female_binary' in di.columns:
            formula = f"{outcome} ~ social_media_freq * female_binary"
            # include other covariates (avoid duplicating female_binary)
            other_cov = [c for c in covariates if c != 'female_binary']
            if other_cov:
                formula += ' + ' + ' + '.join(other_cov)
            try:
                res_int_f = smf.logit(formula, data=di.dropna()).fit(disp=False)
                interactions_text.append('Interaction sm_freq * female:\n' + str(res_int_f.summary()))
                print('\nInteraction sm_freq * female:\n', res_int_f.summary())
                # save
                with open(os.path.join(out_dir, 'interaction_smfreq_female.txt'), 'w') as f:
                    f.write(str(res_int_f.summary()))
            except Exception as e:
                print('Interaction sm_freq * female model failed:', e)

        # Interaction: sm_freq * age
        if 'age' in di.columns:
            formula = f"{outcome} ~ social_media_freq * age"
            other_cov = [c for c in covariates if c not in ['age']]
            if other_cov:
                formula += ' + ' + ' + '.join(other_cov)
            try:
                res_int_age = smf.logit(formula, data=di.dropna()).fit(disp=False)
                interactions_text.append('Interaction sm_freq * age:\n' + str(res_int_age.summary()))
                print('\nInteraction sm_freq * age:\n', res_int_age.summary())
                with open(os.path.join(out_dir, 'interaction_smfreq_age.txt'), 'w') as f:
                    f.write(str(res_int_age.summary()))
            except Exception as e:
                print('Interaction sm_freq * age model failed:', e)
    else:
        print('Skipping interaction tests because required columns missing')

    # Save a short run summary
    runfile = os.path.join(out_dir, 'run_summary.txt')
    with open(runfile, 'w') as f:
        f.write('YRBS attention analysis completed. See files in this folder and figures folder.\n')
    print('\nRun summary saved to', runfile)


if __name__ == '__main__':
    run()
