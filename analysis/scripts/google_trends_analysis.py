#!/usr/bin/env python3
"""
Google Trends Analysis: Mental Health Search Trends 2004-2024
==============================================================

Downloads and analyzes search trends for mental health terms to provide
ecological validation of screen time / mental health associations.

Hypothesis: Search interest in mental health terms increased alongside
smartphone adoption and social media use.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from pytrends.request import TrendReq
import time
import warnings
warnings.filterwarnings('ignore')

# Paths
BASE_DIR = Path("/home/salomounp/private/AI/science/screentime")
OUTPUT_DIR = BASE_DIR / "analysis/outputs/google_trends"
FIGURE_DIR = BASE_DIR / "analysis/figures/google_trends"
DATA_DIR = BASE_DIR / "data/raw/google_trends"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Initialize pytrends
pytrends = TrendReq(hl='en-US', tz=360)


def get_trends_data(keywords, timeframe='2004-01-01 2024-12-31', geo='US'):
    """Fetch Google Trends data for keywords."""
    
    all_data = []
    
    # Process in batches of 5 (Google limit)
    for i in range(0, len(keywords), 5):
        batch = keywords[i:i+5]
        print(f"Fetching: {batch}")
        
        try:
            pytrends.build_payload(batch, timeframe=timeframe, geo=geo)
            data = pytrends.interest_over_time()
            
            if not data.empty:
                data = data.drop('isPartial', axis=1, errors='ignore')
                all_data.append(data)
            
            time.sleep(2)  # Rate limiting
            
        except Exception as e:
            print(f"Error fetching {batch}: {e}")
            time.sleep(5)
    
    if all_data:
        return pd.concat(all_data, axis=1)
    return pd.DataFrame()


def analyze_mental_health_trends():
    """Analyze trends in mental health search terms."""
    
    print("="*60)
    print("GOOGLE TRENDS: Mental Health Search Trends")
    print("="*60)
    
    # Mental health terms
    mh_terms = [
        'depression',
        'anxiety', 
        'mental health',
        'suicide',
        'therapy'
    ]
    
    # Youth-specific terms
    youth_terms = [
        'teen depression',
        'teen anxiety',
        'school anxiety',
        'cyberbullying',
        'social media anxiety'
    ]
    
    # Technology terms for comparison
    tech_terms = [
        'iPhone',
        'Instagram',
        'TikTok',
        'Snapchat',
        'smartphone'
    ]
    
    # Fetch mental health trends
    print("\n--- Fetching Mental Health Terms ---")
    mh_data = get_trends_data(mh_terms, geo='US')
    
    if not mh_data.empty:
        mh_data.to_csv(DATA_DIR / 'mental_health_trends_us.csv')
        print(f"Saved mental health trends: {len(mh_data)} months")
    
    # Fetch youth-specific trends
    print("\n--- Fetching Youth-Specific Terms ---")
    youth_data = get_trends_data(youth_terms, geo='US')
    
    if not youth_data.empty:
        youth_data.to_csv(DATA_DIR / 'youth_mh_trends_us.csv')
        print(f"Saved youth MH trends: {len(youth_data)} months")
    
    # Fetch technology trends
    print("\n--- Fetching Technology Terms ---")
    tech_data = get_trends_data(tech_terms, geo='US')
    
    if not tech_data.empty:
        tech_data.to_csv(DATA_DIR / 'tech_trends_us.csv')
        print(f"Saved tech trends: {len(tech_data)} months")
    
    return mh_data, youth_data, tech_data


def analyze_trends(mh_data, youth_data, tech_data):
    """Analyze trend patterns and correlations."""
    
    print("\n" + "="*60)
    print("TREND ANALYSIS")
    print("="*60)
    
    results = {}
    
    # Resample to yearly for clearer trends
    if not mh_data.empty:
        yearly_mh = mh_data.resample('YE').mean()
        
        print("\n--- Mental Health Search Trends (Yearly Average) ---")
        print(yearly_mh.to_string())
        
        # Calculate change from 2010 to 2023
        if len(yearly_mh) > 0:
            for col in yearly_mh.columns:
                try:
                    val_2010 = yearly_mh.loc['2010', col] if '2010' in yearly_mh.index.strftime('%Y').tolist() else yearly_mh.iloc[6][col]
                    val_2023 = yearly_mh.loc['2023', col] if '2023' in yearly_mh.index.strftime('%Y').tolist() else yearly_mh.iloc[-2][col]
                    change = ((val_2023 - val_2010) / val_2010) * 100
                    print(f"  {col}: {change:+.1f}% change (2010→2023)")
                    results[f'{col}_change_pct'] = change
                except:
                    pass
    
    # Era analysis
    print("\n--- Era Comparison ---")
    eras = {
        'Pre-smartphone (2004-2007)': ('2004-01-01', '2007-12-31'),
        'Early smartphone (2008-2011)': ('2008-01-01', '2011-12-31'),
        'Instagram era (2012-2015)': ('2012-01-01', '2015-12-31'),
        'Mature social media (2016-2019)': ('2016-01-01', '2019-12-31'),
        'TikTok/pandemic (2020-2023)': ('2020-01-01', '2023-12-31')
    }
    
    if not mh_data.empty:
        era_means = {}
        for era_name, (start, end) in eras.items():
            try:
                era_data = mh_data.loc[start:end].mean()
                era_means[era_name] = era_data.to_dict()
            except:
                pass
        
        if era_means:
            era_df = pd.DataFrame(era_means).T
            print(era_df.to_string())
            era_df.to_csv(OUTPUT_DIR / 'mental_health_by_era.csv')
    
    # Correlation with tech terms
    if not mh_data.empty and not tech_data.empty:
        print("\n--- Correlation: MH Terms vs Tech Terms ---")
        
        # Align datasets
        combined = pd.concat([mh_data, tech_data], axis=1).dropna()
        
        if len(combined) > 12:
            for mh_col in mh_data.columns:
                for tech_col in tech_data.columns:
                    if mh_col in combined.columns and tech_col in combined.columns:
                        corr = combined[mh_col].corr(combined[tech_col])
                        if abs(corr) > 0.3:  # Only show notable correlations
                            print(f"  {mh_col} vs {tech_col}: r = {corr:.3f}")
    
    return results


def create_visualizations(mh_data, youth_data, tech_data):
    """Create trend visualizations."""
    
    print("\n" + "="*60)
    print("Creating Visualizations")
    print("="*60)
    
    # Figure 1: Mental health search trends over time
    if not mh_data.empty:
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Raw monthly trends
        ax = axes[0]
        for col in mh_data.columns:
            mh_data[col].plot(ax=ax, label=col, alpha=0.7)
        ax.set_title('Mental Health Search Interest Over Time (US)')
        ax.set_xlabel('')
        ax.set_ylabel('Search Interest (0-100)')
        ax.legend(loc='upper left')
        ax.axvline(pd.Timestamp('2007-06-01'), color='gray', linestyle='--', alpha=0.5)
        ax.axvline(pd.Timestamp('2010-10-01'), color='gray', linestyle='--', alpha=0.5)
        ax.axvline(pd.Timestamp('2016-09-01'), color='gray', linestyle='--', alpha=0.5)
        ax.axvline(pd.Timestamp('2020-03-01'), color='gray', linestyle='--', alpha=0.5)
        ax.text(pd.Timestamp('2007-06-01'), ax.get_ylim()[1]*0.95, 'iPhone', fontsize=8, rotation=90, va='top')
        ax.text(pd.Timestamp('2010-10-01'), ax.get_ylim()[1]*0.95, 'Instagram', fontsize=8, rotation=90, va='top')
        ax.text(pd.Timestamp('2016-09-01'), ax.get_ylim()[1]*0.95, 'TikTok', fontsize=8, rotation=90, va='top')
        ax.text(pd.Timestamp('2020-03-01'), ax.get_ylim()[1]*0.95, 'COVID', fontsize=8, rotation=90, va='top')
        
        # Yearly smoothed
        ax = axes[1]
        yearly = mh_data.resample('YE').mean()
        for col in yearly.columns:
            yearly[col].plot(ax=ax, label=col, marker='o', markersize=4)
        ax.set_title('Mental Health Search Interest (Yearly Average)')
        ax.set_xlabel('Year')
        ax.set_ylabel('Search Interest (0-100)')
        ax.legend(loc='upper left')
        
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / 'fig1_mental_health_trends.png', dpi=300, bbox_inches='tight')
        print(f"Saved: {FIGURE_DIR / 'fig1_mental_health_trends.png'}")
        plt.close()
    
    # Figure 2: Technology vs mental health trends
    if not mh_data.empty and not tech_data.empty:
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Normalize all to 0-100 scale and plot yearly
        yearly_mh = mh_data.resample('YE').mean()
        yearly_tech = tech_data.resample('YE').mean()
        
        # Plot depression and anxiety
        if 'depression' in yearly_mh.columns:
            yearly_mh['depression'].plot(ax=ax, label='Depression (search)', color='blue', linewidth=2)
        if 'anxiety' in yearly_mh.columns:
            yearly_mh['anxiety'].plot(ax=ax, label='Anxiety (search)', color='red', linewidth=2)
        
        # Plot smartphone/social media
        if 'smartphone' in yearly_tech.columns:
            yearly_tech['smartphone'].plot(ax=ax, label='Smartphone (search)', color='gray', linestyle='--')
        if 'Instagram' in yearly_tech.columns:
            yearly_tech['Instagram'].plot(ax=ax, label='Instagram (search)', color='purple', linestyle='--')
        
        ax.set_title('Mental Health vs Technology Search Trends')
        ax.set_xlabel('Year')
        ax.set_ylabel('Search Interest (0-100)')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / 'fig2_mh_vs_tech_trends.png', dpi=300, bbox_inches='tight')
        print(f"Saved: {FIGURE_DIR / 'fig2_mh_vs_tech_trends.png'}")
        plt.close()
    
    # Figure 3: Youth-specific terms
    if not youth_data.empty:
        fig, ax = plt.subplots(figsize=(14, 6))
        
        yearly_youth = youth_data.resample('YE').mean()
        for col in yearly_youth.columns:
            yearly_youth[col].plot(ax=ax, label=col, marker='o', markersize=4)
        
        ax.set_title('Youth Mental Health Search Trends')
        ax.set_xlabel('Year')
        ax.set_ylabel('Search Interest (0-100)')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / 'fig3_youth_mh_trends.png', dpi=300, bbox_inches='tight')
        print(f"Saved: {FIGURE_DIR / 'fig3_youth_mh_trends.png'}")
        plt.close()


def main():
    """Main analysis function."""
    
    print("="*60)
    print("GOOGLE TRENDS ECOLOGICAL ANALYSIS")
    print("="*60)
    
    # Check if data already exists
    mh_file = DATA_DIR / 'mental_health_trends_us.csv'
    youth_file = DATA_DIR / 'youth_mh_trends_us.csv'
    tech_file = DATA_DIR / 'tech_trends_us.csv'
    
    if mh_file.exists() and youth_file.exists() and tech_file.exists():
        print("\nLoading existing data...")
        mh_data = pd.read_csv(mh_file, index_col=0, parse_dates=True)
        youth_data = pd.read_csv(youth_file, index_col=0, parse_dates=True)
        tech_data = pd.read_csv(tech_file, index_col=0, parse_dates=True)
    else:
        print("\nDownloading fresh data from Google Trends...")
        mh_data, youth_data, tech_data = analyze_mental_health_trends()
    
    # Analyze
    results = analyze_trends(mh_data, youth_data, tech_data)
    
    # Visualize
    create_visualizations(mh_data, youth_data, tech_data)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print(f"\nData saved to: {DATA_DIR}")
    print(f"Results saved to: {OUTPUT_DIR}")
    print(f"Figures saved to: {FIGURE_DIR}")
    
    return results


if __name__ == "__main__":
    results = main()
