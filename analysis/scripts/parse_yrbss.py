#!/usr/bin/env python3
"""
YRBSS 2023 Data Analysis Script
Screen Time and Adolescent Mental Health Study

Correct coding based on 2023 SAS format files:
- Q80 Social Media: 1=No use, 2=Few times/month, 3=~once/week, 4=Few times/week,
                    5=~once/day, 6=Several times/day, 7=~once/hour, 8=More than once/hour
- Q84 Mental health not good: 1=Never, 2=Rarely, 3=Sometimes, 4=Most of time, 5=Always
- Q26 Sad/hopeless: 1=Yes, 2=No
- Q27 Considered suicide: 1=Yes, 2=No
- Q106 Difficulty concentrating: 1=Yes, 2=No
"""

import pandas as pd
import numpy as np
import os

# Column positions (Python 0-indexed; SAS @N means position N which is index N-1)
# SAS @17 = Python [16:17], SAS @111 = Python [110:111]
YRBSS_COLUMNS_2023 = {
    'SITE': (0, 3),      # @1 SITE $3
    'Q1': (16, 17),      # @17 Age
    'Q2': (17, 18),      # @18 Sex
    'Q3': (18, 19),      # @19 Grade
    'Q4': (19, 20),      # @20 Hispanic
    'Q5': (20, 28),      # @21 Race $8
    'Q6': (28, 32),      # @29 Height 4.2
    'Q7': (32, 38),      # @33 Weight 6.2
    'Q24': (55, 56),     # @56 Bullied at school
    'Q25': (56, 57),     # @57 Electronic bullying
    'Q26': (56, 57),     # @57 Sad or hopeless (1=Yes, 2=No)
    'Q27': (57, 58),     # @58 Considered suicide (1=Yes, 2=No)
    'Q28': (58, 59),     # @59 Made suicide plan (1=Yes, 2=No)
    'Q29': (59, 60),     # @60 Attempted suicide (1=0 times, 2=1 time...)
    'Q30': (60, 61),     # @61 Injurious attempt
    'Q36': (66, 67),     # @67 Current vaping
    'Q42': (72, 73),     # @73 Current alcohol
    'Q48': (78, 79),     # @79 Current marijuana
    'Q64': (94, 95),     # @95 Sexual identity
    'Q65': (95, 96),     # @96 Transgender
    'Q76': (106, 107),   # @107 Physical activity
    'Q78': (108, 109),   # @109 Sports team
    'Q80': (110, 111),   # @111 Social media
    'Q84': (114, 115),   # @115 Current mental health
    'Q85': (115, 116),   # @116 Sleep hours
    'Q86': (116, 117),   # @117 Unstable housing
    'Q87': (117, 118),   # @118 Grades
    'Q88': (118, 119),   # @119 Sexual abuse ACE
    'Q89': (119, 120),   # @120 Emotional abuse ACE
    'Q90': (120, 121),   # @121 Physical abuse ACE
    'Q91': (121, 122),   # @122 IPV ACE
    'Q99': (129, 130),   # @130 Basic needs ACE
    'Q100': (130, 131),  # @131 Parent substance ACE
    'Q101': (131, 132),  # @132 Parent mental ACE
    'Q102': (132, 133),  # @133 Incarcerated parent ACE
    'Q103': (133, 134),  # @134 School connectedness
    'Q104': (134, 135),  # @135 Parental monitoring
    'Q105': (135, 136),  # @136 Unfairly disciplined
    'Q106': (136, 137),  # @137 Difficulty concentrating
    'WEIGHT': (387, 397),
    'STRATUM': (397, 400),
    'PSU': (400, 406),
    'RACEETH': (413, 415),
}

def parse_yrbss_dat(filepath, columns_spec):
    """Parse fixed-width YRBSS data file."""
    with open(filepath, 'r', encoding='latin-1') as f:
        lines = f.readlines()
    
    data = []
    for i, line in enumerate(lines):
        row = {}
        for var, (start, end) in columns_spec.items():
            try:
                value = line[start:end].strip()
                row[var] = value if value else np.nan
            except IndexError:
                row[var] = np.nan
        data.append(row)
        if (i + 1) % 5000 == 0:
            print(f"  Processed {i+1} records...")
    
    return pd.DataFrame(data)

def clean_yrbss_data(df):
    """Clean and derive analysis variables."""
    
    # Convert to numeric
    numeric_cols = [c for c in df.columns if c not in ['SITE', 'Q5', 'RACEETH']]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # === DEMOGRAPHICS ===
    df['age'] = df['Q1'].map({1:12, 2:13, 3:14, 4:15, 5:16, 6:17, 7:18})
    df['female'] = (df['Q2'] == 1).astype(float)
    df['grade'] = df['Q3'].map({1:9, 2:10, 3:11, 4:12})
    df['lgbq'] = df['Q64'].isin([2,3,4,5]).astype(float)
    
    # === SOCIAL MEDIA USE (Q80) ===
    # 1=No use, 2=Few times/month, 3=~once/week, 4=Few times/week,
    # 5=~once/day, 6=Several times/day, 7=~once/hour, 8=More than once/hour
    
    # Create ordered categories
    df['social_media_freq'] = df['Q80']
    
    # Binary thresholds
    df['sm_none'] = (df['Q80'] == 1).astype(float)
    df['sm_low'] = (df['Q80'].isin([2, 3, 4])).astype(float)  # Monthly to few times/week
    df['sm_moderate'] = (df['Q80'].isin([5, 6])).astype(float)  # Daily to several times/day
    df['sm_high'] = (df['Q80'].isin([7, 8])).astype(float)  # Hourly or more
    
    # Simplified high use indicator (several times daily or more)
    df['sm_intense'] = (df['Q80'] >= 6).astype(float)  # Several times/day or more
    df['sm_very_frequent'] = (df['Q80'] >= 7).astype(float)  # Hourly or more
    
    # Approximate hours (rough mapping for continuous analysis)
    # None=0, few times/month=0.1, once/week=0.5, few times/week=1, 
    # once/day=1.5, several times/day=3, once/hour=5, more than once/hour=8
    df['sm_hours_approx'] = df['Q80'].map({
        1: 0, 2: 0.1, 3: 0.5, 4: 1, 5: 1.5, 6: 3, 7: 5, 8: 8
    })
    
    # === MENTAL HEALTH (Q84) - "How often was your mental health not good?" ===
    # 1=Never, 2=Rarely, 3=Sometimes, 4=Most of time, 5=Always
    df['mh_not_good_freq'] = df['Q84']
    df['poor_mh'] = (df['Q84'] >= 4).astype(float)  # Most of time or Always
    df['any_mh_issues'] = (df['Q84'] >= 3).astype(float)  # Sometimes or more
    
    # === DEPRESSION/HOPELESSNESS (Q26) ===
    # "During past 12 months, did you ever feel so sad or hopeless almost every day 
    #  for 2 weeks or more in a row that you stopped doing some usual activities?"
    df['sad_hopeless'] = (df['Q26'] == 1).astype(float)
    
    # === SUICIDALITY ===
    df['considered_suicide'] = (df['Q27'] == 1).astype(float)
    df['suicide_plan'] = (df['Q28'] == 1).astype(float)
    df['attempted_suicide'] = (df['Q29'] >= 2).astype(float)  # 1+ attempts
    
    # Suicidality severity composite
    df['suicidality'] = (df['considered_suicide'].fillna(0) + 
                         df['suicide_plan'].fillna(0) + 
                         df['attempted_suicide'].fillna(0))
    
    # === CONCENTRATION (Q106) ===
    df['difficulty_concentrating'] = (df['Q106'] == 1).astype(float)
    
    # === SLEEP (Q85) ===
    df['sleep_hours'] = df['Q85'].map({1:4, 2:5, 3:6, 4:7, 5:8, 6:9, 7:10})
    df['sufficient_sleep'] = (df['Q85'] >= 5).astype(float)  # 8+ hours
    
    # === SCHOOL ===
    df['good_grades'] = (df['Q87'] <= 2).astype(float)
    df['school_connected'] = (df['Q103'] <= 2).astype(float)
    
    # === BULLYING ===
    df['bullied_school'] = (df['Q24'] == 1).astype(float)
    df['cyberbullied'] = (df['Q25'] == 1).astype(float)
    df['any_bullying'] = ((df['Q24'] == 1) | (df['Q25'] == 1)).astype(float)
    
    # === SUBSTANCE USE ===
    df['current_alcohol'] = (df['Q42'] >= 2).astype(float)
    df['current_marijuana'] = (df['Q48'] >= 2).astype(float)
    df['current_vaping'] = (df['Q36'] >= 2).astype(float)
    
    # === PHYSICAL ACTIVITY ===
    df['physically_active'] = (df['Q76'] >= 6).astype(float)
    df['plays_sports'] = (df['Q78'] >= 2).astype(float)
    
    # === ADVERSE CHILDHOOD EXPERIENCES ===
    df['ace_emotional'] = (df['Q89'] >= 3).astype(float)
    df['ace_physical'] = (df['Q90'] >= 3).astype(float)
    df['ace_ipv'] = (df['Q91'] >= 3).astype(float)
    df['ace_parent_substance'] = (df['Q100'] == 1).astype(float)
    df['ace_parent_mental'] = (df['Q101'] == 1).astype(float)
    df['ace_incarcerated'] = (df['Q102'] == 1).astype(float)
    
    ace_cols = ['ace_emotional', 'ace_physical', 'ace_ipv', 
                'ace_parent_substance', 'ace_parent_mental', 'ace_incarcerated']
    df['ace_count'] = df[ace_cols].sum(axis=1)
    df['any_ace'] = (df['ace_count'] > 0).astype(float)
    
    # === HOUSING ===
    df['unstable_housing'] = (df['Q86'] == 1).astype(float)
    
    return df

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, '..', '..', 'data')
    
    print("=" * 70)
    print("YRBSS 2023 Data Parser - Screen Time & Mental Health Study")
    print("=" * 70)
    
    raw_file = os.path.join(data_dir, 'raw', 'yrbss_2023.dat')
    df = parse_yrbss_dat(raw_file, YRBSS_COLUMNS_2023)
    print(f"\nLoaded {len(df):,} records")
    
    df = clean_yrbss_data(df)
    
    output_file = os.path.join(data_dir, 'processed', 'yrbss_2023_cleaned.csv')
    df.to_csv(output_file, index=False)
    print(f"Saved to: {output_file}")
    
    # === SUMMARY ===
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    
    n = len(df)
    n_sm = df['Q80'].notna().sum()
    n_mh = df['Q84'].notna().sum()
    
    print(f"\nTotal N: {n:,}")
    print(f"Valid social media data: {n_sm:,} ({n_sm/n*100:.1f}%)")
    print(f"Valid mental health data: {n_mh:,} ({n_mh/n*100:.1f}%)")
    
    print("\n--- Demographics ---")
    print(f"Female: {df['female'].mean()*100:.1f}%")
    print(f"Mean age: {df['age'].mean():.1f}")
    print(f"LGBQ+: {df['lgbq'].mean()*100:.1f}%")
    
    print("\n--- Social Media Frequency (Q80) ---")
    labels = {1: "No social media", 2: "Few times/month", 3: "About once/week",
              4: "Few times/week", 5: "About once/day", 6: "Several times/day",
              7: "About once/hour", 8: "More than once/hour"}
    
    sm_dist = df['Q80'].value_counts(normalize=True).sort_index()
    for val, pct in sm_dist.items():
        if not pd.isna(val):
            print(f"  {labels.get(int(val), val)}: {pct*100:.1f}%")
    
    print(f"\n  Intense use (several times/day+): {df['sm_intense'].mean()*100:.1f}%")
    print(f"  Very frequent (hourly+): {df['sm_very_frequent'].mean()*100:.1f}%")
    
    print("\n--- Mental Health Frequency Not Good (Q84) ---")
    mh_labels = {1: "Never", 2: "Rarely", 3: "Sometimes", 4: "Most of time", 5: "Always"}
    mh_dist = df['Q84'].value_counts(normalize=True).sort_index()
    for val, pct in mh_dist.items():
        if not pd.isna(val):
            print(f"  {mh_labels.get(int(val), val)}: {pct*100:.1f}%")
    
    print("\n--- Mental Health Outcomes ---")
    print(f"Sad/hopeless (past 12 mo): {df['sad_hopeless'].mean()*100:.1f}%")
    print(f"Considered suicide: {df['considered_suicide'].mean()*100:.1f}%")
    print(f"Made suicide plan: {df['suicide_plan'].mean()*100:.1f}%")
    print(f"Attempted suicide: {df['attempted_suicide'].mean()*100:.1f}%")
    print(f"Poor mental health (most/always): {df['poor_mh'].mean()*100:.1f}%")
    
    print("\n--- Other Key Variables ---")
    print(f"Difficulty concentrating: {df['difficulty_concentrating'].mean()*100:.1f}%")
    print(f"Insufficient sleep (<8 hrs): {(1-df['sufficient_sleep']).mean()*100:.1f}%")
    print(f"Cyberbullied: {df['cyberbullied'].mean()*100:.1f}%")
    print(f"Good grades (A's/B's): {df['good_grades'].mean()*100:.1f}%")
    print(f"Any ACE: {df['any_ace'].mean()*100:.1f}%")
    
    return df

if __name__ == "__main__":
    df = main()
