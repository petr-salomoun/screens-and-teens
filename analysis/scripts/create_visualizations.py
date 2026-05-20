#!/usr/bin/env python3
"""
Generate publication-quality visualizations for the Screen Time Study.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import os

# Set high-quality style
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Color palette
COLORS = {
    'primary': '#2C3E50',
    'secondary': '#E74C3C',
    'accent': '#3498DB',
    'positive': '#27AE60',
    'warning': '#F39C12',
    'neutral': '#95A5A6',
    'female': '#E91E63',
    'male': '#2196F3',
    'lgbq': '#9C27B0',
    'het': '#607D8B'
}

def load_data():
    """Load analysis data."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Load dose-response data
    dr_path = os.path.join(script_dir, '..', 'outputs', 'dose_response_results.csv')
    dr_df = pd.read_csv(dr_path)
    
    # Load analytic dataset
    analytic_path = os.path.join(script_dir, '..', 'outputs', 'analytic_dataset.csv')
    analytic_df = pd.read_csv(analytic_path)
    
    return dr_df, analytic_df

def create_fig_dir():
    """Create figures directory."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(script_dir, '..', 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    return fig_dir

def plot_dose_response(dr_df, fig_dir):
    """Create dose-response figure."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    outcomes = {
        'sad_hopeless': ('Persistent Sadness/Hopelessness', axes[0, 0]),
        'poor_mh': ('Poor Mental Health (Most/Always)', axes[0, 1]),
        'considered_suicide': ('Seriously Considered Suicide', axes[1, 0]),
        'difficulty_concentrating': ('Difficulty Concentrating', axes[1, 1])
    }
    
    sm_labels = {
        1: 'None', 2: 'Monthly', 3: 'Weekly', 4: 'Few/wk',
        5: 'Daily', 6: 'Multi-\ndaily', 7: 'Hourly', 8: '>Hourly'
    }
    
    for outcome, (title, ax) in outcomes.items():
        data = dr_df[dr_df['outcome'] == outcome].copy()
        if len(data) == 0:
            continue
            
        data = data.sort_values('level')
        x = range(len(data))
        
        # Plot bars
        colors = [COLORS['accent'] if lvl <= 5 else COLORS['secondary'] 
                  for lvl in data['level']]
        
        bars = ax.bar(x, data['prevalence'] * 100, color=colors, alpha=0.8, 
                      edgecolor='white', linewidth=1.5)
        
        # Error bars
        yerr = [(data['prevalence'] - data['ci_low']) * 100,
                (data['ci_high'] - data['prevalence']) * 100]
        ax.errorbar(x, data['prevalence'] * 100, yerr=yerr, 
                   fmt='none', color=COLORS['primary'], capsize=3, capthick=1.5)
        
        # Labels
        ax.set_xticks(x)
        ax.set_xticklabels([sm_labels.get(int(lvl), lvl) for lvl in data['level']],
                          rotation=45, ha='right')
        ax.set_ylabel('Prevalence (%)')
        ax.set_title(title, fontweight='bold')
        
        # Add trend line
        z = np.polyfit(range(len(data)), data['prevalence'] * 100, 1)
        p = np.poly1d(z)
        ax.plot(x, p(x), '--', color=COLORS['primary'], alpha=0.7, linewidth=2)
        
        # Grid
        ax.yaxis.grid(True, linestyle='--', alpha=0.3)
        ax.set_axisbelow(True)
        
        # Add percentage labels on bars
        for i, (bar, val) in enumerate(zip(bars, data['prevalence'])):
            if i == 0 or i == len(data) - 1:  # Only label first and last
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f'{val*100:.1f}%', ha='center', va='bottom', fontsize=9)
    
    # Add legend
    legend_elements = [
        Patch(facecolor=COLORS['accent'], label='Low-Moderate Use'),
        Patch(facecolor=COLORS['secondary'], label='High-Intensity Use (≥Multi-daily)'),
        Line2D([0], [0], color=COLORS['primary'], linestyle='--', label='Linear Trend')
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3, 
               bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=11)
    
    fig.suptitle('Mental Health Outcomes by Social Media Use Frequency\n(YRBSS 2023, N=15,203)', 
                 fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'fig1_dose_response.png'), 
                bbox_inches='tight', facecolor='white')
    plt.close()
    print("  Created: fig1_dose_response.png")

def plot_stratified_analysis(analytic_df, fig_dir):
    """Create stratified analysis visualization."""
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Calculate stratified prevalences
    def calc_prev_by_group(df, group_var, outcome):
        results = []
        for (grp, sm), data in df.groupby([group_var, 'sm_intense_binary']):
            prev = data[outcome].mean()
            n = len(data)
            se = np.sqrt(prev * (1 - prev) / n) if prev > 0 and prev < 1 and n > 0 else 0
            results.append({
                'group': grp,
                'sm_intense': sm,
                'prevalence': prev,
                'se': se,
                'n': n
            })
        return pd.DataFrame(results)
    
    # By Sex
    ax = axes[0]
    sex_data = calc_prev_by_group(analytic_df, 'female_binary', 'sad_hopeless_binary')
    
    x = np.arange(2)
    width = 0.35
    
    for sm, color, label in [(0, COLORS['accent'], 'Low SM'), (1, COLORS['secondary'], 'Intense SM')]:
        data = sex_data[sex_data['sm_intense'] == sm].sort_values('group')
        ax.bar(x + (width/2 if sm else -width/2), data['prevalence'] * 100, 
               width, color=color, label=label, alpha=0.8)
        ax.errorbar(x + (width/2 if sm else -width/2), data['prevalence'] * 100,
                   yerr=data['se'] * 100 * 1.96, fmt='none', color='black', capsize=3)
    
    ax.set_xticks(x)
    ax.set_xticklabels(['Male', 'Female'])
    ax.set_ylabel('Persistent Sadness (%)')
    ax.set_title('By Sex', fontweight='bold')
    ax.legend()
    ax.yaxis.grid(True, linestyle='--', alpha=0.3)
    
    # By LGBQ Status
    ax = axes[1]
    lgbq_data = calc_prev_by_group(analytic_df, 'lgbq_binary', 'sad_hopeless_binary')
    
    for sm, color, label in [(0, COLORS['accent'], 'Low SM'), (1, COLORS['secondary'], 'Intense SM')]:
        data = lgbq_data[lgbq_data['sm_intense'] == sm].sort_values('group')
        ax.bar(x + (width/2 if sm else -width/2), data['prevalence'] * 100, 
               width, color=color, label=label, alpha=0.8)
        ax.errorbar(x + (width/2 if sm else -width/2), data['prevalence'] * 100,
                   yerr=data['se'] * 100 * 1.96, fmt='none', color='black', capsize=3)
    
    ax.set_xticks(x)
    ax.set_xticklabels(['Heterosexual', 'LGBQ+'])
    ax.set_ylabel('Persistent Sadness (%)')
    ax.set_title('By Sexual Identity', fontweight='bold')
    ax.legend()
    ax.yaxis.grid(True, linestyle='--', alpha=0.3)
    
    # By ACE exposure
    ax = axes[2]
    ace_data = calc_prev_by_group(analytic_df, 'any_ace_binary', 'sad_hopeless_binary')
    
    for sm, color, label in [(0, COLORS['accent'], 'Low SM'), (1, COLORS['secondary'], 'Intense SM')]:
        data = ace_data[ace_data['sm_intense'] == sm].sort_values('group')
        ax.bar(x + (width/2 if sm else -width/2), data['prevalence'] * 100, 
               width, color=color, label=label, alpha=0.8)
        ax.errorbar(x + (width/2 if sm else -width/2), data['prevalence'] * 100,
                   yerr=data['se'] * 100 * 1.96, fmt='none', color='black', capsize=3)
    
    ax.set_xticks(x)
    ax.set_xticklabels(['No ACEs', 'Any ACE'])
    ax.set_ylabel('Persistent Sadness (%)')
    ax.set_title('By Adverse Childhood Experiences', fontweight='bold')
    ax.legend()
    ax.yaxis.grid(True, linestyle='--', alpha=0.3)
    
    fig.suptitle('Stratified Analysis: Social Media Use and Persistent Sadness', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'fig2_stratified_analysis.png'), 
                bbox_inches='tight', facecolor='white')
    plt.close()
    print("  Created: fig2_stratified_analysis.png")

def plot_forest_plot(fig_dir):
    """Create forest plot of adjusted odds ratios."""
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Results from logistic regression (manually entered from analysis)
    results = [
        ('Poor Mental Health\n(Most/Always)', 1.25, 1.11, 1.40),
        ('Persistent Sadness', 1.44, 1.32, 1.57),
        ('Suicidal Ideation', 0.86, 0.77, 0.97),
        ('Concentration Difficulty', 1.20, 1.08, 1.33),
    ]
    
    y_pos = range(len(results))
    
    for i, (label, or_val, ci_low, ci_high) in enumerate(results):
        color = COLORS['secondary'] if or_val > 1 and ci_low > 1 else \
                COLORS['positive'] if or_val < 1 and ci_high < 1 else COLORS['neutral']
        
        # Point estimate
        ax.scatter(or_val, i, s=150, color=color, zorder=3, marker='D')
        
        # CI line
        ax.hlines(i, ci_low, ci_high, color=color, linewidth=3, alpha=0.7)
        
        # Label
        ax.text(-0.05, i, label, ha='right', va='center', fontsize=11)
        
        # OR text
        ax.text(max(ci_high, 1.5) + 0.1, i, f'{or_val:.2f} ({ci_low:.2f}-{ci_high:.2f})',
               ha='left', va='center', fontsize=10)
    
    # Reference line
    ax.axvline(x=1, color=COLORS['primary'], linestyle='--', linewidth=1.5, alpha=0.5)
    
    # Formatting
    ax.set_xlim(0.5, 2.0)
    ax.set_ylim(-0.5, len(results) - 0.5)
    ax.set_xlabel('Adjusted Odds Ratio (95% CI)', fontsize=12)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    ax.set_title('Association of Intense Social Media Use with Mental Health Outcomes\n'
                 '(Adjusted for demographics, LGBQ status, ACEs, and cyberbullying)',
                 fontweight='bold', fontsize=13)
    
    # Legend
    legend_elements = [
        Patch(facecolor=COLORS['secondary'], label='Significant Increased Risk'),
        Patch(facecolor=COLORS['positive'], label='Significant Decreased Risk'),
        Patch(facecolor=COLORS['neutral'], label='Not Significant'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'fig3_forest_plot.png'), 
                bbox_inches='tight', facecolor='white')
    plt.close()
    print("  Created: fig3_forest_plot.png")

def plot_mediation_diagram(fig_dir):
    """Create mediation pathway diagram."""
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
    # Box positions
    boxes = {
        'exposure': (1, 4, 'Social Media\n(Intense Use)'),
        'outcome': (8, 4, 'Persistent\nSadness'),
        'sleep': (4.5, 6.5, 'Insufficient\nSleep'),
        'cyber': (4.5, 1.5, 'Cyberbullying'),
    }
    
    # Draw boxes
    for key, (x, y, label) in boxes.items():
        box = plt.Rectangle((x-1, y-0.6), 2, 1.2, facecolor=COLORS['accent'], 
                            edgecolor=COLORS['primary'], linewidth=2, alpha=0.3)
        ax.add_patch(box)
        ax.text(x, y, label, ha='center', va='center', fontsize=11, fontweight='bold')
    
    # Draw arrows with coefficients
    # Direct effect c
    ax.annotate('', xy=(7, 4), xytext=(2, 4),
                arrowprops=dict(arrowstyle='->', color=COLORS['primary'], lw=3))
    ax.text(4.5, 3.5, "c' = 1.37", ha='center', fontsize=10, style='italic')
    
    # Path a (SM -> Sleep)
    ax.annotate('', xy=(3.5, 6.3), xytext=(1.8, 4.6),
                arrowprops=dict(arrowstyle='->', color=COLORS['secondary'], lw=2))
    ax.text(2.2, 5.6, 'a = 1.29*', ha='center', fontsize=10, color=COLORS['secondary'])
    
    # Path b (Sleep -> Outcome)
    ax.annotate('', xy=(7.2, 4.6), xytext=(5.5, 6.3),
                arrowprops=dict(arrowstyle='->', color=COLORS['secondary'], lw=2))
    ax.text(6.8, 5.6, 'b = 2.23*', ha='center', fontsize=10, color=COLORS['secondary'])
    
    # Path to cyberbullying
    ax.annotate('', xy=(3.5, 1.7), xytext=(1.8, 3.4),
                arrowprops=dict(arrowstyle='->', color=COLORS['warning'], lw=2))
    ax.text(2.2, 2.4, 'a = 1.41*', ha='center', fontsize=10, color=COLORS['warning'])
    
    ax.annotate('', xy=(7.2, 3.4), xytext=(5.5, 1.7),
                arrowprops=dict(arrowstyle='->', color=COLORS['warning'], lw=2))
    ax.text(6.8, 2.4, 'b = 2.67*', ha='center', fontsize=10, color=COLORS['warning'])
    
    # Title and notes
    ax.set_title('Mediation Analysis: Pathways from Social Media to Mental Health\n',
                 fontsize=14, fontweight='bold')
    
    # Add text box with interpretation
    textstr = '\n'.join([
        'Key Findings:',
        '• Sleep mediates ~8% of the SM-mental health association',
        '• Cyberbullying significantly associated with both SM and sadness',
        '• Direct effect remains significant after controlling for mediators',
        '',
        '* p < 0.001; All values are Odds Ratios'
    ])
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.5, 0.1, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='bottom', bbox=props)
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'fig4_mediation_diagram.png'), 
                bbox_inches='tight', facecolor='white')
    plt.close()
    print("  Created: fig4_mediation_diagram.png")

def plot_summary_infographic(analytic_df, fig_dir):
    """Create a summary infographic."""
    
    fig = plt.figure(figsize=(16, 12))
    
    # Title
    fig.suptitle('Social Media Use and Adolescent Mental Health\n'
                 'Key Findings from YRBSS 2023 National Survey', 
                 fontsize=18, fontweight='bold', y=0.98)
    
    # Create grid
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Panel 1: Sample characteristics
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis('off')
    ax1.set_title('Sample Characteristics', fontweight='bold', fontsize=13)
    
    stats_text = [
        f"N = 15,203 high school students",
        f"Female: 49.3%",
        f"Mean age: 15.9 years",
        f"LGBQ+: 21.0%",
        f"Any ACE: 44.3%"
    ]
    for i, text in enumerate(stats_text):
        ax1.text(0.1, 0.85 - i*0.18, text, fontsize=11, transform=ax1.transAxes)
    
    # Panel 2: Social media use
    ax2 = fig.add_subplot(gs[0, 1])
    sm_dist = analytic_df['sm_intense_binary'].value_counts(normalize=True)
    colors = [COLORS['accent'], COLORS['secondary']]
    wedges, texts, autotexts = ax2.pie(sm_dist.values, labels=['Low/Moderate\nUse', 'Intense Use\n(Multi-daily+)'],
                                        autopct='%1.1f%%', colors=colors, startangle=90)
    ax2.set_title('Social Media Use Distribution', fontweight='bold', fontsize=13)
    
    # Panel 3: Mental health prevalence
    ax3 = fig.add_subplot(gs[0, 2])
    outcomes = ['sad_hopeless_binary', 'poor_mh_binary', 'considered_suicide', 'difficulty_concentrating']
    labels = ['Persistent\nSadness', 'Poor Mental\nHealth', 'Suicidal\nIdeation', 'Concentration\nDifficulty']
    prevs = [analytic_df[o].mean() * 100 for o in outcomes]
    
    bars = ax3.barh(range(len(prevs)), prevs, color=COLORS['secondary'], alpha=0.7)
    ax3.set_yticks(range(len(labels)))
    ax3.set_yticklabels(labels)
    ax3.set_xlabel('Prevalence (%)')
    ax3.set_title('Mental Health Outcomes', fontweight='bold', fontsize=13)
    for i, v in enumerate(prevs):
        ax3.text(v + 1, i, f'{v:.1f}%', va='center', fontsize=10)
    
    # Panel 4: Dose-response (main finding)
    ax4 = fig.add_subplot(gs[1, :2])
    
    # Calculate by group
    sm_categories = [1, 2, 3, 4, 5, 6, 7, 8]
    sm_labels_short = ['None', 'Monthly', 'Weekly', 'Few/wk', 'Daily', 'Multi-\ndaily', 'Hourly', '>Hourly']
    sadness_by_sm = analytic_df.groupby('social_media_freq')['sad_hopeless_binary'].mean() * 100
    
    x = range(len(sm_categories))
    valid_cats = [c for c in sm_categories if c in sadness_by_sm.index]
    vals = [sadness_by_sm.get(c, np.nan) for c in valid_cats]
    
    colors = [COLORS['accent'] if i < 5 else COLORS['secondary'] for i in range(len(valid_cats))]
    ax4.bar(range(len(valid_cats)), vals, color=colors, alpha=0.8, edgecolor='white', linewidth=2)
    ax4.set_xticks(range(len(valid_cats)))
    ax4.set_xticklabels([sm_labels_short[i] for i in range(len(valid_cats))], rotation=45, ha='right')
    ax4.set_ylabel('Persistent Sadness (%)', fontsize=12)
    ax4.set_xlabel('Social Media Use Frequency', fontsize=12)
    ax4.set_title('Dose-Response: Higher SM Use Associated with Higher Sadness Rates',
                  fontweight='bold', fontsize=13)
    ax4.yaxis.grid(True, linestyle='--', alpha=0.3)
    
    # Add annotation
    ax4.annotate('48.9%\n(Highest)', xy=(7, 48.9), xytext=(5.5, 55),
                fontsize=10, ha='center',
                arrowprops=dict(arrowstyle='->', color=COLORS['primary']))
    ax4.annotate('31.1%\n(No SM)', xy=(0, 31.1), xytext=(1.5, 25),
                fontsize=10, ha='center',
                arrowprops=dict(arrowstyle='->', color=COLORS['primary']))
    
    # Panel 5: Key statistics box
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')
    ax5.set_title('Key Statistical Findings', fontweight='bold', fontsize=13)
    
    findings = [
        "Adjusted Odds Ratios\n(Intense SM Use vs Low):",
        "",
        "• Poor Mental Health: 1.25*",
        "  (95% CI: 1.11-1.40)",
        "",
        "• Persistent Sadness: 1.44*",
        "  (95% CI: 1.32-1.57)",
        "",
        "• Concentration Issues: 1.20*",
        "  (95% CI: 1.08-1.33)",
        "",
        "* p < 0.001",
        "",
        "Models adjusted for:",
        "sex, age, LGBQ status,",
        "ACEs, cyberbullying"
    ]
    
    for i, text in enumerate(findings):
        weight = 'bold' if '*' in text or ':' in text else 'normal'
        ax5.text(0.05, 0.95 - i*0.06, text, fontsize=9, transform=ax5.transAxes,
                fontweight=weight, family='monospace')
    
    # Panel 6: Vulnerable populations
    ax6 = fig.add_subplot(gs[2, 0])
    
    # Calculate OR differences by group
    groups = ['Female', 'Male', 'LGBQ+', 'Hetero', 'w/ACEs', 'No ACEs']
    ors = [1.55, 1.35, 1.77, 1.36, 1.29, 1.38]  # From analysis
    
    colors = [COLORS['female'], COLORS['male'], COLORS['lgbq'], COLORS['het'], 
              COLORS['secondary'], COLORS['accent']]
    
    bars = ax6.barh(range(len(groups)), ors, color=colors, alpha=0.7)
    ax6.axvline(x=1, color=COLORS['primary'], linestyle='--', linewidth=1.5, alpha=0.5)
    ax6.set_yticks(range(len(groups)))
    ax6.set_yticklabels(groups)
    ax6.set_xlabel('Odds Ratio')
    ax6.set_title('SM Effect by Subgroup\n(Adjusted OR for Sadness)', fontweight='bold', fontsize=12)
    
    for i, v in enumerate(ors):
        ax6.text(v + 0.02, i, f'{v:.2f}', va='center', fontsize=9)
    
    # Panel 7: Mediation summary
    ax7 = fig.add_subplot(gs[2, 1])
    ax7.axis('off')
    ax7.set_title('Mediation Pathways', fontweight='bold', fontsize=13)
    
    med_text = [
        "Sleep as Mediator:",
        "  • SM → Insufficient Sleep: OR=1.29*",
        "  • Sleep → Sadness: OR=2.23*",
        "  • ~8% of effect mediated by sleep",
        "",
        "Cyberbullying as Mediator:",
        "  • SM → Cyberbullying: OR=1.41*",
        "  • Cyberbullying → Sadness: OR=2.67*",
        "",
        "Direct effect remains significant",
        "after adjusting for mediators"
    ]
    
    for i, text in enumerate(med_text):
        ax7.text(0.05, 0.9 - i*0.08, text, fontsize=10, transform=ax7.transAxes)
    
    # Panel 8: Implications
    ax8 = fig.add_subplot(gs[2, 2])
    ax8.axis('off')
    ax8.set_title('Public Health Implications', fontweight='bold', fontsize=13)
    
    impl_text = [
        "1. Dose-response relationship supports",
        "   limiting intensive SM use",
        "",
        "2. LGBQ+ youth show stronger",
        "   SM-mental health association",
        "",
        "3. Sleep hygiene interventions may",
        "   partially buffer SM effects",
        "",
        "4. School-based digital wellness",
        "   programs warranted"
    ]
    
    for i, text in enumerate(impl_text):
        ax8.text(0.05, 0.9 - i*0.08, text, fontsize=10, transform=ax8.transAxes)
    
    plt.savefig(os.path.join(fig_dir, 'fig5_summary_infographic.png'), 
                bbox_inches='tight', facecolor='white')
    plt.close()
    print("  Created: fig5_summary_infographic.png")

def main():
    print("=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    fig_dir = create_fig_dir()
    dr_df, analytic_df = load_data()
    
    print(f"\nLoaded data: {len(analytic_df):,} records")
    print(f"Output directory: {fig_dir}\n")
    
    # Generate all figures
    print("Creating figures...")
    plot_dose_response(dr_df, fig_dir)
    plot_stratified_analysis(analytic_df, fig_dir)
    plot_forest_plot(fig_dir)
    plot_mediation_diagram(fig_dir)
    plot_summary_infographic(analytic_df, fig_dir)
    
    print("\n" + "=" * 60)
    print("ALL VISUALIZATIONS COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
