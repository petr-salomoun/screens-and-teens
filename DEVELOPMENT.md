# Development Guide

Internal documentation for reproducing and extending the analysis.

## Data Acquisition

The raw data are publicly available but not distributed with this repository due to size and licensing terms.

### PISA 2022 (Primary dataset)

1. Go to https://www.oecd.org/pisa/data/2022database/
2. Download the **Student Questionnaire** data file (SAS or SPSS format)
3. The ICT questionnaire variables (IC178Q01JA–IC178Q06JA) are in the student file
4. Place in `data/raw/pisa/`
5. Run preprocessing to create `pisa2022_selected.parquet` (see scripts below)

Key variables used:
- `PV1MATH`, `PV1READ`, `PV1SCIE` — Plausible values for academic performance
- `ESCS` — Index of Economic, Social and Cultural Status
- `ST004D01T` — Sex (1=Female, 2=Male)
- `IC178Q01JA` — Gaming frequency (1-7 scale)
- `IC178Q02JA` — Social media frequency
- `IC178Q03JA` — Browsing frequency
- `IC178Q05JA` — Video streaming frequency
- `IC178Q06JA` — News reading frequency
- `LIFESAT` — Life satisfaction (1-10)
- `BELONG` — Sense of belonging index
- `CNT` — Country code

### YRBSS 2023

1. Go to https://www.cdc.gov/yrbs/data/index.html
2. Download the 2023 National YRBS dataset (ASCII format)
3. Place `yrbss_2023.dat` in `data/raw/`
4. SAS format file `yrbss_2023_sas_input.sas` defines variable positions

Key variables: social media frequency, cyberbullying, mental health (sad/hopeless, suicide ideation), substance use, sleep, ACEs, sexual identity.

### MTF (Monitoring the Future)

1. Available from ICPSR: https://www.icpsr.umich.edu/web/ICPSR/series/35
2. Requires ICPSR account (free for academic use)
3. Download annual 12th-grade surveys 2003-2024
4. Place ICPSR zip files in `data/raw/mtf/`

Key variables: Life satisfaction (V8510/similar), self-satisfaction, anxiety frequency.

## Project Structure

```
analysis/
├── scripts/          # All analysis scripts (Python)
│   ├── round9c_regenerate_all.py    # Main figure generation (16 figures)
│   ├── round9e_news_stratify.py     # News analysis + dose-response
│   ├── fix_figures.py               # Final figure corrections
│   └── ...
├── figures/          # Generated figures (PNG)
│   ├── round9/      # Current figures (main)
│   ├── round8/      # Gaming stigma figure
│   ├── fresh_discovery/  # Domain comparison
│   ├── deep_dive/   # Science inflection
│   ├── confounder_revision/  # Homework paradox
│   ├── todo_fixes/  # Technology timeline, cyberbullying
│   └── round4/      # SES by region
└── outputs/          # CSV outputs
    └── mtf/          # MTF hypothesis registry
```

## Running the Analysis

### Prerequisites

```bash
pip install pandas numpy matplotlib statsmodels scipy pyarrow
```

### Execution Order

1. **Data preprocessing** (not in repo — converts raw data to parquet):
   ```bash
   python analysis/scripts/preprocess_pisa.py  # creates pisa2022_selected.parquet
   ```

2. **Main analysis** (generates all figures):
   ```bash
   python analysis/scripts/round9c_regenerate_all.py
   python analysis/scripts/round9e_news_stratify.py
   python analysis/scripts/fix_figures.py
   ```

3. **MTF analysis** (separate from main report):
   ```bash
   python analysis/scripts/mtf_life_satisfaction.py
   ```

## Key Design Decisions

- **Access-only sample (N=61,055)**: Excludes students reporting zero use of ALL leisure activities (likely lacking device access, not choosing abstinence)
- **5 leisure activities**: Gaming, SM, Browsing, Video, News. Email and Homework excluded due to reverse causation.
- **SES quartiles**: Based on ESCS (OECD composite index)
- **Academic composite**: Mean of z-scored Math, Reading, Science plausible values
- **Figure style**: Blue=Boys, Red=Girls, Solid=Q1(poor), Dashed=Q4(rich)

## Publishing

To publish updates:

```bash
cd export/
git init  # only first time
git remote add origin https://github.com/petr-salomoun/screens-and-teens.git  # only first time
git add -A
git commit -m "Update analysis"
git push origin main
```
