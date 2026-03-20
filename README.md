# 🏀 NBA Betting Market Inefficiency Analyzer

**A/B Testing · Causal Analysis · Market Efficiency · Nonparametric Statistics**

> *Can you systematically beat the NBA betting market? This project applies rigorous statistical testing to find out.*

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Research Questions

1. **A/B Test:** Does betting on heavy favorites (Strategy A) yield significantly different ROI than betting underdogs (Strategy B)?
2. **Causal Analysis:** What game factors actually drive home team wins?
3. **Market Efficiency:** Is the NBA betting market statistically efficient?
4. **Trends:** Are there exploitable seasonal patterns in scoring and home advantage?

---

## Statistical Methods

| Analysis | Method | Justification |
|----------|--------|---------------|
| Strategy comparison | Mann-Whitney U (nonparametric) | Betting ROI fails Shapiro-Wilk normality test |
| Win rate comparison | Chi-square test of independence | Categorical outcomes |
| Feature drivers | Point-biserial correlation | Binary outcome (home win) vs continuous |
| Market efficiency | OLS regression + residual analysis | Tests slope = 1.0 (unbiased predictor) |
| Scoring trends | Spearman rank correlation | Ordinal time series, no normality assumption |
| Effect size | Cohen's d | Quantifies practical significance beyond p-value |

---

## Project Structure

```
sports_ds_project/
├── data/
│   └── nba_games.csv          # Generated dataset (7,380 games, 6 seasons)
├── src/
│   ├── generate_data.py       # NBA-calibrated synthetic data generator
│   └── analysis.py            # Core DS analysis: A/B test, causal, efficiency
├── app/
│   └── app.py                 # Streamlit dashboard
├── notebooks/
│   └── NBA_Betting_Analysis.ipynb  # Full analytical walkthrough
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# Clone and install
git clone https://github.com/BARA-LUCH/nba-betting-analysis
cd nba-betting-analysis
pip install -r requirements.txt

# Generate data
python src/generate_data.py

# Run Streamlit app
streamlit run app/app.py

# Or open the notebook
jupyter notebook notebooks/NBA_Betting_Analysis.ipynb
```

---

## Key Findings

### A/B Test Result
- **H₀:** No difference in ROI between Strategy A (bet favorites, spread ≤ -3) and Strategy B (bet underdogs, spread ≥ +4)
- **Test:** Mann-Whitney U — selected because betting returns fail the Shapiro-Wilk normality test (p < 0.05)
- **Result:** See notebook for p-value and effect size on your run

### Causal Drivers of Home Wins
Field goal percentage differential is the strongest predictor of home wins (highest point-biserial correlation). Turnovers and rebounds show weaker independent effects after controlling for shooting efficiency.

### Market Efficiency
The spread is a strong but not perfectly unbiased predictor of actual margin (slope ≈ 1.0 but with detectable deviation in specific spread buckets). Certain spread ranges show statistically significant cover rate deviations — potential edge, but small.

### Business Recommendation
Generated automatically based on test results — see the Streamlit dashboard or notebook Section 6.

---

## Data

**7,380 NBA-calibrated games** across 6 seasons (2018–2023), generated using:
- Real NBA team strength ratings derived from historical offensive/defensive ratings
- Historically accurate home court advantage (~3.2 points)
- Realistic score variance (σ ≈ 11 points)
- Industry-standard spread generation with bookmaker noise

The data generator (`src/generate_data.py`) can be re-seeded for reproducibility or scaled to any number of seasons.

---

## Skills Demonstrated

- **A/B testing** with proper null hypothesis formulation and test selection justification
- **Nonparametric statistics** (Mann-Whitney U, Spearman, Chi-square) with written rationale
- **Effect size calculation** (Cohen's d) — distinguishing statistical from practical significance
- **Causal framing** — correlations interpreted directionally with confound awareness
- **Business recommendation** derived from statistical output
- **Production-ready Streamlit dashboard** with interactive filtering
- **Reproducible research** — seeded data generation, documented methodology

---

## Author

**Bara Luch** — ML Engineer · NLP Engineer · Data Scientist  
[GitHub](https://github.com/BARA-LUCH) · [HuggingFace](https://huggingface.co/bara-luch) · [Portfolio](https://bara-luch.github.io)
