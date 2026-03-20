"""
analysis.py
Core DS analysis: A/B testing, hypothesis testing, causal analysis,
feature importance, and business recommendations.
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import mannwhitneyu, chi2_contingency, ttest_ind, shapiro
import warnings
warnings.filterwarnings("ignore")


# ── A/B TEST ──────────────────────────────────────────────────────────────────

def run_ab_test(df):
    """
    A/B Test: Strategy A (bet heavy favorites) vs Strategy B (bet underdogs)
    Null hypothesis: No difference in ROI between strategies
    """
    a_games = df[df["bet_a"] == 1].copy()
    b_games = df[df["bet_b"] == 1].copy()

    # Per-game ROI (profit per $110 wagered)
    a_roi = a_games["profit_a"] / 110
    b_roi = b_games["profit_b"] / 110

    # Normality check
    _, a_normal_p = shapiro(a_roi.sample(min(5000, len(a_roi)), random_state=42))
    _, b_normal_p = shapiro(b_roi.sample(min(5000, len(b_roi)), random_state=42))
    is_normal = a_normal_p > 0.05 and b_normal_p > 0.05

    # Use Mann-Whitney U (nonparametric) since betting returns are non-normal
    stat, p_value = mannwhitneyu(a_roi, b_roi, alternative="two-sided")
    # Also run t-test for reference
    t_stat, t_p = ttest_ind(a_roi, b_roi)

    # Effect size (Cohen's d)
    pooled_std = np.sqrt((a_roi.std()**2 + b_roi.std()**2) / 2)
    cohens_d = (a_roi.mean() - b_roi.mean()) / pooled_std if pooled_std > 0 else 0

    # Win rates
    a_win_rate = (a_games["covers_spread"] == 1).mean()

    # Cumulative ROI over time
    a_cumulative = a_games.groupby("season")["profit_a"].sum() / (a_games.groupby("season")["bet_a"].sum() * 110) * 100
    b_cumulative = b_games.groupby("season")["profit_b"].sum() / (b_games.groupby("season")["bet_b"].sum() * 110) * 100

    return {
        "strategy_a": {
            "n_bets": len(a_games),
            "win_rate": a_win_rate,
            "mean_roi": a_roi.mean(),
            "total_profit": a_games["profit_a"].sum(),
            "roi_std": a_roi.std(),
            "roi_series": a_roi,
            "seasonal_roi": a_cumulative,
        },
        "strategy_b": {
            "n_bets": len(b_games),
            "win_rate": (b_games["profit_b"] > 0).mean(),
            "mean_roi": b_roi.mean(),
            "total_profit": b_games["profit_b"].sum(),
            "roi_std": b_roi.std(),
            "roi_series": b_roi,
            "seasonal_roi": b_cumulative,
        },
        "test": {
            "method": "Mann-Whitney U (nonparametric)",
            "stat": stat,
            "p_value": p_value,
            "significant": p_value < 0.05,
            "cohens_d": cohens_d,
            "effect_size": "small" if abs(cohens_d) < 0.2 else "medium" if abs(cohens_d) < 0.5 else "large",
            "t_stat": t_stat,
            "t_p": t_p,
            "is_normal": is_normal,
        },
        "recommendation": _generate_recommendation(a_roi, b_roi, p_value, cohens_d),
    }


def _generate_recommendation(a_roi, b_roi, p_value, cohens_d):
    winner = "Strategy A (Bet Favorites)" if a_roi.mean() > b_roi.mean() else "Strategy B (Bet Underdogs)"
    loser = "Strategy B" if winner.startswith("Strategy A") else "Strategy A"
    sig = "statistically significant" if p_value < 0.05 else "not statistically significant"
    effect = "small" if abs(cohens_d) < 0.2 else "medium" if abs(cohens_d) < 0.5 else "large"

    better_roi = max(a_roi.mean(), b_roi.mean()) * 100
    worse_roi = min(a_roi.mean(), b_roi.mean()) * 100

    return {
        "winner": winner,
        "loser": loser,
        "significant": p_value < 0.05,
        "summary": (
            f"{winner} outperforms {loser} with a mean ROI of {better_roi:.2f}% vs {worse_roi:.2f}% per bet. "
            f"The difference is {sig} (Mann-Whitney U, p={p_value:.4f}) with a {effect} effect size (d={cohens_d:.3f}). "
            f"{'The null hypothesis is rejected — there is a real performance difference between strategies.' if p_value < 0.05 else 'We fail to reject the null hypothesis — insufficient evidence of a real difference.'}"
        ),
        "business_action": (
            f"Allocate betting capital to {winner}. "
            f"At current ROI, a $10,000 bankroll generates approximately ${abs(better_roi * 100):.0f} per 100 bets. "
            f"{'Apply Kelly Criterion for optimal bet sizing given the edge detected.' if p_value < 0.05 else 'Continue data collection before committing capital — edge not yet confirmed.'}"
        ),
    }


# ── CAUSAL ANALYSIS ───────────────────────────────────────────────────────────

def causal_analysis(df):
    """
    What factors actually drive home team wins?
    Point biserial correlations + chi-square tests + logistic regression proxy
    """
    features = [
        "spread", "home_fg_pct", "away_fg_pct",
        "home_rebounds", "away_rebounds",
        "home_assists", "away_assists",
        "home_turnovers", "away_turnovers",
        "home_3p_pct", "away_3p_pct", "pace",
    ]

    results = []
    for feat in features:
        corr, p = stats.pointbiserialr(df["home_win"], df[feat])
        results.append({
            "feature": feat,
            "correlation": corr,
            "p_value": p,
            "significant": p < 0.05,
            "direction": "positive" if corr > 0 else "negative",
            "strength": "strong" if abs(corr) > 0.3 else "moderate" if abs(corr) > 0.1 else "weak",
        })

    results_df = pd.DataFrame(results).sort_values("correlation", key=abs, ascending=False)

    # Differential features (home advantage)
    df["fg_diff"] = df["home_fg_pct"] - df["away_fg_pct"]
    df["reb_diff"] = df["home_rebounds"] - df["away_rebounds"]
    df["ast_diff"] = df["home_assists"] - df["away_assists"]
    df["to_diff"] = df["home_turnovers"] - df["away_turnovers"]
    df["3p_diff"] = df["home_3p_pct"] - df["away_3p_pct"]

    diff_results = []
    for feat in ["fg_diff", "reb_diff", "ast_diff", "to_diff", "3p_diff"]:
        corr, p = stats.pointbiserialr(df["home_win"], df[feat])
        diff_results.append({"feature": feat, "correlation": corr, "p_value": p})

    # Over/Under analysis
    ou_wins = df[df["over_hit"] == 1]["home_win"].mean()
    ou_losses = df[df["over_hit"] == 0]["home_win"].mean()
    chi2, chi_p, _, _ = chi2_contingency(
        pd.crosstab(df["home_win"], df["over_hit"])
    )

    return {
        "feature_correlations": results_df,
        "differential_correlations": pd.DataFrame(diff_results),
        "ou_analysis": {
            "home_win_when_over": ou_wins,
            "home_win_when_under": ou_losses,
            "chi2": chi2,
            "p_value": chi_p,
            "significant": chi_p < 0.05,
        },
    }


# ── MARKET EFFICIENCY ─────────────────────────────────────────────────────────

def market_efficiency_analysis(df):
    """
    Test whether betting markets are efficient.
    H0: Spread is an unbiased predictor of actual margin (efficient market)
    """
    # Regression: does spread predict actual margin?
    slope, intercept, r, p, se = stats.linregress(-df["spread"], df["point_diff"])

    # Residuals analysis
    predicted = intercept + slope * (-df["spread"])
    residuals = df["point_diff"] - predicted

    # Test if residuals are random (Runs test proxy via Mann-Whitney)
    pos_residuals = residuals[residuals > 0]
    neg_residuals = residuals[residuals < 0]
    _, resid_p = mannwhitneyu(pos_residuals, abs(neg_residuals), alternative="two-sided")

    # Home team ATS performance by spread bucket
    df["spread_bucket"] = pd.cut(-df["spread"],
        bins=[-30, -10, -5, -2, 2, 5, 10, 30],
        labels=["<-10", "-10:-5", "-5:-2", "-2:2", "2:5", "5:10", ">10"])

    ats_by_bucket = df.groupby("spread_bucket", observed=True).agg(
        n_games=("covers_spread", "count"),
        cover_rate=("covers_spread", "mean"),
    ).reset_index()

    # Chi-square: is cover rate significantly different from 50%?
    chi_stats = []
    for _, row in ats_by_bucket.iterrows():
        n = row["n_games"]
        covers = int(row["cover_rate"] * n)
        chi2, p_val = stats.chisquare([covers, n - covers], f_exp=[n/2, n/2])
        chi_stats.append({"spread_bucket": row["spread_bucket"], "p_value": p_val, "cover_rate": row["cover_rate"], "n": n})

    return {
        "regression": {
            "slope": slope,
            "intercept": intercept,
            "r_squared": r**2,
            "p_value": p,
            "efficient": abs(slope - 1.0) < 0.1 and p < 0.05,
        },
        "residuals_random": resid_p > 0.05,
        "ats_by_bucket": ats_by_bucket,
        "bucket_significance": pd.DataFrame(chi_stats),
    }


# ── SEASON TRENDS ─────────────────────────────────────────────────────────────

def season_trends(df):
    seasonal = df.groupby("season").agg(
        avg_total=("total_score", "mean"),
        avg_home_score=("home_score", "mean"),
        avg_away_score=("away_score", "mean"),
        home_win_rate=("home_win", "mean"),
        over_rate=("over_hit", "mean"),
        avg_pace=("pace", "mean"),
        n_games=("game_id", "count"),
    ).reset_index()

    # Trend test: is scoring increasing over time? (Spearman)
    rho, p = stats.spearmanr(seasonal["season"], seasonal["avg_total"])

    return {
        "seasonal": seasonal,
        "scoring_trend": {"rho": rho, "p_value": p, "increasing": rho > 0 and p < 0.05},
    }
