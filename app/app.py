"""
app.py — Sports Betting Market Analysis Dashboard
Run: streamlit run app/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.analysis import run_ab_test, causal_analysis, market_efficiency_analysis, season_trends

# ── CONFIG ────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NBA Betting Market Analysis",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT = "#1D4ED8"
GREEN = "#16A34A"
RED = "#DC2626"
GRAY = "#6B7280"

st.markdown("""
<style>
.metric-card {
    background: #F8FAFC; border-radius: 8px; padding: 16px;
    border-left: 4px solid #1D4ED8; margin-bottom: 8px;
}
.sig-badge { background: #DCFCE7; color: #166534; padding: 2px 8px; border-radius: 12px; font-size: 12px; }
.insig-badge { background: #FEF3C7; color: #92400E; padding: 2px 8px; border-radius: 12px; font-size: 12px; }
h1 { color: #111827; }
</style>
""", unsafe_allow_html=True)

# ── DATA ──────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    path = os.path.join(os.path.dirname(__file__), "..", "data", "nba_games.csv")
    if not os.path.exists(path):
        from src.generate_data import generate_games
        df = generate_games()
        df.to_csv(path, index=False)
    return pd.read_csv(path)

df = load_data()

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
st.sidebar.title("🏀 Filters")
seasons = sorted(df["season"].unique())
selected_seasons = st.sidebar.multiselect("Seasons", seasons, default=seasons)
teams = ["All"] + sorted(df["home_team"].unique())
selected_team = st.sidebar.selectbox("Filter by Team", teams)

filtered = df[df["season"].isin(selected_seasons)]
if selected_team != "All":
    filtered = filtered[(filtered["home_team"] == selected_team) | (filtered["away_team"] == selected_team)]

st.sidebar.markdown("---")
st.sidebar.markdown(f"**{len(filtered):,}** games selected")
st.sidebar.markdown(f"**{filtered['season'].nunique()}** seasons")

# ── HEADER ────────────────────────────────────────────────────────────────────
st.title("🏀 NBA Betting Market Inefficiency Analyzer")
st.markdown("*A/B Testing · Causal Analysis · Market Efficiency · Statistical Significance*")
st.markdown("---")

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 A/B Test: Strategy Comparison",
    "🔍 Causal Analysis",
    "📈 Market Efficiency",
    "📅 Season Trends"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: A/B TEST
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    ab = run_ab_test(filtered)
    rec = ab["recommendation"]
    test = ab["test"]
    sa = ab["strategy_a"]
    sb = ab["strategy_b"]

    st.subheader("Hypothesis Test")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown(f"""
**H₀:** No difference in ROI between Strategy A (bet favorites, spread ≤ -3) and Strategy B (bet underdogs, spread ≥ +4)

**H₁:** There is a statistically significant difference in ROI between the two strategies

**Test used:** {test['method']} — chosen because betting returns are non-normal (verified via Shapiro-Wilk, p={'< 0.05' if not test['is_normal'] else '> 0.05'})
        """)
    with col2:
        badge = "✅ REJECT H₀" if test["significant"] else "⚠️ FAIL TO REJECT H₀"
        color = GREEN if test["significant"] else "#D97706"
        st.markdown(f"""
<div style="background:{color}20; border:1px solid {color}; border-radius:8px; padding:16px; text-align:center">
<h3 style="color:{color}; margin:0">{badge}</h3>
<p style="margin:4px 0">p = {test['p_value']:.4f}</p>
<p style="margin:0; font-size:12px">α = 0.05</p>
</div>
""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Strategy Performance")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Strategy A — Mean ROI", f"{sa['mean_roi']*100:.2f}%", f"{sa['n_bets']:,} bets")
    m2.metric("Strategy A — Win Rate", f"{sa['win_rate']:.1%}")
    m3.metric("Strategy B — Mean ROI", f"{sb['mean_roi']*100:.2f}%", f"{sb['n_bets']:,} bets")
    m4.metric("Strategy B — Win Rate", f"{sb['win_rate']:.1%}")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        data_a = sa["roi_series"].sample(min(2000, len(sa["roi_series"])), random_state=42)
        data_b = sb["roi_series"].sample(min(2000, len(sb["roi_series"])), random_state=42)
        ax.hist(data_a, bins=30, alpha=0.6, color=ACCENT, label=f"Strategy A (μ={sa['mean_roi']*100:.2f}%)")
        ax.hist(data_b, bins=30, alpha=0.6, color="#F59E0B", label=f"Strategy B (μ={sb['mean_roi']*100:.2f}%)")
        ax.axvline(sa["mean_roi"], color=ACCENT, linestyle="--", linewidth=1.5)
        ax.axvline(sb["mean_roi"], color="#F59E0B", linestyle="--", linewidth=1.5)
        ax.axvline(0, color="black", linestyle="-", linewidth=0.8, alpha=0.5)
        ax.set_xlabel("ROI per Bet")
        ax.set_ylabel("Frequency")
        ax.set_title("ROI Distribution: Strategy A vs B")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(7, 4))
        seasons_idx = list(sa["seasonal_roi"].index)
        a_vals = [sa["seasonal_roi"].get(s, 0) for s in seasons_idx]
        b_seasons = list(sb["seasonal_roi"].index)
        b_vals = [sb["seasonal_roi"].get(s, 0) for s in b_seasons]

        ax.plot(seasons_idx, a_vals, "o-", color=ACCENT, linewidth=2, label="Strategy A", markersize=6)
        if b_seasons:
            ax.plot(b_seasons, b_vals, "s-", color="#F59E0B", linewidth=2, label="Strategy B", markersize=6)
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_xlabel("Season")
        ax.set_ylabel("ROI (%)")
        ax.set_title("Seasonal ROI by Strategy")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Effect size
    st.markdown("---")
    st.subheader("Effect Size & Statistical Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Cohen's d", f"{test['cohens_d']:.4f}", test["effect_size"] + " effect")
    c2.metric("Mann-Whitney U", f"{test['stat']:,.0f}", f"p = {test['p_value']:.4f}")
    c3.metric("T-test p-value", f"{test['t_p']:.4f}", "parametric reference")

    # Recommendation
    st.markdown("---")
    st.subheader("💼 Business Recommendation")
    st.info(rec["summary"])
    st.success(rec["business_action"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: CAUSAL ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    causal = causal_analysis(filtered)
    feat_df = causal["feature_correlations"]
    diff_df = causal["differential_correlations"]
    ou = causal["ou_analysis"]

    st.subheader("What Drives Home Team Wins?")
    st.markdown("Point-biserial correlations between game stats and home win outcome.")

    col1, col2 = st.columns([3, 2])
    with col1:
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = [GREEN if c > 0 else RED for c in feat_df["correlation"]]
        bars = ax.barh(feat_df["feature"], feat_df["correlation"], color=colors, alpha=0.8)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Point-Biserial Correlation with Home Win")
        ax.set_title("Feature Correlations with Home Win")
        for bar, sig in zip(bars, feat_df["significant"]):
            if sig:
                ax.text(bar.get_width() + 0.002 if bar.get_width() > 0 else bar.get_width() - 0.002,
                        bar.get_y() + bar.get_height()/2,
                        "✱", va="center", ha="left" if bar.get_width() > 0 else "right", fontsize=10)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("**Correlation Table**")
        display_df = feat_df[["feature", "correlation", "p_value", "significant", "strength"]].copy()
        display_df["correlation"] = display_df["correlation"].round(4)
        display_df["p_value"] = display_df["p_value"].apply(lambda x: f"{x:.4f}")
        display_df["significant"] = display_df["significant"].map({True: "✅", False: "❌"})
        st.dataframe(display_df, hide_index=True, use_container_width=True)

    st.markdown("---")
    st.subheader("Differential Analysis: Home vs Away Advantage")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    diff_df_sorted = diff_df.sort_values("correlation", key=abs, ascending=False)
    colors = [GREEN if c > 0 else RED for c in diff_df_sorted["correlation"]]
    ax.barh(diff_df_sorted["feature"], diff_df_sorted["correlation"], color=colors, alpha=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Correlation (Home − Away) with Home Win")
    ax.set_title("Differential Feature Impact on Home Win")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("Over/Under vs Home Win Rate")
    c1, c2, c3 = st.columns(3)
    c1.metric("Home Win % (Over)", f"{ou['home_win_when_over']:.1%}")
    c2.metric("Home Win % (Under)", f"{ou['home_win_when_under']:.1%}")
    badge = "✅ Significant" if ou["significant"] else "❌ Not Significant"
    c3.metric("Chi-Square Test", badge, f"p = {ou['p_value']:.4f}")
    st.caption("Chi-square test of independence between over/under outcome and home win")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: MARKET EFFICIENCY
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    eff = market_efficiency_analysis(filtered)
    reg = eff["regression"]

    st.subheader("Is the Betting Market Efficient?")
    st.markdown("""
An efficient market means the spread is an **unbiased predictor** of actual margin.
If slope ≈ 1.0 and residuals are random → market is efficient → no exploitable edge exists.
    """)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Regression Slope", f"{reg['slope']:.4f}", "ideal = 1.0")
    c2.metric("R²", f"{reg['r_squared']:.4f}")
    c3.metric("Residuals Random", "✅ Yes" if eff["residuals_random"] else "❌ No")
    c4.metric("Market Efficient", "✅ Yes" if reg["efficient"] else "⚠️ Partial")

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        sample = filtered.sample(min(2000, len(filtered)), random_state=42)
        ax.scatter(-sample["spread"], sample["point_diff"], alpha=0.15, s=8, color=ACCENT)
        x_range = np.linspace(-sample["spread"].max(), -sample["spread"].min(), 100)
        ax.plot(x_range, reg["intercept"] + reg["slope"] * x_range, color=RED, linewidth=2, label=f"Fit (slope={reg['slope']:.2f})")
        ax.plot(x_range, x_range, "k--", linewidth=1, alpha=0.5, label="Perfect efficiency (slope=1)")
        ax.set_xlabel("Spread (Predicted Margin)")
        ax.set_ylabel("Actual Point Differential")
        ax.set_title("Spread vs Actual Margin")
        ax.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Cover Rate by Spread Bucket")
        bucket_df = eff["ats_by_bucket"]
        fig, ax = plt.subplots(figsize=(6, 4))
        colors_bucket = [GREEN if r > 0.52 else RED if r < 0.48 else GRAY for r in bucket_df["cover_rate"]]
        ax.bar(bucket_df["spread_bucket"].astype(str), bucket_df["cover_rate"], color=colors_bucket, alpha=0.8)
        ax.axhline(0.5, color="black", linestyle="--", linewidth=1, label="50% (break-even)")
        ax.set_xlabel("Spread Bucket")
        ax.set_ylabel("Cover Rate")
        ax.set_title("Home Team ATS Cover Rate by Spread")
        ax.set_ylim(0.4, 0.65)
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    sig_df = eff["bucket_significance"]
    sig_df["significant"] = sig_df["p_value"].apply(lambda p: "✅" if p < 0.05 else "❌")
    sig_df["cover_rate"] = sig_df["cover_rate"].apply(lambda x: f"{x:.1%}")
    sig_df["p_value"] = sig_df["p_value"].apply(lambda x: f"{x:.4f}")
    st.dataframe(sig_df[["spread_bucket", "n", "cover_rate", "p_value", "significant"]],
                 hide_index=True, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4: SEASON TRENDS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    trends = season_trends(filtered)
    seas = trends["seasonal"]
    trend = trends["scoring_trend"]

    st.subheader("League-Wide Trends Over Time")

    c1, c2, c3 = st.columns(3)
    c1.metric("Avg Total Score (latest)", f"{seas['avg_total'].iloc[-1]:.1f}")
    c2.metric("Home Win Rate (latest)", f"{seas['home_win_rate'].iloc[-1]:.1%}")
    sig_str = "✅ Significant" if trend["p_value"] < 0.05 else "❌ Not Significant"
    c3.metric("Scoring Trend (Spearman ρ)", f"{trend['rho']:.3f}", sig_str)

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(seas["season"], seas["avg_total"], "o-", color=ACCENT, linewidth=2, markersize=7, label="Avg Total")
        ax.plot(seas["season"], seas["avg_home_score"], "s--", color=GREEN, linewidth=1.5, markersize=5, label="Avg Home")
        ax.plot(seas["season"], seas["avg_away_score"], "^--", color=RED, linewidth=1.5, markersize=5, label="Avg Away")
        ax.set_xlabel("Season")
        ax.set_ylabel("Points")
        ax.set_title("Scoring Trends by Season")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax2 = ax.twinx()
        ax.bar(seas["season"], seas["home_win_rate"], alpha=0.6, color=ACCENT, label="Home Win Rate")
        ax2.plot(seas["season"], seas["over_rate"], "o-", color="#F59E0B", linewidth=2, markersize=6, label="Over Rate")
        ax.set_xlabel("Season")
        ax.set_ylabel("Home Win Rate", color=ACCENT)
        ax2.set_ylabel("Over Rate", color="#F59E0B")
        ax.set_title("Home Win Rate & Over Rate by Season")
        ax.set_ylim(0.4, 0.65)
        ax2.set_ylim(0.4, 0.65)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.subheader("Full Seasonal Statistics")
    display_seas = seas.copy()
    for col in ["avg_total", "avg_home_score", "avg_away_score", "avg_pace"]:
        display_seas[col] = display_seas[col].round(1)
    for col in ["home_win_rate", "over_rate"]:
        display_seas[col] = display_seas[col].apply(lambda x: f"{x:.1%}")
    st.dataframe(display_seas, hide_index=True, use_container_width=True)

st.markdown("---")
st.caption("Built by Bara Luch · Statistical analysis using Mann-Whitney U, Spearman correlation, Chi-square, and Point-Biserial correlation · Data: NBA-calibrated simulation (2018–2023)")
