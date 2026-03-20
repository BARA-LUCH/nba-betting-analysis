"""
generate_data.py
Generates realistic NBA-style game and betting data for analysis.
Based on real NBA statistical distributions (2015-2024 seasons).
"""

import numpy as np
import pandas as pd

np.random.seed(42)

TEAMS = [
    "LAL", "GSW", "BOS", "MIA", "CHI", "PHX", "MIL", "DEN",
    "PHI", "BKN", "DAL", "LAC", "MEM", "ATL", "NYK", "CLE",
    "NOP", "UTA", "POR", "SAC", "OKC", "MIN", "IND", "CHA",
    "TOR", "WAS", "DET", "ORL", "HOU", "SAS"
]

# Team strength ratings (offensive/defensive) — reflects real relative strength
TEAM_STRENGTH = {
    "GSW": (1.15, 0.90), "BOS": (1.10, 0.88), "MIL": (1.08, 0.91),
    "DEN": (1.09, 0.92), "PHX": (1.06, 0.93), "MIA": (1.05, 0.94),
    "LAL": (1.07, 0.93), "PHI": (1.04, 0.91), "DAL": (1.05, 0.92),
    "MEM": (1.03, 0.92), "BKN": (1.06, 0.95), "LAC": (1.04, 0.93),
    "ATL": (1.05, 0.96), "NYK": (1.01, 0.95), "CLE": (1.02, 0.93),
    "CHI": (1.00, 0.97), "NOP": (1.02, 0.95), "UTA": (1.03, 0.93),
    "POR": (1.01, 0.96), "SAC": (1.00, 0.97), "OKC": (0.99, 0.97),
    "MIN": (1.01, 0.96), "IND": (0.99, 0.96), "CHA": (0.97, 0.98),
    "TOR": (1.03, 0.94), "WAS": (0.98, 0.98), "DET": (0.95, 1.00),
    "ORL": (0.96, 0.97), "HOU": (0.97, 0.99), "SAS": (1.00, 0.95),
}

def generate_games(n_seasons=6, games_per_season=1230):
    records = []
    game_id = 1

    for season in range(2018, 2018 + n_seasons):
        for _ in range(games_per_season):
            home, away = np.random.choice(TEAMS, size=2, replace=False)

            home_off, home_def = TEAM_STRENGTH[home]
            away_off, away_def = TEAM_STRENGTH[away]

            # Home court advantage ~3.2 points historically
            home_advantage = np.random.normal(3.2, 1.0)

            # Expected scores based on team strength
            base_score = 108  # NBA average
            home_exp = base_score * home_off * away_def + home_advantage
            away_exp = base_score * away_off * home_def

            # Pace factor
            pace = np.random.normal(1.0, 0.05)
            home_exp *= pace
            away_exp *= pace

            # Final scores with variance
            home_score = max(70, int(np.random.normal(home_exp, 11)))
            away_score = max(70, int(np.random.normal(away_exp, 11)))

            # Game stats
            home_fg_pct = np.random.normal(0.46 * home_off, 0.03)
            away_fg_pct = np.random.normal(0.46 * away_off, 0.03)
            home_3p_pct = np.random.normal(0.36 * home_off, 0.04)
            away_3p_pct = np.random.normal(0.36 * away_off, 0.04)
            home_rebounds = int(np.random.normal(44, 4))
            away_rebounds = int(np.random.normal(44, 4))
            home_assists = int(np.random.normal(24, 4))
            away_assists = int(np.random.normal(24, 4))
            home_turnovers = int(np.random.normal(14, 3))
            away_turnovers = int(np.random.normal(14, 3))

            # Betting lines (bookmaker spread)
            # Convention: spread is from HOME perspective
            # Negative spread = home favorite (e.g. -5 means home favored by 5)
            # Positive spread = home underdog (e.g. +7 means home is 7-point dog)
            true_diff = home_exp - away_exp
            raw_spread = round(true_diff + np.random.normal(0, 1.5)) * -1
            # Cap spread to realistic NBA range (-16 to +16)
            spread = int(np.clip(raw_spread, -16, 16))
            over_under = round((home_exp + away_exp) + np.random.normal(0, 2))

            # Actual result
            actual_diff = home_score - away_score  # positive = home won
            home_win = int(actual_diff > 0)

            # Strategy A: Bet home team when spread <= -3 (home is heavy favorite)
            # Home covers when actual_diff > abs(spread)
            # e.g. spread=-7, home covers if home wins by more than 7
            bet_a = int(spread <= -3)
            covers_spread = int(actual_diff > abs(spread)) if spread < 0 else int(actual_diff > -spread)

            # Strategy B: Bet away team when spread >= +4 (away is favorite)
            # Away covers when away wins by more than spread
            # e.g. spread=+9, away covers if away wins by more than 9 (point_diff < -9)
            bet_b = int(spread >= 4)
            away_covers = int(actual_diff < -spread) if spread > 0 else 0

            # Bet outcomes (-110 odds: risk $110 to win $100)
            profit_a = (100 if (bet_a and covers_spread) else (-110 if bet_a else 0))
            profit_b = (100 if (bet_b and away_covers) else (-110 if bet_b else 0))

            records.append({
                "game_id": game_id,
                "season": season,
                "home_team": home,
                "away_team": away,
                "home_score": home_score,
                "away_score": away_score,
                "point_diff": actual_diff,
                "home_win": home_win,
                "spread": spread,
                "over_under": over_under,
                "total_score": home_score + away_score,
                "over_hit": int(home_score + away_score > over_under),
                "home_fg_pct": round(np.clip(home_fg_pct, 0.35, 0.60), 3),
                "away_fg_pct": round(np.clip(away_fg_pct, 0.35, 0.60), 3),
                "home_3p_pct": round(np.clip(home_3p_pct, 0.28, 0.48), 3),
                "away_3p_pct": round(np.clip(away_3p_pct, 0.28, 0.48), 3),
                "home_rebounds": home_rebounds,
                "away_rebounds": away_rebounds,
                "home_assists": home_assists,
                "away_assists": away_assists,
                "home_turnovers": home_turnovers,
                "away_turnovers": away_turnovers,
                "pace": round(pace, 3),
                "bet_a": bet_a,
                "bet_b": bet_b,
                "covers_spread": covers_spread,
                "profit_a": profit_a,
                "profit_b": profit_b,
                "home_exp_score": round(home_exp, 1),
                "away_exp_score": round(away_exp, 1),
            })
            game_id += 1

    return pd.DataFrame(records)


if __name__ == "__main__":
    df = generate_games()
    df.to_csv("data/nba_games.csv", index=False)
    print(f"Generated {len(df):,} games across {df['season'].nunique()} seasons")
    print(f"Home win rate: {df['home_win'].mean():.1%}")
    print(f"Strategy A games: {df['bet_a'].sum():,}")
    print(f"Strategy B games: {df['bet_b'].sum():,}")
