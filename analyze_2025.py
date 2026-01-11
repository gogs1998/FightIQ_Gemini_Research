import pandas as pd
import numpy as np

FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/model_predictions.csv'

def analyze_2025():
    print(f"Loading {FILE}...")
    df = pd.read_csv(FILE)
    df['event_date'] = pd.to_datetime(df['event_date'])
    
    # Filter 2025
    df = df[df['event_date'].dt.year == 2025].copy()
    
    # Recalculate Logic (Edge > 0.20, Kelly 0.125)
    KELLY_FRAC = 0.125
    EDGE_THRESH = 0.20
    
    def calc_kelly(prob, odds):
        if pd.isna(prob) or pd.isna(odds) or odds <= 1:
            return 0.0
        b = odds - 1
        q = 1.0 - prob
        f_star = (b * prob - q) / b
        return max(0.0, f_star * KELLY_FRAC)

    for col in ['f_1_odds', 'f_2_odds']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['kelly_f1'] = df.apply(lambda x: calc_kelly(x['pred_prob_f1'], x['f_1_odds']), axis=1)
    df['kelly_f2'] = df.apply(lambda x: calc_kelly(1-x['pred_prob_f1'], x['f_2_odds']), axis=1)
    
    df['bet_side'] = np.select(
        [df['kelly_f1'] > df['kelly_f2'], df['kelly_f2'] > df['kelly_f1']],
        ['f_1', 'f_2'], default=None
    )
    
    df['bet_fraction'] = np.where(df['bet_side'] == 'f_1', df['kelly_f1'], 
                                  np.where(df['bet_side'] == 'f_2', df['kelly_f2'], 0.0))
    
    df['odds_taken'] = np.where(df['bet_side'] == 'f_1', df['f_1_odds'],
                                np.where(df['bet_side'] == 'f_2', df['f_2_odds'], 0.0))
    
    df['implied'] = 1 / df['odds_taken']
    df['prob'] = np.where(df['bet_side']=='f_1', df['pred_prob_f1'], 1-df['pred_prob_f1'])
    df['edge'] = df['prob'] - df['implied']
    
    # Outcome
    df['won_bet'] = np.where(
        ((df['bet_side'] == 'f_1') & (df['winner_encoded'] == 1)) | 
        ((df['bet_side'] == 'f_2') & (df['winner_encoded'] == 0)),
        True, False
    )

    # Filter for active bets
    bets = df[(df['bet_fraction'] > 0) & (df['edge'] > EDGE_THRESH)].copy()
    
    print(f"\n2025 Analysis | Total Bets: {len(bets)}")
    print("-" * 50)
    
    # 1. Favorite vs Underdog Breakdown
    # Assuming Favorite is Odds < 2.0 (Decimal) or < +100
    bets['type'] = np.where(bets['odds_taken'] < 2.0, 'Favorite', 'Underdog')
    
    summary = bets.groupby('type').agg(
        count=('event_date', 'count'),
        wins=('won_bet', 'sum'),
        avg_odds=('odds_taken', 'mean')
    )
    summary['win_rate'] = summary['wins'] / summary['count']
    print("\nPerformance by Odds Type:")
    print(summary)
    
    # 2. Profit Drivers (Top 10 Wins)
    wins = bets[bets['won_bet'] == True].sort_values('odds_taken', ascending=False)
    
    print("\nTop 10 Profitable Wins (Highest Odds):")
    print(f"{'Date':<12} | {'Fighter':<20} | {'Odds':<6} | {'Prob':<6} | {'Edge':<6}")
    for _, row in wins.head(10).iterrows():
        fighter = row['f_1_name'] if row['bet_side'] == 'f_1' else row['f_2_name']
        print(f"{row['event_date'].strftime('%Y-%m-%d'):<12} | {fighter:<20} | {row['odds_taken']:<6.2f} | {row['prob']:<6.2f} | {row['edge']:<6.2f}")

    # 3. Did we bet on losing favorites?
    losses = bets[bets['won_bet'] == False]
    fav_losses = losses[losses['type'] == 'Favorite']
    print(f"\nTotal Losses: {len(losses)}")
    print(f"Losses on Favorites: {len(fav_losses)}")
    print(f"Losses on Underdogs: {len(losses) - len(fav_losses)}")

if __name__ == "__main__":
    analyze_2025()
