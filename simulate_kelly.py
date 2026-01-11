import pandas as pd
import numpy as np
from datetime import timedelta

FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/model_predictions.csv'

def run_simulation():
    print(f"Loading {FILE}...")
    df = pd.read_csv(FILE)
    df['event_date'] = pd.to_datetime(df['event_date'])
    
    # Check for fight_id
    if 'fight_id' in df.columns:
        sort_cols = ['event_date', 'fight_id']
    else:
        print("Warning: 'fight_id' not found. Sorting by 'event_date' only.")
        sort_cols = ['event_date']
        
    df = df.sort_values(sort_cols)
    
    # Simulation Params
    KELLY_FRAC = 0.125
    EDGE_THRESH = 0.20
    BANKROLL = 10000.0
    
    print("\n" + "="*60)
    print(f"ANNUAL PERFORMANCE (2020-2025) | Strategy: Edge > {EDGE_THRESH}, Kelly {KELLY_FRAC}")
    print("="*60)
    
    # Calculate Kelly & Bet Side locally (since missing in CSV)
    print("Calculating Kelly Betting Metrics...")
    
    def calc_kelly(prob, odds, k=0.125):
        if pd.isna(prob) or pd.isna(odds) or odds <= 1:
            return 0.0
        b = odds - 1
        q = 1.0 - prob
        f_star = (b * prob - q) / b
        return max(0.0, f_star * k)

    # Cast odds to numeric
    for col in ['f_1_odds', 'f_2_odds']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['kelly_f1'] = df.apply(lambda x: calc_kelly(x['pred_prob_f1'], x['f_1_odds'], KELLY_FRAC), axis=1)
    df['kelly_f2'] = df.apply(lambda x: calc_kelly(1-x['pred_prob_f1'], x['f_2_odds'], KELLY_FRAC), axis=1)
    
    df['bet_side'] = np.select(
        [df['kelly_f1'] > df['kelly_f2'], df['kelly_f2'] > df['kelly_f1']],
        ['f_1', 'f_2'], default=None
    )
    
    df['bet_fraction'] = np.where(df['bet_side'] == 'f_1', df['kelly_f1'], 
                                  np.where(df['bet_side'] == 'f_2', df['kelly_f2'], 0.0))
    
    df['odds_taken'] = np.where(df['bet_side'] == 'f_1', df['f_1_odds'],
                                np.where(df['bet_side'] == 'f_2', df['f_2_odds'], 0.0))
                                
    # Calculate implied prob and edge
    # implied = 1 / odds
    df['implied'] = 1 / df['odds_taken']
    df['prob'] = np.where(df['bet_side']=='f_1', df['pred_prob_f1'], 1-df['pred_prob_f1'])
    df['edge'] = df['prob'] - df['implied']

    # Filter
    bets = df[(df['bet_fraction'] > 0) & (df['edge'] > EDGE_THRESH)].copy()
    
    grand_profit = 0
    grand_bets = 0
    
    print(f"{'Year':<6} | {'Bets':<5} | {'Win%':<6} | {'Profit':<12} | {'Growth':<8} | {'Bankroll':<10}")
    print("-" * 65)
    
    years = sorted(bets['event_date'].dt.year.unique())
    
    for year in years:
        year_bets = bets[bets['event_date'].dt.year == year]
        start_bank = BANKROLL
        year_wins = 0
        year_profit = 0.0
        
        for _, row in year_bets.iterrows():
            odds = row['odds_taken']
            # prob = row['prob'] # strict Kelly uses prob, but we effectively use wager_pct calculated in train.py or re-calc here?
            # train.py saved 'bet_fraction' (wager_pct).
            # We can use that.
            
            # Recalculate wager to be safe/consistent with dynamic bankroll
            # f* = bet_fraction / KELLY_FRAC (since bet_fraction = f* * K)
            # wager = bankroll * f* * K
             
            wager_pct = row['bet_fraction'] # This was calculated per row assuming flat bankroll? 
            # NO! bet_fraction is a % of CURRENT bankroll. It's static F*.
            
            # If bet_fraction in CSV is the 'f_star * kelly', then usage is correct:
            wager_amt = BANKROLL * wager_pct
            
            won = (row['winner_encoded'] == 1 and row['bet_side'] == 'f_1') or \
                  (row['winner_encoded'] == 0 and row['bet_side'] == 'f_2')
            
            if won:
                profit = wager_amt * (odds - 1)
                BANKROLL += profit
                year_profit += profit
                year_wins += 1
            else:
                loss = wager_amt
                BANKROLL -= loss
                year_profit -= loss
                
        growth = (BANKROLL - start_bank) / start_bank if start_bank > 0 else 0
        win_rate = year_wins / len(year_bets) if len(year_bets) > 0 else 0
        
        print(f"{year:<6} | {len(year_bets):<5} | {win_rate:<6.1%} | {year_profit:<12.2f} | {growth:<8.2%} | {BANKROLL:<10.0f}")
        
    print("-" * 65)
    total_growth = (BANKROLL - 10000.0) / 10000.0
    print(f"TOTAL  | {len(bets):<5} | {'--':<6} | {'--':<12} | {total_growth:<8.2%} | {BANKROLL:<10.0f}")
    print("="*60)

if __name__ == "__main__":
    run_simulation()
