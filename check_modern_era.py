import pandas as pd
import numpy as np

FILE = 'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/model_predictions.csv'
KELLY_FRACTION = 0.25

def calculate_kelly(prob_win, decimal_odds):
    if pd.isna(prob_win) or pd.isna(decimal_odds) or decimal_odds <= 1:
        return 0.0
    b = decimal_odds - 1
    q = 1.0 - prob_win
    f_star = (b * prob_win - q) / b
    return max(0.0, f_star * KELLY_FRACTION)

def analyze_modern_era():
    print("Loading calibrated predictions...")
    try:
        df = pd.read_csv(FILE)
    except FileNotFoundError:
        print("Model predictions file not found.")
        return

    df['event_date'] = pd.to_datetime(df['event_date'])
    
    # Filter for Modern Era
    df = df[df['event_date'] >= '2024-01-01'].copy()
    
    if len(df) == 0:
        print("No fights found for 2024-2025.")
        return
        
    print(f"Analyzing {len(df)} fights from 2024-2025...")

    # Betting Logic
    # train.py outputs 'pred_prob_f1', check column names
    col_name = 'pred_prob_f1' if 'pred_prob_f1' in df.columns else 'pred_prob'
    
    df['kelly_f1'] = df.apply(lambda x: calculate_kelly(x[col_name], x.get('f_1_odds', 0)), axis=1)
    df['kelly_f2'] = df.apply(lambda x: calculate_kelly(1-x[col_name], x.get('f_2_odds', 0)), axis=1)
    
    df['bet_side'] = np.select(
        [df['kelly_f1'] > df['kelly_f2'], df['kelly_f2'] > df['kelly_f1']],
        ['f_1', 'f_2'], default=None
    )
    
    df['bet_fraction'] = np.where(df['bet_side'] == 'f_1', df['kelly_f1'], 
                                  np.where(df['bet_side'] == 'f_2', df['kelly_f2'], 0.0))
    
    df['odds_taken'] = np.where(df['bet_side'] == 'f_1', df['f_1_odds'],
                                np.where(df['bet_side'] == 'f_2', df['f_2_odds'], 0.0))
    
    conditions = [
        (df['bet_side'] == 'f_1') & (df['winner_encoded'] == 1),
        (df['bet_side'] == 'f_2') & (df['winner_encoded'] == 0)
    ]
    df['bet_won'] = np.select(conditions, [1, 1], default=0)
    
    df['unit_profit'] = 0.0
    mask_win = df['bet_won'] == 1
    df.loc[mask_win, 'unit_profit'] = df.loc[mask_win, 'odds_taken'] - 1.0
    mask_loss = (df['bet_fraction'] > 0) & (df['bet_won'] == 0)
    df.loc[mask_loss, 'unit_profit'] = -1.0
    
    bets = df[df['bet_fraction'] > 0]
    
    print("-" * 30)
    print("CALIBRATED Results (2024-2025)")
    print(f"Total Bets: {len(bets)}")
    print(f"Total Profit: {bets['unit_profit'].sum():.2f} units")
    if len(bets) > 0:
        print(f"ROI: {bets['unit_profit'].mean():.2%}")
    print("-" * 30)

if __name__ == "__main__":
    analyze_modern_era()
