import pandas as pd
import numpy as np

# Use the original CatBoost predictions file (uncalibrated)
INPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/model_predictions.csv'
KELLY_FRACTION = 0.25

def calculate_kelly(prob_win, decimal_odds):
    if pd.isna(prob_win) or pd.isna(decimal_odds) or decimal_odds <= 1:
        return 0.0
    b = decimal_odds - 1
    q = 1.0 - prob_win
    f_star = (b * prob_win - q) / b
    return f_star * KELLY_FRACTION # Allow negative for logic, clamp later

def run_edge_sweep():
    print(f"Loading {INPUT_FILE}...")
    try:
        df = pd.read_csv(INPUT_FILE)
    except FileNotFoundError:
        print("Predictions file not found. Ensure training has run.")
        return

    df['event_date'] = pd.to_datetime(df['event_date'])
    
    # Filter for Modern Era (2024-2025)
    df = df[df['event_date'] >= '2024-01-01'].copy()
    print(f"Analyzing {len(df)} fights from 2024-2025...")
    
    # Pre-calculate base Kelly fractions (Edge > 0 implied)
    # The Kelly formula naturally handles edge > 0 (f_star > 0)
    # But we want to enforce an explicit ADDITIONAL edge threshold
    # Edge = Prob_Model - Prob_Implied
    # Prob_Implied = 1 / Decimal_Odds
    
    thresholds = np.arange(0.00, 0.21, 0.01)
    results = []
    
    print(f"{'Edge':<6} | {'ROI':<8} | {'Profit':<8} | {'Bets':<5} | {'Win Rate':<8}")
    print("-" * 50)
    
    best_roi = -np.inf
    best_thresh = 0.0
    
    for thresh in thresholds:
        temp_df = df.copy()
        
        # Calculate Implied Probs
        temp_df['implied_f1'] = 1.0 / temp_df['f_1_odds']
        temp_df['implied_f2'] = 1.0 / temp_df['f_2_odds']
        
        # Calculate raw Kelly
        # train.py outputs 'pred_prob_f1', check column names
        col_name = 'pred_prob_f1' if 'pred_prob_f1' in temp_df.columns else 'pred_prob'
        
        temp_df['raw_kelly_f1'] = temp_df.apply(lambda x: calculate_kelly(x[col_name], x.get('f_1_odds', 0)), axis=1)
        temp_df['raw_kelly_f2'] = temp_df.apply(lambda x: calculate_kelly(1-x[col_name], x.get('f_2_odds', 0)), axis=1)
        
        # Calculate Edge
        temp_df['edge_f1'] = temp_df[col_name] - temp_df['implied_f1']
        temp_df['edge_f2'] = (1 - temp_df[col_name]) - temp_df['implied_f2']
        
        # Apply Threshold Logic
        # Bet if Edge > Threshold AND Kelly > 0
        temp_df['bet_f1'] = (temp_df['edge_f1'] > thresh) & (temp_df['raw_kelly_f1'] > 0)
        temp_df['bet_f2'] = (temp_df['edge_f2'] > thresh) & (temp_df['raw_kelly_f2'] > 0)
        
        # Resolve double bets (shouldn't happen with Kelly but good safety)
        # If both trigger, take higher edge
        conditions = [
            temp_df['bet_f1'] & (~temp_df['bet_f2']),
            temp_df['bet_f2'] & (~temp_df['bet_f1']),
            temp_df['bet_f1'] & temp_df['bet_f2'] & (temp_df['edge_f1'] >= temp_df['edge_f2']),
            temp_df['bet_f1'] & temp_df['bet_f2'] & (temp_df['edge_f2'] > temp_df['edge_f1'])
        ]
        choices = ['f_1', 'f_2', 'f_1', 'f_2']
        temp_df['bet_side'] = np.select(conditions, choices, default=None)
        
        # Assign Bet Fraction
        temp_df['bet_fraction'] = np.where(temp_df['bet_side'] == 'f_1', temp_df['raw_kelly_f1'],
                                    np.where(temp_df['bet_side'] == 'f_2', temp_df['raw_kelly_f2'], 0.0))
        temp_df['bet_fraction'] = temp_df['bet_fraction'].clip(lower=0.0) # Ensure no negative bets
        
        # Odds Taken
        temp_df['odds_taken'] = np.where(temp_df['bet_side'] == 'f_1', temp_df['f_1_odds'],
                                    np.where(temp_df['bet_side'] == 'f_2', temp_df['f_2_odds'], 0.0))
        
        # Result
        win_f1 = (temp_df['bet_side'] == 'f_1') & (temp_df['winner_encoded'] == 1)
        win_f2 = (temp_df['bet_side'] == 'f_2') & (temp_df['winner_encoded'] == 0)
        temp_df['bet_won'] = np.where(win_f1 | win_f2, 1, 0)
        
        # PnL
        bets = temp_df[temp_df['bet_fraction'] > 0].copy()
        
        if len(bets) == 0:
            roi = 0.0
            profit = 0.0
            win_rate = 0.0
        else:
            bets['unit_profit'] = np.where(bets['bet_won'] == 1, bets['odds_taken'] - 1.0, -1.0)
            roi = bets['unit_profit'].mean()
            profit = bets['unit_profit'].sum()
            win_rate = bets['bet_won'].mean()
            
        print(f"{thresh:.2f}   | {roi:7.2%} | {profit:7.2f}u | {len(bets):5} | {win_rate:7.2%}")
        
        if roi > best_roi and len(bets) > 50: # Minimum sample size constraint
            best_roi = roi
            best_thresh = thresh
            
    print("-" * 50)
    print(f"OPTIMAL THRESHOLD: > {best_thresh:.2f}")
    print(f"Max ROI: {best_roi:.2%}")

if __name__ == "__main__":
    run_edge_sweep()
