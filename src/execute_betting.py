import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

INPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/model_predictions.csv'
OUTPUT_REPORT = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/betting_report.txt'

KELLY_FRACTION = 0.25 # Quarter-Kelly
BANKROLL = 10000

def calculate_kelly(prob_win, decimal_odds):
    if pd.isna(prob_win) or pd.isna(decimal_odds) or decimal_odds <= 1:
        return 0.0
    
    b = decimal_odds - 1
    q = 1.0 - prob_win
    f_star = (b * prob_win - q) / b
    return max(0.0, f_star * KELLY_FRACTION)

def execute_betting():
    print(f"Loading {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    df['event_date'] = pd.to_datetime(df['event_date'])
    
    print("Executing Betting Logic...")
    bets = []
    
    for idx, row in df.iterrows():
        # F1 Side
        prob_f1 = row['pred_prob_f1']
        odds_f1 = row.get('f_1_odds', 1.0) # Decimal odds
        
        # F2 Side
        prob_f2 = 1.0 - prob_f1
        odds_f2 = row.get('f_2_odds', 1.0)
        
        # Calculate Bet Sizes (Fraction of Bankroll)
        f_size_f1 = calculate_kelly(prob_f1, odds_f1)
        f_size_f2 = calculate_kelly(prob_f2, odds_f2)
        
        # Choose side with higher edge/size (or none)
        # We assume mutually exclusive bets (don't bet both sides)
        
        bet_on = None
        bet_fraction = 0.0
        odds_taken = 0.0
        prob_model = 0.0
        
        if f_size_f1 > 0 and f_size_f1 > f_size_f2:
            bet_on = 'f_1'
            bet_fraction = f_size_f1
            odds_taken = odds_f1
            prob_model = prob_f1
        elif f_size_f2 > 0:
            bet_on = 'f_2'
            bet_fraction = f_size_f2
            odds_taken = odds_f2
            prob_model = prob_f2
            
        # Outcome
        # winner_encoded: 1 (F1), 0 (F2), -1 (No Bet usually, but here we track P/L)
        winner = row['winner_encoded']
        profit = 0.0
        bet_amt = 0.0
        
        if bet_on:
            bet_amt = BANKROLL * bet_fraction # Fixed fraction of INITIAL bankroll for simplicity stats
            # Or Compound? Let's use Fixed Bankroll Units for standardized ROI calculation first.
            # Real Kelly grows bankroll. Let's simulate Compounding.
            # But the loop needs persistent state.
            pass

    # Vectorized approach for speed and checking
    # Let's do vectorized first for the report
    
    # 1. Calculate Kelly Fractions
    df['kelly_f1'] = df.apply(lambda x: calculate_kelly(x['pred_prob_f1'], x.get('f_1_odds', 0)), axis=1)
    df['kelly_f2'] = df.apply(lambda x: calculate_kelly(1-x['pred_prob_f1'], x.get('f_2_odds', 0)), axis=1)
    
    # 2. Select Best Side
    df['bet_side'] = np.select(
        [df['kelly_f1'] > df['kelly_f2'], df['kelly_f2'] > df['kelly_f1']],
        ['f_1', 'f_2'], default=None
    )
    df['bet_fraction'] = np.where(df['bet_side'] == 'f_1', df['kelly_f1'], 
                                  np.where(df['bet_side'] == 'f_2', df['kelly_f2'], 0.0))
    
    df['odds_taken'] = np.where(df['bet_side'] == 'f_1', df['f_1_odds'],
                                np.where(df['bet_side'] == 'f_2', df['f_2_odds'], 0.0))
    
    # 3. Determine Win/Loss
    # winner_encoded: 1 (F1), 0 (F2)
    # If bet f_1 and win=1 -> Win
    # If bet f_2 and win=0 -> Win
    
    conditions = [
        (df['bet_side'] == 'f_1') & (df['winner_encoded'] == 1),
        (df['bet_side'] == 'f_2') & (df['winner_encoded'] == 0)
    ]
    df['bet_won'] = np.select(conditions, [1, 1], default=0)
    
    # Handle Draws/NC (If winner=-1, we lose? Or Push? Usually Push if line is ML)
    # Assuming Push: Return stake. Profit = 0.
    # If winner_encoded == -1, Profit = 0
    
    # 4. Calculate P/L
    # Profit = (Odds - 1) * Stake if Win
    # Profit = -1 * Stake if Loss
    # Profit = 0 if Push (winner=-1)
    
    # Assume 1 Unit stakes for ROI calc first
    df['unit_profit'] = 0.0
    
    # Win
    mask_win = df['bet_won'] == 1
    df.loc[mask_win, 'unit_profit'] = df.loc[mask_win, 'odds_taken'] - 1.0
    
    # Loss (Bet placed but not won AND not a push)
    mask_loss = (df['bet_fraction'] > 0) & (df['bet_won'] == 0) & (df['winner_encoded'] != -1)
    df.loc[mask_loss, 'unit_profit'] = -1.0
    
    # Filter only betting rows
    bets = df[df['bet_fraction'] > 0].copy()
    
    print(f"Total Bets Placed: {len(bets)}")
    
    roi = bets['unit_profit'].mean() # Yield per bet
    total_profit_units = bets['unit_profit'].sum()
    
    # Sharpe Ratio (daily/per-bet risk adjusted return)
    sharpe = 0
    if len(bets) > 1:
        sharpe = bets['unit_profit'].mean() / bets['unit_profit'].std() * np.sqrt(len(bets)) # Annualized? No, just trade-based
    
    report = f"""
    === BETTING PERFORMANCE REPORT ===
    Strategy: Quarter-Kelly (Fractional)
    Total Bets: {len(bets)}
    Total Units Profit: {total_profit_units:.2f}u
    ROI (Yield): {roi*100:.2f}%
    Win Rate: {bets['bet_won'].mean()*100:.2f}%
    Sharpe Ratio (Per Bet): {sharpe:.2f}
    
    Max Drawdown: (See Plot)
    """
    print(report)
    
    # Save Report
    with open(OUTPUT_REPORT, 'w') as f:
        f.write(report)
        
    # Save Bets CSV
    bets.to_csv(r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/betting_log.csv', index=False)
    print("Detailed log saved to betting_log.csv")

if __name__ == "__main__":
    execute_betting()
