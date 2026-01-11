import pandas as pd
import numpy as np

INPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/model_predictions.csv'
EDGE_THRESHOLD = 0.20

def run_analysis():
    print(f"Loading {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    df['event_date'] = pd.to_datetime(df['event_date'])
    
    # Modern Era
    df = df[df['event_date'] >= '2024-01-01'].copy()
    
    # Calculate Edge (Uncalibrated)
    df['implied_f1'] = 1.0 / df['f_1_odds']
    df['implied_f2'] = 1.0 / df['f_2_odds']
    
    # train.py column check
    col = 'pred_prob_f1' if 'pred_prob_f1' in df.columns else 'pred_prob'
    
    df['edge_f1'] = df[col] - df['implied_f1']
    df['edge_f2'] = (1 - df[col]) - df['implied_f2']
    
    # Filter for High Edge Bets
    mask_bet_f1 = (df['edge_f1'] > EDGE_THRESHOLD)
    mask_bet_f2 = (df['edge_f2'] > EDGE_THRESHOLD)
    
    # Collect Bets
    bets = []
    
    # F1 Bets
    f1_bets = df[mask_bet_f1].copy()
    f1_bets['bet_on'] = 'Fighter 1'
    f1_bets['odds'] = f1_bets['f_1_odds']
    f1_bets['my_prob'] = f1_bets[col]
    f1_bets['won'] = f1_bets['winner_encoded'] == 1
    bets.append(f1_bets)
    
    # F2 Bets
    f2_bets = df[mask_bet_f2].copy()
    f2_bets['bet_on'] = 'Fighter 2'
    f2_bets['odds'] = f2_bets['f_2_odds']
    f2_bets['my_prob'] = 1 - f2_bets[col]
    f2_bets['won'] = f2_bets['winner_encoded'] == 0
    bets.append(f2_bets)
    
    all_bets = pd.concat(bets)
    
    if len(all_bets) == 0:
        print("No bets found.")
        return

    print("=" * 40)
    print(f"ANALYSIS OF BETS WITH EDGE > {EDGE_THRESHOLD}")
    print("=" * 40)
    print(f"Total Bets: {len(all_bets)}")
    print(f"Average Odds: {all_bets['odds'].mean():.2f} (+{(all_bets['odds'].mean()-1)*100:.0f})")
    print(f"Implied Win Prob (Market): {1/all_bets['odds'].mean():.2%}")
    print(f"Actual Win Rate (Our Result): {all_bets['won'].mean():.2%}")
    print("-" * 40)
    print(f"Comparison: We are winning {all_bets['won'].mean():.2%} of bets")
    print(f"The market expected us to win {1/all_bets['odds'].mean():.2%}")
    print(f"Alpha: +{all_bets['won'].mean() - (1/all_bets['odds'].mean()):.2%} above expectation")
    print("=" * 40)
    
    # Show examples
    print("\nSample Big Wins:")
    wins = all_bets[all_bets['won'] == True].sort_values('odds', ascending=False).head(5)
    for _, row in wins.iterrows():
        print(f"  - Won @ {row['odds']} (Implied {1/row['odds']:.1%}) | Model: {row['my_prob']:.1%}")

if __name__ == "__main__":
    run_analysis()
