import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.metrics import accuracy_score, log_loss

INPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_featured.csv'

# Constants
KELLY_FRACTION = 0.25
BANKROLL = 10000

# Features (Combined: Raw + Diffs)
FEATURES = [
    # Raw (Boruta)
    'f_1_striking_elo', 'f_1_grappling_elo', 
    'f_2_striking_elo', 
    'f_1_age', 'f_2_age',
    'f_1_fighter_reach_cm', 
    'f_2_fighter_reach_cm', 
    'f_1_bmi', 'f_2_bmi',
    'f_1_sos',
    # Diffs
    'diff_striking_elo', 
    'diff_grappling_elo', 
    'diff_age', 
    'diff_reach', 
    'diff_bmi', 
    'diff_sos'
]

def calculate_kelly(prob_win, decimal_odds):
    if pd.isna(prob_win) or pd.isna(decimal_odds) or decimal_odds <= 1:
        return 0.0
    b = decimal_odds - 1
    q = 1.0 - prob_win
    f_star = (b * prob_win - q) / b
    return max(0.0, f_star * KELLY_FRACTION)

def run_holdout():
    print("Loading Data...")
    df = pd.read_csv(INPUT_FILE)
    df['event_date'] = pd.to_datetime(df['event_date'])
    
    # Calculate Age (Copied logic)
    df['f_1_fighter_dob'] = pd.to_datetime(df['f_1_fighter_dob'], errors='coerce')
    df['f_2_fighter_dob'] = pd.to_datetime(df['f_2_fighter_dob'], errors='coerce')
    df['f_1_age'] = (df['event_date'] - df['f_1_fighter_dob']).dt.days / 365.25
    df['f_2_age'] = (df['event_date'] - df['f_2_fighter_dob']).dt.days / 365.25
    mean_age = pd.concat([df['f_1_age'], df['f_2_age']]).mean()
    df['f_1_age'] = df['f_1_age'].fillna(mean_age)
    df['f_2_age'] = df['f_2_age'].fillna(mean_age)
    
    # --- Feature Engineering: Differentials ---
    print("Calculating Differentials...")
    df['diff_striking_elo'] = df['f_1_striking_elo'] - df['f_2_striking_elo']
    df['diff_grappling_elo'] = df['f_1_grappling_elo'] - df['f_2_grappling_elo']
    df['diff_age'] = df['f_1_age'] - df['f_2_age']
    df['diff_reach'] = df['f_1_fighter_reach_cm'] - df['f_2_fighter_reach_cm']
    df['diff_bmi'] = df['f_1_bmi'] - df['f_2_bmi']
    df['diff_sos'] = df['f_1_sos'] - df['f_2_sos']
    
    # Sanitize
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].replace([np.inf, -np.inf], 0).fillna(0) # Default missing to 0 (neutral) for combined
        
    # Split
    # Train: < 2024
    # Test: >= 2024 (2024 and 2025)
    split_date = pd.Timestamp('2024-01-01')
    
    # Valid Targets only
    mask_valid = df['winner_encoded'] != -1
    
    train_mask = (df['event_date'] < split_date) & mask_valid
    test_mask = (df['event_date'] >= split_date) & mask_valid
    
    X_train = df.loc[train_mask, FEATURES].copy().reset_index(drop=True)
    y_train = df.loc[train_mask, 'winner_encoded'].astype(int).copy().reset_index(drop=True)
    
    X_test = df.loc[test_mask, FEATURES].copy().reset_index(drop=True)
    y_test = df.loc[test_mask, 'winner_encoded'].astype(int).copy().reset_index(drop=True)
    
    # Test Data Metadata (for betting)
    meta_test = df.loc[test_mask].copy().reset_index(drop=True)
    
    print(f"Train Size: {len(X_train)} (Pre-2024)")
    print(f"Test Size: {len(X_test)} (2024-2025)")
    
    # Train (Optimized Params)
    params = {
        'iterations': 1000, # Use more iterations for final model
        'learning_rate': 0.020683334801892023,
        'depth': 5,
        'l2_leaf_reg': 8,
        'random_strength': 2.0334498235345584,
        'bagging_temperature': 0.7975815137085528,
        'loss_function': 'Logloss',
        'eval_metric': 'Logloss',
        'verbose': False,
        'allow_writing_files': False,
        'random_seed': 42,
        'thread_count': 1 
    }
    
    model = CatBoostClassifier(**params)
    print("Training Model (Uncalibrated)...")
    model.fit(X_train, y_train, cat_features=[])
    
    # Predict
    probs = model.predict_proba(X_test)[:, 1]
    
    meta_test['pred_prob_f1'] = probs
    
    # Metrics
    acc = accuracy_score(y_test, (probs > 0.5).astype(int))
    ll = log_loss(y_test, probs)
    
    print("-" * 30)
    print(f"Holdout Results (2024-2025)")
    print(f"Accuracy: {acc:.4f}")
    print(f"Log Loss: {ll:.4f}")
    print("-" * 30)
    
    # Feature Importance
    print("Top Feature Importance:")
    fi = model.get_feature_importance()
    fi_df = pd.DataFrame({'feature': FEATURES, 'importance': fi}).sort_values('importance', ascending=False)
    print(fi_df.head(50))
    
    # Betting ROI (Quarter Kelly)
    meta_test['kelly_f1'] = meta_test.apply(lambda x: calculate_kelly(x['pred_prob_f1'], x.get('f_1_odds', 0)), axis=1)
    meta_test['kelly_f2'] = meta_test.apply(lambda x: calculate_kelly(1-x['pred_prob_f1'], x.get('f_2_odds', 0)), axis=1)
    
    meta_test['bet_side'] = np.select(
        [meta_test['kelly_f1'] > meta_test['kelly_f2'], meta_test['kelly_f2'] > meta_test['kelly_f1']],
        ['f_1', 'f_2'], default=None
    )
    
    meta_test['bet_fraction'] = np.where(meta_test['bet_side'] == 'f_1', meta_test['kelly_f1'], 
                                  np.where(meta_test['bet_side'] == 'f_2', meta_test['kelly_f2'], 0.0))
    
    meta_test['odds_taken'] = np.where(meta_test['bet_side'] == 'f_1', meta_test['f_1_odds'],
                                np.where(meta_test['bet_side'] == 'f_2', meta_test['f_2_odds'], 0.0))
    
    conditions = [
        (meta_test['bet_side'] == 'f_1') & (meta_test['winner_encoded'] == 1),
        (meta_test['bet_side'] == 'f_2') & (meta_test['winner_encoded'] == 0)
    ]
    meta_test['bet_won'] = np.select(conditions, [1, 1], default=0)
    
    meta_test['unit_profit'] = 0.0
    mask_win = meta_test['bet_won'] == 1
    meta_test.loc[mask_win, 'unit_profit'] = meta_test.loc[mask_win, 'odds_taken'] - 1.0
    mask_loss = (meta_test['bet_fraction'] > 0) & (meta_test['bet_won'] == 0)
    meta_test.loc[mask_loss, 'unit_profit'] = -1.0
    
    bets = meta_test[meta_test['bet_fraction'] > 0]
    
    print("-" * 30)
    print("Betting ROI (2024-2025) [Edge > 0.00]")
    print(f"Total Bets: {len(bets)}")
    print(f"Total Profit: {bets['unit_profit'].sum():.2f} units")
    if len(bets) > 0:
        print(f"ROI: {bets['unit_profit'].mean():.2%}")
    print("-" * 30)

    # --- High Edge Check ---
    meta_test['implied'] = 1 / meta_test['odds_taken']
    meta_test['prob'] = np.where(meta_test['bet_side']=='f_1', meta_test['pred_prob_f1'], 1-meta_test['pred_prob_f1'])
    meta_test['edge'] = meta_test['prob'] - meta_test['implied']
    
    # Filter for our "Golden Rule" (Edge > 0.20)
    high_edge = meta_test[meta_test['edge'] > 0.20].copy()
    
    print("\n" + "="*50)
    print("KELLY FRACTION SWEEP (Edge > 0.20)")
    print("="*50)
    print(f"{'Kelly':<10} | {'ROI':<10} | {'Profit':<10} | {'Max DD':<10} | {'Min Bank':<10}")
    print("-" * 60)
    
    fractions = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    
    best_res = None
    best_profit = -99999
    
    for k_frac in fractions:
        # Simulate Betting
        balance = 10000.0
        peak = 10000.0
        max_dd = 0.0
        min_balance = 10000.0
        
        profit_history = []
        
        # Calculate bet size for each row
        # b = decimal_odds - 1
        # f* = (bp - q) / b
        # bet_amt = bankroll * f* * k_frac
        
        # We need to simulate strictly chronologically to track bankroll!
        # Reset bankroll per run
        curr_bank = 10000.0
        
        for _, row in high_edge.iterrows():
            odds = row['odds_taken']
            prob = row['prob']
            b = odds - 1
            if b <= 0: continue
            q = 1 - prob
            f_star = (b * prob - q) / b
            
            wager_pct = max(0, f_star * k_frac)
            wager = curr_bank * wager_pct
            
            # Outcome
            won = (row['winner_encoded'] == 1 and row['bet_side'] == 'f_1') or \
                  (row['winner_encoded'] == 0 and row['bet_side'] == 'f_2')
                  
            if won:
                profit = wager * (odds - 1)
                curr_bank += profit
            else:
                profit = -wager
                curr_bank += profit
            
            # DD Stats
            if curr_bank > peak:
                 peak = curr_bank
            dd = (peak - curr_bank) / peak
            if dd > max_dd:
                max_dd = dd
            if curr_bank < min_balance:
                min_balance = curr_bank
                
        total_profit = curr_bank - 10000.0
        roi = total_profit / 10000.0 # This is Return on Capital, not turnover ROI.
        # But user usually asks for turnover ROI? 
        # Standardize: Let's report Return on Bankroll (Growth).
        
        print(f"{k_frac:<10.2f} | {roi:<10.2%} | {total_profit:<10.2f} | {max_dd:<10.2%} | {min_balance:<10.2f}")
    print("-" * 60)

if __name__ == "__main__":
    run_holdout()
