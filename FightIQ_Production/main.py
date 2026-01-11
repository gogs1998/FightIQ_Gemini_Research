import pandas as pd
import numpy as np
import os
from catboost import CatBoostClassifier
from datetime import timedelta
from sklearn.metrics import log_loss, accuracy_score

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, 'data', 'UFC_full_data.csv')
PREDICTIONS_FILE = os.path.join(BASE_DIR, 'predictions.csv')

# Features (Combined: Raw + Diffs)
FEATURES = [
    # Raw
    'f_1_striking_elo', 'f_1_grappling_elo', 'f_2_striking_elo', 
    'f_1_age', 'f_2_age', 'f_1_fighter_reach_cm', 'f_2_fighter_reach_cm', 
    'f_1_bmi', 'f_2_bmi', 'f_1_sos',
    # Diffs
    'diff_striking_elo', 'diff_grappling_elo', 'diff_age', 
    'diff_reach', 'diff_bmi', 'diff_sos'
]

# Betting Constants
KELLY_FRACTION = 0.125
EDGE_THRESHOLD = 0.20

def calculate_kelly(prob_win, decimal_odds):
    if pd.isna(prob_win) or pd.isna(decimal_odds) or decimal_odds <= 1:
        return 0.0
    b = decimal_odds - 1
    q = 1.0 - prob_win
    f_star = (b * prob_win - q) / b
    return max(0.0, f_star * KELLY_FRACTION)

def feature_engineering(df):
    print("Performing Feature Engineering...")
    df['event_date'] = pd.to_datetime(df['event_date'])
    
    # Ages
    df['f_1_fighter_dob'] = pd.to_datetime(df['f_1_fighter_dob'], errors='coerce')
    df['f_2_fighter_dob'] = pd.to_datetime(df['f_2_fighter_dob'], errors='coerce')
    df['f_1_age'] = (df['event_date'] - df['f_1_fighter_dob']).dt.days / 365.25
    df['f_2_age'] = (df['event_date'] - df['f_2_fighter_dob']).dt.days / 365.25
    
    # Differentials
    df['diff_striking_elo'] = df['f_1_striking_elo'] - df['f_2_striking_elo']
    df['diff_grappling_elo'] = df['f_1_grappling_elo'] - df['f_2_grappling_elo']
    df['diff_age'] = df['f_1_age'] - df['f_2_age']
    df['diff_reach'] = df['f_1_fighter_reach_cm'] - df['f_2_fighter_reach_cm']
    df['diff_bmi'] = df['f_1_bmi'] - df['f_2_bmi']
    df['diff_sos'] = df['f_1_sos'] - df['f_2_sos']
    
    # Sanitize
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].replace([np.inf, -np.inf], 0).fillna(0)
        
    return df

def run_pipeline():
    if not os.path.exists(DATA_FILE):
        print(f"Error: Data file not found at {DATA_FILE}")
        return

    print(f"Loading data from {DATA_FILE}...")
    df = pd.read_csv(DATA_FILE)
    df = feature_engineering(df)
    
    # Prediction Window: 2020-2025
    start_date = pd.Timestamp('2020-01-01')
    end_date = df['event_date'].max() + timedelta(days=1)
    
    print(f"Starting Annual Walk-Forward Validation (Test Start: {start_date})...")
    
    current_date = start_date
    window_size_days = 90
    all_preds = []
    
    # Train/Predict Loop
    count = 0
    while current_date < end_date:
        next_date = current_date + timedelta(days=window_size_days)
        
        train_mask = (df['event_date'] < current_date) & (df['winner_encoded'] != -1)
        test_mask = (df['event_date'] >= current_date) & (df['event_date'] < next_date) & (df['winner_encoded'] != -1)
        
        X_train = df.loc[train_mask, FEATURES]
        y_train = df.loc[train_mask, 'winner_encoded']
        X_test = df.loc[test_mask, FEATURES]
        
        if len(X_train) > 100 and len(X_test) > 0 and y_train.nunique() > 1:
            if count % 5 == 0:
                print(f"Processing Window {current_date.date()} (Train Size: {len(X_train)})")
                
            model = CatBoostClassifier(
                iterations=1000, learning_rate=0.02, depth=5, l2_leaf_reg=8,
                loss_function='Logloss', verbose=False, allow_writing_files=False, random_seed=42
            )
            model.fit(X_train, y_train, cat_features=[])
            
            probs = model.predict_proba(X_test)[:, 1]
            
            chunk = df.loc[test_mask].copy()
            chunk['pred_prob_f1'] = probs
            all_preds.append(chunk)
            
        current_date = next_date
        count += 1
        
    if not all_preds:
        print("No predictions made.")
        return

    results = pd.concat(all_preds)
    results.to_csv(PREDICTIONS_FILE, index=False)
    print(f"Saved predictions to {PREDICTIONS_FILE}")
    
    # --- Performance Analysis ---
    calculate_performance(results)

def calculate_performance(df):
    print("\n--- Betting Performance Report ---")
    
    # Apply Strategy
    df['kelly_f1'] = df.apply(lambda x: calculate_kelly(x['pred_prob_f1'], x.get('f_1_odds', 0)), axis=1)
    df['kelly_f2'] = df.apply(lambda x: calculate_kelly(1-x['pred_prob_f1'], x.get('f_2_odds', 0)), axis=1)
    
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
    
    # Filter Bets
    bets = df[(df['bet_fraction'] > 0) & (df['edge'] > EDGE_THRESHOLD)].copy()
    
    # Simulate
    bankroll = 10000.0
    bets = bets.sort_values('event_date')
    
    years = sorted(bets['event_date'].dt.year.unique())
    print(f"{'Year':<6} | {'Bets':<5} | {'Profit':<12} | {'Growth':<8}")
    print("-" * 40)
    
    for year in years:
        y_bets = bets[bets['event_date'].dt.year == year]
        start_bank = bankroll
        
        for _, row in y_bets.iterrows():
            wager = bankroll * row['bet_fraction'] # Note: bet_fraction is already (kelly_frac * f_star)
            # wait, calculate_kelly returns f_star * KELLY_FRACTION. So yes.
            
            won = (row['winner_encoded'] == 1 and row['bet_side'] == 'f_1') or \
                  (row['winner_encoded'] == 0 and row['bet_side'] == 'f_2')
            
            if won:
                bankroll += wager * (row['odds_taken'] - 1)
            else:
                bankroll -= wager
                
        profit = bankroll - start_bank
        growth = (profit / start_bank) if start_bank > 0 else 0
        print(f"{year:<6} | {len(y_bets):<5} | {profit:<12.2f} | {growth:<8.1%}")
        
    print("-" * 40)
    print(f"Final Bankroll: ${bankroll:,.2f}")

if __name__ == "__main__":
    run_pipeline()
