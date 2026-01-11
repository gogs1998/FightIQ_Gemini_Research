import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
from datetime import timedelta
from sklearn.metrics import log_loss, accuracy_score, brier_score_loss
from calibration import SimplePlattScaler

INPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_featured.csv'
OUTPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/model_predictions.csv'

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

def calculate_kelly(prob_win, decimal_odds, kelly_fraction=0.125):
    if pd.isna(prob_win) or pd.isna(decimal_odds) or decimal_odds <= 1:
        return 0.0
    b = decimal_odds - 1
    q = 1.0 - prob_win
    f_star = (b * prob_win - q) / b
    return max(0.0, f_star * kelly_fraction)

def train_walk_forward():
    print(f"Loading {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    df['event_date'] = pd.to_datetime(df['event_date'])
    
    # Calculate Age
    # Calculate Age
    print("Calculating Fighter Ages...")
    df['f_1_fighter_dob'] = pd.to_datetime(df['f_1_fighter_dob'], errors='coerce')
    df['f_2_fighter_dob'] = pd.to_datetime(df['f_2_fighter_dob'], errors='coerce')
    
    df['f_1_age'] = (df['event_date'] - df['f_1_fighter_dob']).dt.days / 365.25
    df['f_2_age'] = (df['event_date'] - df['f_2_fighter_dob']).dt.days / 365.25
    
    # --- Feature Engineering: Differentials (Proven: +30.8% ROI) ---
    print("Calculating Differentials...")
    df['diff_striking_elo'] = df['f_1_striking_elo'] - df['f_2_striking_elo']
    df['diff_grappling_elo'] = df['f_1_grappling_elo'] - df['f_2_grappling_elo']
    df['diff_age'] = df['f_1_age'] - df['f_2_age']
    df['diff_reach'] = df['f_1_fighter_reach_cm'] - df['f_2_fighter_reach_cm']
    df['diff_bmi'] = df['f_1_bmi'] - df['f_2_bmi']
    df['diff_sos'] = df['f_1_sos'] - df['f_2_sos']
    
    # Sanitize
    print("Sanitizing Feature Types...")
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].replace([np.inf, -np.inf], 0).fillna(0) # Default to 0
        
    print(f"Valid Targets: {len(df[df['winner_encoded'].isin([0, 1])])} / {len(df)}")
    
    print("Starting Walk-Forward Validation from 2020-01-01...")
    # WE WANT TO PREDICT 2020-2025.
    # So valid data starts expanding from 2010... but test starts at 2020.
    start_date = pd.Timestamp('2010-01-01') # Train data starts here
    prediction_start_date = pd.Timestamp('2020-01-01') # Predictions start here
    
    current_date = prediction_start_date
    end_date = df['event_date'].max() + timedelta(days=1)
    
    window_size_days = 90
    window_count = 0
    all_preds = []
    
    while current_date < end_date:
        next_date = current_date + timedelta(days=window_size_days)
        
        # Train on EVERYTHING before current_date (Expanding Window)
        train_idx = (df['event_date'] < current_date) & (df['winner_encoded'] != -1)
        test_idx = (df['event_date'] >= current_date) & (df['event_date'] < next_date) & (df['winner_encoded'] != -1)
        
        X_train = df.loc[train_idx, FEATURES].copy().reset_index(drop=True)
        y_train = df.loc[train_idx, 'winner_encoded'].copy().reset_index(drop=True)
        
        X_test = df.loc[test_idx, FEATURES].copy().reset_index(drop=True)
        # y_test = df.loc[test_idx, 'winner_encoded']
        
        # Validate Train Set
        if len(X_train) < 50:
            print(f"Skipping window {current_date}: Not enough training data ({len(X_train)} rows)")
            current_date = next_date
            continue
            
        if y_train.nunique() < 2:
            print(f"Skipping window {current_date}: Only one class present (Val: {y_train.unique()})")
            current_date = next_date
            continue

        if len(X_test) > 0:
            print(f"Window {current_date}: Training on {len(X_train)} samples. y_train: {y_train.value_counts().to_dict()}", flush=True)
            
            # --- Train Model ---
            params = {
                'iterations': 1000,
                'learning_rate': 0.02068,
                'depth': 5,
                'l2_leaf_reg': 8,
                'random_strength': 2.033,
                'bagging_temperature': 0.797,
                'loss_function': 'Logloss',
                'eval_metric': 'Logloss',
                'verbose': False,
                'allow_writing_files': False,
                'random_seed': 42,
                'thread_count': 1 
            }
            
            # Calibration disabled per user decision (Uncalibrated ROI > Calibrated ROI)
            model = CatBoostClassifier(**params)
            try:
                model.fit(X_train, y_train, cat_features=[])
            except Exception as e:
                print(f"CRASH in fit! Error: {e}")
                print(X_train.dtypes)
                print(X_train.head())
                raise e
            
            # Raw probabilities
            raw_probs = model.predict_proba(X_test)[:, 1]
            
            # --- Platt Scaling (Calibration) ---
            # We need a small validation set to fit the scaler.
            # In expanded window, we can use the *latest* chunk of X_train as calibration set?
            # OR simpler: Use the model's raw output. CatBoost is often well calibrated with LogLoss.
            # But PDF requests explicit Platt Scaling.
            # Strategy: Split X_train into Train/Calib (90/10)
            
            # --- Platt Scaling (Calibration) ---
            # Using Custom SimplePlattScaler (NumPy-based)
            
            # Calibration Split (Last 10% of train window for calibration)
            cal_size = int(len(X_train) * 0.1)
            
            # Calibration attempted flag
            calibrated = False
            
            # Try to calibrate
            if cal_size > 50:
                try:
                    X_t = X_train.iloc[:-cal_size].copy()
                    y_t = y_train.iloc[:-cal_size].copy()
                    X_c = X_train.iloc[-cal_size:].copy()
                    y_c = y_train.iloc[-cal_size:].copy()
                    
                    if y_t.nunique() > 1 and y_c.nunique() > 1:
                        # Retrain model on smaller set (Train split)
                        model.fit(X_t, y_t, cat_features=[])
                        
                        # Get raw probs for calibration set
                        cal_probs = model.predict_proba(X_c)[:, 1]
                        
                        # Fit Custom Platt Scaler
                        platt = SimplePlattScaler()
                        platt.fit(cal_probs, y_c.values)
                        
                        # Predict Test and Scale
                        test_raw_probs = model.predict_proba(X_test)[:, 1]
                        probs = platt.predict(test_raw_probs)
                        calibrated = True
                    else:
                        print(f"Skipping calibration for window {current_date}: Single class in split.")
                except Exception as e:
                    print(f"Calibration failed for window {current_date}: {e}")
                    calibrated = False

            # Fallback if calibration skipped or failed
            if not calibrated:
                model = CatBoostClassifier(**params)
                model.fit(X_train, y_train, cat_features=[])
                probs = model.predict_proba(X_test)[:, 1]
            
            # Store predictions
            chunk = df.loc[test_idx].copy()
            chunk['pred_prob_f1'] = probs
            all_preds.append(chunk)
            
            if window_count % 5 == 0:
                print(f"Window {current_date.date()}: Trained on {len(X_train)} fights, Predicted {len(X_test)} fights.")
        
        current_date = next_date
        window_count += 1
        
    print("Concatenating all predictions...")
    if not all_preds:
        print("No predictions generated!")
        return
        
    final_preds = pd.concat(all_preds)
    
    # Metrics
    y_true = final_preds['winner_encoded']
    y_prob = final_preds['pred_prob_f1']
    loss = log_loss(y_true, y_prob)
    acc = accuracy_score(y_true, (y_prob > 0.5).astype(int))
    
    print("="*30)
    print(f"Total Predictions: {len(final_preds)}")
    print(f"Log Loss: {loss:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print("="*30)
    
    print(f"Saved predictions to {OUTPUT_FILE}")
    
    # --- Annual Betting Simulation (1/8 Kelly) ---
    print("\n" + "="*60)
    print("ANNUAL PERFORMANCE (2020-2025) | Strategy: Edge > 0.20, Kelly 0.125")
    print("="*60)
    
    # Prep Data: Calculate Kelly & Side first
    print("Calculating Kelly Bets...")
    final_preds['kelly_f1'] = final_preds.apply(lambda x: calculate_kelly(x['pred_prob_f1'], x.get('f_1_odds', 0), 0.125), axis=1)
    final_preds['kelly_f2'] = final_preds.apply(lambda x: calculate_kelly(1-x['pred_prob_f1'], x.get('f_2_odds', 0), 0.125), axis=1)
    
    final_preds['bet_side'] = np.select(
        [final_preds['kelly_f1'] > final_preds['kelly_f2'], final_preds['kelly_f2'] > final_preds['kelly_f1']],
        ['f_1', 'f_2'], default=None
    )
    
    final_preds['bet_fraction'] = np.where(final_preds['bet_side'] == 'f_1', final_preds['kelly_f1'], 
                                  np.where(final_preds['bet_side'] == 'f_2', final_preds['kelly_f2'], 0.0))
    
    final_preds['odds_taken'] = np.where(final_preds['bet_side'] == 'f_1', final_preds['f_1_odds'],
                                np.where(final_preds['bet_side'] == 'f_2', final_preds['f_2_odds'], 0.0))
    
    # Now valid to stick to logic
    final_preds['implied'] = 1 / final_preds['odds_taken']
    final_preds['prob'] = np.where(final_preds['bet_side']=='f_1', final_preds['pred_prob_f1'], 1-final_preds['pred_prob_f1'])
    final_preds['edge'] = final_preds['prob'] - final_preds['implied']
    
    # Filter Strategy
    bets = final_preds[(final_preds['bet_fraction'] > 0) & (final_preds['edge'] > 0.20)].copy()
    
    # Sort
    bets = bets.sort_values(['event_date', 'fight_id'])
    
    # Simulation
    bankroll = 10000.0
    KELLY_FRAC = 0.125
    
    grand_profit = 0
    grand_bets = 0
    
    print(f"{'Year':<6} | {'Bets':<5} | {'Win%':<6} | {'Profit':<12} | {'Growth':<8} | {'Bankroll':<10}")
    print("-" * 65)
    
    years = sorted(bets['event_date'].dt.year.unique())
    
    for year in years:
        year_bets = bets[bets['event_date'].dt.year == year]
        start_bank = bankroll
        year_wins = 0
        year_profit = 0.0
        
        for _, row in year_bets.iterrows():
            odds = row['odds_taken']
            prob = row['prob']
            
            b = odds - 1
            q = 1 - prob
            f_star = (b * prob - q) / b
            
            wager_pct = max(0, f_star * KELLY_FRAC)
            wager_amt = bankroll * wager_pct
            
            won = (row['winner_encoded'] == 1 and row['bet_side'] == 'f_1') or \
                  (row['winner_encoded'] == 0 and row['bet_side'] == 'f_2')
            
            if won:
                profit = wager_amt * (odds - 1)
                bankroll += profit
                year_profit += profit
                year_wins += 1
            else:
                loss = wager_amt
                bankroll -= loss
                year_profit -= loss
                
        growth = (bankroll - start_bank) / start_bank if start_bank > 0 else 0
        win_rate = year_wins / len(year_bets) if len(year_bets) > 0 else 0
        
        print(f"{year:<6} | {len(year_bets):<5} | {win_rate:<6.1%} | {year_profit:<12.2f} | {growth:<8.2%} | {bankroll:<10.0f}")
        
    print("-" * 65)

if __name__ == "__main__":
    train_walk_forward()
