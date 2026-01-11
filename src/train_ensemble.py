import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss, accuracy_score
from datetime import timedelta

INPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_featured.csv'
OUTPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/model_predictions_ensemble.csv'

# Features (Same as before)
FEATURES = [
    'f_1_striking_elo', 'f_2_striking_elo',
    'f_1_grappling_elo', 'f_2_grappling_elo',
    'f_1_days_since_last', 'f_2_days_since_last',
    'f_1_ema_sig_strikes_succ', 'f_2_ema_sig_strikes_succ',
    'f_1_ema_takedown_succ', 'f_2_ema_takedown_succ',
    'f_1_ema_ctrl_time_sec', 'f_2_ema_ctrl_time_sec',
    'f_1_fighter_height_cm', 'f_2_fighter_height_cm',
    'f_1_fighter_reach_cm', 'f_2_fighter_reach_cm',
    'f_1_age', 'f_2_age'
]

def train_ensemble():
    print(f"Loading {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    df['event_date'] = pd.to_datetime(df['event_date'])
    
    # --- Feature Engineering Updates (Age) ---
    df['f_1_fighter_dob'] = pd.to_datetime(df['f_1_fighter_dob'], errors='coerce')
    df['f_2_fighter_dob'] = pd.to_datetime(df['f_2_fighter_dob'], errors='coerce')
    df['f_1_age'] = (df['event_date'] - df['f_1_fighter_dob']).dt.days / 365.25
    df['f_2_age'] = (df['event_date'] - df['f_2_fighter_dob']).dt.days / 365.25
    mean_age = pd.concat([df['f_1_age'], df['f_2_age']]).mean()
    df['f_1_age'] = df['f_1_age'].fillna(mean_age)
    df['f_2_age'] = df['f_2_age'].fillna(mean_age)

    # --- Feature Sanitization ---
    print("Sanitizing Feature Types...")
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].replace([np.inf, -np.inf], -1).fillna(-1)

    # --- Walk-Forward Setup ---
    start_date = pd.Timestamp('2010-01-01')
    end_date = df['event_date'].max()
    window_size = timedelta(days=90) # Re-train every 3 months
    
    current_date = start_date
    predictions = []
    
    print(f"Starting Walk-Forward Validation from {start_date.date()}...")
    
    window_count = 0
    
    while current_date < end_date:
        next_date = current_date + window_size
        
        # Split Masks
        # Train: All history up to current_date
        # Test: current_date to next_date (exclusive of next_date? strict expanding)
        # Actually in train.py logic was:
        # Train on < current_date
        # Test on [current_date, next_date)
        
        train_mask = (df['event_date'] < current_date) & (df['winner_encoded'] != -1)
        test_mask = (df['event_date'] >= current_date) & (df['event_date'] < next_date) & (df['winner_encoded'] != -1)
        
        X_train = df.loc[train_mask, FEATURES].copy().reset_index(drop=True)
        y_train = df.loc[train_mask, 'winner_encoded'].astype(int).copy().reset_index(drop=True)
        
        X_test = df.loc[test_mask, FEATURES].copy().reset_index(drop=True)
        y_test = df.loc[test_mask, 'winner_encoded'].astype(int).copy().reset_index(drop=True)
        test_idx = df.loc[test_mask].index
        
        # Valid Window Check
        if len(X_train) > 50 and y_train.nunique() > 1 and len(X_test) > 0:
            print(f"Window {current_date.date()}: Train {len(X_train)}, Test {len(X_test)}")
            
            # --- 1. CatBoost ---
            cb_params = {
                'iterations': 1000, 'depth': 6, 'learning_rate': 0.03,
                'loss_function': 'Logloss', 'verbose': False, 'allow_writing_files': False,
                'thread_count': 1, 'random_seed': 42
            }
            cb = CatBoostClassifier(**cb_params)
            cb.fit(X_train, y_train, cat_features=[])
            p_cb = cb.predict_proba(X_test)[:, 1]
            
            # --- 2. XGBoost ---
            xgb_model = xgb.XGBClassifier(
                n_estimators=500, max_depth=6, learning_rate=0.03,
                objective='binary:logistic', eval_metric='logloss',
                n_jobs=1, random_state=42, use_label_encoder=False
            )
            xgb_model.fit(X_train, y_train)
            p_xgb = xgb_model.predict_proba(X_test)[:, 1]
            
            # --- 3. LightGBM ---
            lgb_model = lgb.LGBMClassifier(
                n_estimators=500, max_depth=6, learning_rate=0.03,
                objective='binary', n_jobs=1, random_state=42, verbose=-1
            )
            lgb_model.fit(X_train, y_train)
            p_lgb = lgb_model.predict_proba(X_test)[:, 1]
            
            # --- Ensemble Average ---
            p_final = (p_cb + p_xgb + p_lgb) / 3.0
            
            # Store
            chunk = df.loc[test_idx].copy()
            chunk['pred_prob'] = p_final
            chunk['pred_prob_cb'] = p_cb
            chunk['pred_prob_xgb'] = p_xgb
            chunk['pred_prob_lgb'] = p_lgb
            predictions.append(chunk)

            window_count += 1
            
        current_date = next_date

    # Concatenate
    if predictions:
        print("Concatenating predictions...")
        final_df = pd.concat(predictions)
        
        # Metrics
        y_true = final_df['winner_encoded'].astype(int)
        y_prob = final_df['pred_prob']
        
        acc = accuracy_score(y_true, (y_prob > 0.5).astype(int))
        ll = log_loss(y_true, y_prob)
        
        print("=" * 30)
        print("Ensemble Results")
        print(f"Total Predictions: {len(final_df)}")
        print(f"Log Loss: {ll:.4f}")
        print(f"Accuracy: {acc:.4f}")
        print("=" * 30)
        
        final_df.to_csv(OUTPUT_FILE, index=False)
        print(f"Saved to {OUTPUT_FILE}")
    else:
        print("No predictions generated.")

if __name__ == "__main__":
    train_ensemble()
