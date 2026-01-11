import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss, accuracy_score

INPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_featured.csv'

# Constants
KELLY_FRACTION = 0.25

# Features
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

def calculate_kelly(prob_win, decimal_odds):
    if pd.isna(prob_win) or pd.isna(decimal_odds) or decimal_odds <= 1:
        return 0.0
    b = decimal_odds - 1
    q = 1.0 - prob_win
    f_star = (b * prob_win - q) / b
    return max(0.0, f_star * KELLY_FRACTION)

def run_holdout_ensemble():
    print(f"Loading {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    df['event_date'] = pd.to_datetime(df['event_date'])
    
    # --- Feature Updates (Age) ---
    df['f_1_fighter_dob'] = pd.to_datetime(df['f_1_fighter_dob'], errors='coerce')
    df['f_2_fighter_dob'] = pd.to_datetime(df['f_2_fighter_dob'], errors='coerce')
    df['f_1_age'] = (df['event_date'] - df['f_1_fighter_dob']).dt.days / 365.25
    df['f_2_age'] = (df['event_date'] - df['f_2_fighter_dob']).dt.days / 365.25
    mean_age = pd.concat([df['f_1_age'], df['f_2_age']]).mean()
    df['f_1_age'] = df['f_1_age'].fillna(mean_age)
    df['f_2_age'] = df['f_2_age'].fillna(mean_age)

    # --- Sanitization ---
    print("Sanitizing Feature Types...")
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].replace([np.inf, -np.inf], -1).fillna(-1)

    # --- Split ---
    split_date = pd.Timestamp('2024-01-01')
    mask_valid = df['winner_encoded'] != -1
    
    train_mask = (df['event_date'] < split_date) & mask_valid
    test_mask = (df['event_date'] >= split_date) & mask_valid
    
    X_train = df.loc[train_mask, FEATURES].copy().reset_index(drop=True)
    y_train = df.loc[train_mask, 'winner_encoded'].astype(int).copy().reset_index(drop=True)
    
    X_test = df.loc[test_mask, FEATURES].copy().reset_index(drop=True)
    y_test = df.loc[test_mask, 'winner_encoded'].astype(int).copy().reset_index(drop=True)
    
    meta_test = df.loc[test_mask].copy().reset_index(drop=True)
    
    print(f"Train Size: {len(X_train)} (Pre-2024)")
    print(f"Test Size: {len(X_test)} (2024-2025)")

    # --- 1. CatBoost ---
    print("Training CatBoost...")
    cb = CatBoostClassifier(iterations=1000, depth=6, learning_rate=0.03, loss_function='Logloss', verbose=False, thread_count=1)
    cb.fit(X_train, y_train, cat_features=[])
    p_cb = cb.predict_proba(X_test)[:, 1]

    # --- 2. XGBoost ---
    print("Training XGBoost...")
    xgb_model = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.03, objective='binary:logistic', n_jobs=1, random_state=42)
    xgb_model.fit(X_train, y_train)
    p_xgb = xgb_model.predict_proba(X_test)[:, 1]

    # --- 3. LightGBM ---
    print("Training LightGBM...")
    lgb_model = lgb.LGBMClassifier(n_estimators=500, max_depth=6, learning_rate=0.03, objective='binary', n_jobs=1, random_state=42, verbose=-1)
    lgb_model.fit(X_train, y_train)
    p_lgb = lgb_model.predict_proba(X_test)[:, 1]

    # --- Ensemble ---
    p_final = (p_cb + p_xgb + p_lgb) / 3.0
    
    # Store in meta
    meta_test['pred_prob_cb'] = p_cb
    meta_test['pred_prob_xgb'] = p_xgb
    meta_test['pred_prob_lgb'] = p_lgb
    meta_test['pred_prob_ens'] = p_final

    # --- Evaluation ---
    print("="*30)
    for name, p in [('CatBoost', p_cb), ('XGBoost', p_xgb), ('LightGBM', p_lgb), ('Ensemble', p_final)]:
        acc = accuracy_score(y_test, (p > 0.5).astype(int))
        ll = log_loss(y_test, p)
        print(f"{name}: Acc {acc:.4f}, LL {ll:.4f}")
    print("="*30)

    # --- Betting ROI (Ensemble) ---
    meta_test['kelly_f1'] = meta_test.apply(lambda x: calculate_kelly(x['pred_prob_ens'], x.get('f_1_odds', 0)), axis=1)
    meta_test['kelly_f2'] = meta_test.apply(lambda x: calculate_kelly(1-x['pred_prob_ens'], x.get('f_2_odds', 0)), axis=1)
    meta_test['bet_side'] = np.select([meta_test['kelly_f1'] > meta_test['kelly_f2'], meta_test['kelly_f2'] > meta_test['kelly_f1']], ['f_1', 'f_2'], default=None)
    meta_test['bet_fraction'] = np.where(meta_test['bet_side'] == 'f_1', meta_test['kelly_f1'], np.where(meta_test['bet_side'] == 'f_2', meta_test['kelly_f2'], 0.0))
    meta_test['odds_taken'] = np.where(meta_test['bet_side'] == 'f_1', meta_test['f_1_odds'], np.where(meta_test['bet_side'] == 'f_2', meta_test['f_2_odds'], 0.0))
    
    conditions = [(meta_test['bet_side'] == 'f_1') & (meta_test['winner_encoded'] == 1), (meta_test['bet_side'] == 'f_2') & (meta_test['winner_encoded'] == 0)]
    meta_test['bet_won'] = np.select(conditions, [1, 1], default=0)
    
    meta_test['unit_profit'] = 0.0
    mask_win = meta_test['bet_won'] == 1
    meta_test.loc[mask_win, 'unit_profit'] = meta_test.loc[mask_win, 'odds_taken'] - 1.0
    mask_loss = (meta_test['bet_fraction'] > 0) & (meta_test['bet_won'] == 0)
    meta_test.loc[mask_loss, 'unit_profit'] = -1.0
    
    bets = meta_test[meta_test['bet_fraction'] > 0]
    
    print(f"Ensemble Betting ROI (2024-2025):")
    print(f"Total Bets: {len(bets)}")
    print(f"Profit: {bets['unit_profit'].sum():.2f}u")
    if len(bets) > 0:
        print(f"ROI: {bets['unit_profit'].mean():.2%}")

if __name__ == "__main__":
    run_holdout_ensemble()
