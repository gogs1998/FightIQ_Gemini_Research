import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss

FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_featured.csv'

def test_diffs():
    print("Loading Data...")
    df = pd.read_csv(FILE)
    df['event_date'] = pd.to_datetime(df['event_date'])
    
    # Calculate Ages
    df['f_1_fighter_dob'] = pd.to_datetime(df['f_1_fighter_dob'], errors='coerce')
    df['f_2_fighter_dob'] = pd.to_datetime(df['f_2_fighter_dob'], errors='coerce')
    df['f_1_age'] = (df['event_date'] - df['f_1_fighter_dob']).dt.days / 365.25
    df['f_2_age'] = (df['event_date'] - df['f_2_fighter_dob']).dt.days / 365.25
    
    # Base Features (Raw)
    raw_feats = [
        'f_1_striking_elo', 'f_2_striking_elo',
        'f_1_grappling_elo', 'f_2_grappling_elo',
        'f_1_age', 'f_2_age',
        'f_1_fighter_reach_cm', 'f_2_fighter_reach_cm',
        'f_1_bmi', 'f_2_bmi',
        'f_1_sos', 'f_2_sos'
    ]
    
    # Create Diffs
    df['diff_striking_elo'] = df['f_1_striking_elo'] - df['f_2_striking_elo']
    df['diff_grappling_elo'] = df['f_1_grappling_elo'] - df['f_2_grappling_elo']
    df['diff_age'] = df['f_1_age'] - df['f_2_age']
    df['diff_reach'] = df['f_1_fighter_reach_cm'] - df['f_2_fighter_reach_cm']
    df['diff_bmi'] = df['f_1_bmi'] - df['f_2_bmi']
    df['diff_sos'] = df['f_1_sos'] - df['f_2_sos']
    
    diff_feats = [
        'diff_striking_elo', 'diff_grappling_elo', 
        'diff_age', 'diff_reach', 
        'diff_bmi', 'diff_sos'
    ]
    
    # Sanitize
    all_feats = raw_feats + diff_feats
    for c in all_feats:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
        
    # Validation Split (Pre-2024 vs 2024+)
    mask_train = (df['event_date'] < '2024-01-01') & (df['winner_encoded'] != -1)
    mask_test = (df['event_date'] >= '2024-01-01') & (df['winner_encoded'] != -1)
    
    X_train = df[mask_train]
    y_train = df.loc[mask_train, 'winner_encoded'].astype(int)
    X_test = df[mask_test]
    y_test = df.loc[mask_test, 'winner_encoded'].astype(int)
    
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    
    params = {
        'iterations': 500,
        'learning_rate': 0.03,
        'depth': 6,
        'loss_function': 'Logloss',
        'verbose': False,
        'thread_count': 1,
        'random_seed': 42
    }
    
    # 1. Raw Only
    print("\n--- Model A: Raw Features Only ---")
    model_a = CatBoostClassifier(**params)
    model_a.fit(X_train[raw_feats], y_train, cat_features=[], silent=True)
    loss_a = log_loss(y_test, model_a.predict_proba(X_test[raw_feats])[:, 1])
    print(f"LogLoss: {loss_a:.5f}")
    
    # 2. Diffs Only
    print("\n--- Model B: Diffs Only ---")
    model_b = CatBoostClassifier(**params)
    model_b.fit(X_train[diff_feats], y_train, cat_features=[], silent=True)
    loss_b = log_loss(y_test, model_b.predict_proba(X_test[diff_feats])[:, 1])
    print(f"LogLoss: {loss_b:.5f}")
    
    # 3. Combined
    print("\n--- Model C: Combined (Raw + Diffs) ---")
    model_c = CatBoostClassifier(**params)
    model_c.fit(X_train[raw_feats + diff_feats], y_train, cat_features=[], silent=True)
    loss_c = log_loss(y_test, model_c.predict_proba(X_test[raw_feats + diff_feats])[:, 1])
    print(f"LogLoss: {loss_c:.5f}")
    
    print("\nResults:")
    print(f"Raw: {loss_a:.5f}")
    print(f"Diff: {loss_b:.5f}")
    print(f"Comb: {loss_c:.5f}")

if __name__ == "__main__":
    test_diffs()
