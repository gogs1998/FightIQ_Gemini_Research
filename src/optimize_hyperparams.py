import optuna
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import log_loss
import logging

# Suppress Optuna logging to stdout to keep UI clean
optuna.logging.set_verbosity(optuna.logging.WARNING)

INPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_featured.csv'

# Boruta Selected Features (Confirmed + Tentative)
SELECTED_FEATURES = [
    'f_1_striking_elo', 'f_1_grappling_elo', 
    'f_2_striking_elo', # Tentative
    'f_1_age', 'f_2_age',
    'f_1_fighter_reach_cm', # Tentative
    'f_2_fighter_reach_cm', 
    'f_1_bmi', 'f_2_bmi',
    'f_1_sos'
]

# Load Data Globally
print(f"Loading {INPUT_FILE}...")
df = pd.read_csv(INPUT_FILE)
df['event_date'] = pd.to_datetime(df['event_date'])

# Calculate Age
df['f_1_fighter_dob'] = pd.to_datetime(df['f_1_fighter_dob'], errors='coerce')
df['f_2_fighter_dob'] = pd.to_datetime(df['f_2_fighter_dob'], errors='coerce')
df['f_1_age'] = (df['event_date'] - df['f_1_fighter_dob']).dt.days / 365.25
df['f_2_age'] = (df['event_date'] - df['f_2_fighter_dob']).dt.days / 365.25

# Filter Training Data (< 2024)
mask_train = (df['event_date'] < '2024-01-01') & (df['winner_encoded'] != -1)
data = df[mask_train].copy().reset_index(drop=True)

# Sanitize
for c in SELECTED_FEATURES:
    data[c] = pd.to_numeric(data[c], errors='coerce').fillna(-1)

print(f"Data Loaded: {len(data)} rows")

def objective(trial):
    # Define Search Space
    params = {
        'iterations': 500, # Reduced for speed
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'depth': trial.suggest_int('depth', 4, 8),
        'l2_leaf_reg': trial.suggest_int('l2_leaf_reg', 1, 9),
        'random_strength': trial.suggest_float('random_strength', 0, 5),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0, 1),
        'border_count': 128,
        'loss_function': 'Logloss',
        'verbose': False,
        'allow_writing_files': False,
        'thread_count': 1,
        'random_seed': 42
    }
    
    # Time Series Split (Walk-Forward)
    splits = [
        ('2021-01-01', '2022-01-01'),
        ('2022-01-01', '2023-01-01'),
        ('2023-01-01', '2024-01-01')
    ]
    
    scores = []
    
    for start, end in splits:
        mask_train = data['event_date'] < start
        mask_valid = (data['event_date'] >= start) & (data['event_date'] < end)
        
        X_train = data.loc[mask_train, SELECTED_FEATURES]
        y_train = data.loc[mask_train, 'winner_encoded'].astype(int)
        
        X_valid = data.loc[mask_valid, SELECTED_FEATURES]
        y_valid = data.loc[mask_valid, 'winner_encoded'].astype(int)
        
        if len(X_valid) < 50: continue
        
        model = CatBoostClassifier(**params)
        model.fit(X_train, y_train, cat_features=[], silent=True)
        
        probs = model.predict_proba(X_valid)[:, 1]
        loss = log_loss(y_valid, probs)
        scores.append(loss)
    
    mean_score = np.mean(scores)
    print(f"Trial {trial.number}: {mean_score:.5f}")
    return mean_score

if __name__ == "__main__":
    print("Optimization Started...")
    
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=20) # 20 trials for speed, can increase
    
    print("\n" + "="*40)
    print("BEST HYPERPARAMETERS FOUND")
    print("="*40)
    print(f"Best LogLoss: {study.best_value:.5f}")
    print("Params:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")
    print("="*40)
