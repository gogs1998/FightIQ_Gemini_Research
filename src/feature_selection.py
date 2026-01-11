import pandas as pd
import numpy as np
from boruta import BorutaPy
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

INPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_featured.csv'

# Candidate Features (Pure + Advanced)
FEATURES = [
    # Core Elo
    'f_1_striking_elo', 'f_2_striking_elo',
    'f_1_grappling_elo', 'f_2_grappling_elo',
    # Physical
    'f_1_fighter_height_cm', 'f_2_fighter_height_cm',
    'f_1_fighter_reach_cm', 'f_2_fighter_reach_cm',
    'f_1_age', 'f_2_age',
    # Advanced (To Test)
    'f_1_sos', 'f_2_sos',
    'f_1_bmi', 'f_2_bmi',
    # Rust
    'f_1_days_since_last', 'f_2_days_since_last',
    # EMAs (Sample)
    'f_1_ema_sig_strikes_succ', 'f_2_ema_sig_strikes_succ',
    'f_1_ema_takedown_succ', 'f_2_ema_takedown_succ',
    'f_1_ema_ctrl_time_sec', 'f_2_ema_ctrl_time_sec'
]

def run_boruta():
    print("Loading Data...")
    df = pd.read_csv(INPUT_FILE)
    df['event_date'] = pd.to_datetime(df['event_date'])
    
    # Calculate Age
    df['f_1_fighter_dob'] = pd.to_datetime(df['f_1_fighter_dob'], errors='coerce')
    df['f_2_fighter_dob'] = pd.to_datetime(df['f_2_fighter_dob'], errors='coerce')
    df['f_1_age'] = (df['event_date'] - df['f_1_fighter_dob']).dt.days / 365.25
    df['f_2_age'] = (df['event_date'] - df['f_2_fighter_dob']).dt.days / 365.25
    
    # Filter Training Data (< 2024)
    mask_train = (df['event_date'] < '2024-01-01') & (df['winner_encoded'] != -1)
    train_df = df[mask_train].copy()
    
    print(f"Training Data: {len(train_df)} rows")
    
    # Prepare X, y
    X = train_df[FEATURES].copy()
    y = train_df['winner_encoded'].astype(int).values
    
    # Impute NaNs (RF requires clean input)
    print("imputing NaNs...")
    X = X.replace([np.inf, -np.inf], np.nan)
    imputer = SimpleImputer(strategy='mean')
    X_np = imputer.fit_transform(X)
    
    # Define RF
    rf = RandomForestClassifier(
        n_jobs=-1, 
        class_weight='balanced', 
        max_depth=7, # Limit depth to avoid overfitting on noise
        random_state=42
    )
    
    # Define Boruta
    # verbose=2 (print steps)
    feat_selector = BorutaPy(rf, n_estimators='auto', verbose=2, random_state=42, max_iter=50)
    
    print("Starting Boruta Feature Selection...")
    feat_selector.fit(X_np, y)
    
    # Report
    print("\n" + "="*40)
    print("BORUTA CONFIRMED FEATURES")
    print("="*40)
    
    accepted = X.columns[feat_selector.support_].to_list()
    tentative = X.columns[feat_selector.support_weak_].to_list()
    rejected = X.columns[~(feat_selector.support_ | feat_selector.support_weak_)].to_list()
    
    print(f"CONFIRMED ({len(accepted)}):")
    for f in accepted:
        print(f"  + {f}")
        
    print(f"\nTENTATIVE ({len(tentative)}):")
    for f in tentative:
        print(f"  ? {f}")
        
    print(f"\nREJECTED ({len(rejected)}):")
    for f in rejected:
        print(f"  - {f}")
    print("="*40)

if __name__ == "__main__":
    run_boruta()
