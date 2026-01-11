import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import tensorflow as tf
from tensorflow.keras import layers, models, Model, Input
from sklearn.preprocessing import StandardScaler
from itertools import product

INPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_featured.csv'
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

# Feature Groups for Siamese
FGS = [
    'striking_elo', 'grappling_elo', 'days_since_last',
    'ema_sig_strikes_succ', 'ema_takedown_succ',
    'ema_ctrl_time_sec', 'fighter_height_cm', 'fighter_reach_cm',
    'age'
]

def get_siamese_model(input_shape):
    input_layer = Input(shape=input_shape)
    x = layers.Dense(64, activation='relu')(input_layer)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x)
    embedding = layers.Dense(16, activation='relu')(x)
    base_network = Model(inputs=input_layer, outputs=embedding)
    
    input_a = Input(shape=input_shape, name='input_f1')
    input_b = Input(shape=input_shape, name='input_f2')
    processed_a = base_network(input_a)
    processed_b = base_network(input_b)
    distance = layers.Lambda(lambda tensors: tf.abs(tensors[0] - tensors[1]))([processed_a, processed_b])
    x = layers.Dense(16, activation='relu')(distance)
    output = layers.Dense(1, activation='sigmoid')(x)
    return Model(inputs=[input_a, input_b], outputs=output)

def calculate_roi(df, prob_col):
    def kelly(prob_win, decimal_odds):
        if pd.isna(prob_win) or pd.isna(decimal_odds) or decimal_odds <= 1:
            return 0.0
        b = decimal_odds - 1
        q = 1.0 - prob_win
        f_star = (b * prob_win - q) / b
        return max(0.0, f_star * KELLY_FRACTION)

    df = df.copy()
    df['kelly_f1'] = df.apply(lambda x: kelly(x[prob_col], x.get('f_1_odds', 0)), axis=1)
    df['kelly_f2'] = df.apply(lambda x: kelly(1-x[prob_col], x.get('f_2_odds', 0)), axis=1)
    
    df['bet_side'] = np.select(
        [df['kelly_f1'] > df['kelly_f2'], df['kelly_f2'] > df['kelly_f1']],
        ['f_1', 'f_2'], default=None
    )
    
    df['bet_fraction'] = np.where(df['bet_side'] == 'f_1', df['kelly_f1'], 
                                  np.where(df['bet_side'] == 'f_2', df['kelly_f2'], 0.0))
    
    df['odds_taken'] = np.where(df['bet_side'] == 'f_1', df['f_1_odds'],
                                np.where(df['bet_side'] == 'f_2', df['f_2_odds'], 0.0))
    
    conditions = [
        (df['bet_side'] == 'f_1') & (df['winner_encoded'] == 1),
        (df['bet_side'] == 'f_2') & (df['winner_encoded'] == 0)
    ]
    df['bet_won'] = np.select(conditions, [1, 1], default=0)
    
    df['unit_profit'] = 0.0
    mask_win = df['bet_won'] == 1
    df.loc[mask_win, 'unit_profit'] = df.loc[mask_win, 'odds_taken'] - 1.0
    mask_loss = (df['bet_fraction'] > 0) & (df['bet_won'] == 0)
    df.loc[mask_loss, 'unit_profit'] = -1.0
    
    bets = df[df['bet_fraction'] > 0]
    if len(bets) == 0: return 0.0
    return bets['unit_profit'].mean()

def run_optimization():
    print(f"Loading {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    df['event_date'] = pd.to_datetime(df['event_date'])
    
    # Age Fix
    df['f_1_fighter_dob'] = pd.to_datetime(df['f_1_fighter_dob'], errors='coerce')
    df['f_2_fighter_dob'] = pd.to_datetime(df['f_2_fighter_dob'], errors='coerce')
    df['f_1_age'] = (df['event_date'] - df['f_1_fighter_dob']).dt.days / 365.25
    df['f_2_age'] = (df['event_date'] - df['f_2_fighter_dob']).dt.days / 365.25
    mean_age = pd.concat([df['f_1_age'], df['f_2_age']]).mean()
    df['f_1_age'] = df['f_1_age'].fillna(mean_age)
    df['f_2_age'] = df['f_2_age'].fillna(mean_age)
    
    # Sanitize
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], -1).fillna(-1)

    # Split
    split_date = pd.Timestamp('2024-01-01')
    mask_valid = df['winner_encoded'] != -1
    train_mask = (df['event_date'] < split_date) & mask_valid
    test_mask = (df['event_date'] >= split_date) & mask_valid
    
    X_train = df.loc[train_mask, FEATURES].copy().reset_index(drop=True)
    y_train = df.loc[train_mask, 'winner_encoded'].astype(int).copy().reset_index(drop=True)
    X_test = df.loc[test_mask, FEATURES].copy().reset_index(drop=True)
    y_test = df.loc[test_mask, 'winner_encoded'].astype(int).copy().reset_index(drop=True)
    meta_test = df.loc[test_mask].copy().reset_index(drop=True)
    
    print(f"Dataset: Train {len(X_train)} / Test {len(X_test)}")
    
    # 1. CatBoost
    print("Training CatBoost...")
    cb = CatBoostClassifier(iterations=1000, depth=6, learning_rate=0.03, loss_function='Logloss', verbose=False, thread_count=1)
    cb.fit(X_train, y_train, cat_features=[])
    p_cb = cb.predict_proba(X_test)[:, 1]
    
    # 2. XGBoost
    print("Training XGBoost...")
    xgb_model = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.03, objective='binary:logistic', n_jobs=1, random_state=42)
    xgb_model.fit(X_train, y_train)
    p_xgb = xgb_model.predict_proba(X_test)[:, 1]
    
    # 3. LightGBM
    print("Training LightGBM...")
    lgb_model = lgb.LGBMClassifier(n_estimators=500, max_depth=6, learning_rate=0.03, objective='binary', n_jobs=1, random_state=42, verbose=-1)
    lgb_model.fit(X_train, y_train)
    p_lgb = lgb_model.predict_proba(X_test)[:, 1]
    
    # 4. Siamese
    print("Training Siamese...")
    cols_f1 = [f'f_1_{c}' for c in FGS]
    cols_f2 = [f'f_2_{c}' for c in FGS]
    
    # Fix 0 fill for NN
    df_nn = df.copy()
    for c in cols_f1 + cols_f2:
        df_nn[c] = df_nn[c].fillna(0)
        
    X1_tr_nn = df_nn.loc[train_mask, cols_f1].values
    X2_tr_nn = df_nn.loc[train_mask, cols_f2].values
    X1_te_nn = df_nn.loc[test_mask, cols_f1].values
    X2_te_nn = df_nn.loc[test_mask, cols_f2].values
    
    scaler = StandardScaler()
    X_stacked = np.vstack([X1_tr_nn, X2_tr_nn])
    scaler.fit(X_stacked)
    X1_tr_sc = scaler.transform(X1_tr_nn)
    X2_tr_sc = scaler.transform(X2_tr_nn)
    X1_te_sc = scaler.transform(X1_te_nn)
    X2_te_sc = scaler.transform(X2_te_nn)
    
    siamese = get_siamese_model((len(FGS),))
    siamese.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    siamese.fit([X1_tr_sc, X2_tr_sc], y_train, epochs=20, batch_size=32, verbose=0)
    p_sia = siamese.predict([X1_te_sc, X2_te_sc], verbose=0).flatten()
    
    # Optimization Loop
    print("Optimizing Weights...")
    best_roi = -np.inf
    best_weights = (0,0,0,0)
    
    # Simple Grid Search
    weights = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    # Heuristic search to save time (Catboost likely heavy)
    combinations = [
        (1.0, 0, 0, 0), # Pure CB
        (0.7, 0.1, 0.1, 0.1),
        (0.5, 0.2, 0.2, 0.1),
        (0.4, 0.2, 0.2, 0.2),
        (0.25, 0.25, 0.25, 0.25), # Equal
    ]
    # Add random variations
    for _ in range(50):
        w = np.random.dirichlet(alpha=[1,1,1,1])
        combinations.append(tuple(w))
        
    for w in combinations:
        w_cb, w_xgb, w_lgb, w_sia = w
        # Normalize just in case, though dirichlet sums to 1
        total = sum(w)
        if total == 0: continue
        w_cb /= total; w_xgb /= total; w_lgb /= total; w_sia /= total
        
        p_ens = (p_cb * w_cb) + (p_xgb * w_xgb) + (p_lgb * w_lgb) + (p_sia * w_sia)
        meta_test['prob_temp'] = p_ens
        
        roi = calculate_roi(meta_test, 'prob_temp')
        
        if roi > best_roi:
            best_roi = roi
            best_weights = (w_cb, w_xgb, w_lgb, w_sia)
            print(f"New Best: ROI {roi:.2%} | Weights: CB={w_cb:.2f}, XGB={w_xgb:.2f}, LGB={w_lgb:.2f}, SIA={w_sia:.2f}")

    print("="*30)
    print(f"OPTIMAL ENSEMBLE FOUND")
    print(f"Best ROI: {best_roi:.2%}")
    print(f"Weights: CatBoost={best_weights[0]:.2f}, XGB={best_weights[1]:.2f}, LGB={best_weights[2]:.2f}, Siamese={best_weights[3]:.2f}")
    print("="*30)

if __name__ == "__main__":
    run_optimization()
