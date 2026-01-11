import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, Model, Input
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, accuracy_score

INPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_featured.csv'
KELLY_FRACTION = 0.25

# --- Features (Split by Fighter) ---
FEATURES_ALL = [
    'striking_elo', 'grappling_elo', 'days_since_last',
    'ema_sig_strikes_succ', 'ema_takedown_succ',
    'ema_ctrl_time_sec', 'fighter_height_cm', 'fighter_reach_cm',
    'age'
]

# We need to map these to the f_1_ and f_2_ columns
FGS = FEATURES_ALL

def get_siamese_model(input_shape):
    # Base Network (Shared Weights)
    input_layer = Input(shape=input_shape)
    x = layers.Dense(64, activation='relu')(input_layer)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x)
    embedding = layers.Dense(16, activation='relu')(x) # 16-dim Fighter Embedding
    
    base_network = Model(inputs=input_layer, outputs=embedding)
    
    # Inputs for Fighter 1 and Fighter 2
    input_a = Input(shape=input_shape, name='input_f1')
    input_b = Input(shape=input_shape, name='input_f2')
    
    # Process both through shared network
    processed_a = base_network(input_a)
    processed_b = base_network(input_b)
    
    # Distance/Difference Layer
    # L1 Distance: |A - B|
    distance = layers.Lambda(lambda tensors: tf.abs(tensors[0] - tensors[1]))([processed_a, processed_b])
    
    # Prediction Layer
    # Concatenate difference with raw embeddings for context? Or just difference.
    # Plan specified: Output: Sigmoid(Dense(Diff))
    x = layers.Dense(16, activation='relu')(distance)
    output = layers.Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=[input_a, input_b], outputs=output)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def calculate_kelly(prob_win, decimal_odds):
    if pd.isna(prob_win) or pd.isna(decimal_odds) or decimal_odds <= 1:
        return 0.0
    b = decimal_odds - 1
    q = 1.0 - prob_win
    f_star = (b * prob_win - q) / b
    return max(0.0, f_star * KELLY_FRACTION)

def run_siamese_holdout():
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
    
    # --- Prepare Inputs (Split f_1 and f_2 features) ---
    cols_f1 = [f'f_1_{c}' for c in FGS]
    cols_f2 = [f'f_2_{c}' for c in FGS]
    
    print("Sanitizing...")
    # Fill NA
    for c in cols_f1 + cols_f2:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0) # Scaling will handle 0 better than -1 for NN
    
    # --- Split ---
    split_date = pd.Timestamp('2024-01-01')
    mask_valid = df['winner_encoded'] != -1
    
    train_mask = (df['event_date'] < split_date) & mask_valid
    test_mask = (df['event_date'] >= split_date) & mask_valid
    
    X1_train = df.loc[train_mask, cols_f1].values
    X2_train = df.loc[train_mask, cols_f2].values
    y_train = df.loc[train_mask, 'winner_encoded'].values.astype(int)
    
    X1_test = df.loc[test_mask, cols_f1].values
    X2_test = df.loc[test_mask, cols_f2].values
    y_test = df.loc[test_mask, 'winner_encoded'].values.astype(int)
    
    meta_test = df.loc[test_mask].copy().reset_index(drop=True)
    
    print(f"Train Size: {len(X1_train)}")
    print(f"Test Size: {len(X1_test)}")
    
    # --- Scaling (Critical for NNs) ---
    scaler = StandardScaler()
    # Stack to fit scaler on all fighter stats
    X_stacked = np.vstack([X1_train, X2_train])
    scaler.fit(X_stacked)
    
    X1_train_scaled = scaler.transform(X1_train)
    X2_train_scaled = scaler.transform(X2_train)
    X1_test_scaled = scaler.transform(X1_test)
    X2_test_scaled = scaler.transform(X2_test)
    
    # --- Train Siamese Network ---
    print("Training Siamese Network...")
    model = get_siamese_model(input_shape=(len(FGS),))
    
    # Early Stopping
    callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    history = model.fit(
        [X1_train_scaled, X2_train_scaled], y_train,
        validation_split=0.2,
        epochs=50,
        batch_size=32,
        callbacks=[callback],
        verbose=1
    )
    
    # --- Predict ---
    print("Predicting...")
    # Predict returns shape (N, 1), flatten it
    probs = model.predict([X1_test_scaled, X2_test_scaled]).flatten()
    
    # --- Eval ---
    acc = accuracy_score(y_test, (probs > 0.5).astype(int))
    ll = log_loss(y_test, probs)
    print("="*30)
    print(f"Siamese Network Results (2024-2025)")
    print(f"Accuracy: {acc:.4f}")
    print(f"Log Loss: {ll:.4f}")
    print("="*30)
    
    # --- Betting ROI ---
    meta_test['pred_prob'] = probs
    meta_test['kelly_f1'] = meta_test.apply(lambda x: calculate_kelly(x['pred_prob'], x.get('f_1_odds', 0)), axis=1)
    meta_test['kelly_f2'] = meta_test.apply(lambda x: calculate_kelly(1-x['pred_prob'], x.get('f_2_odds', 0)), axis=1)
    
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
    print("Siamese Betting Performance")
    print(f"Total Bets: {len(bets)}")
    print(f"Profit: {bets['unit_profit'].sum():.2f}u")
    if len(bets) > 0:
        print(f"ROI: {bets['unit_profit'].mean():.2%}")
    print("-" * 30)

if __name__ == "__main__":
    run_siamese_holdout()
