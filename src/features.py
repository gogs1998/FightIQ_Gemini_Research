import pandas as pd
import numpy as np
from collections import defaultdict
from tqdm import tqdm

INPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_cleaned.csv'
OUTPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_featured.csv'

# Constants
K_FACTOR = 32
INITIAL_ELO = 1000
EMA_ALPHA = 0.3 # Weight for recent fight (30% - Recency Bias)

# Feature columns to track with EMA
EMA_COLS_SOURCE = [
    'sig_strikes_succ', 'sig_strikes_att',
    'total_strikes_succ', 'total_strikes_att',
    'takedown_succ', 'takedown_att',
    'submission_att', 'knockdowns',
    'ctrl_time_sec'
]

def calculate_elo_prob(r1, r2):
    return 1.0 / (1 + 10 ** ((r2 - r1) / 400.0))

def update_elo_margin(f_curr_elo, o_curr_elo, stat_row, k=K_FACTOR):
    """
    Advanced Split-Elo Update based on Margin of Victory (Gemini Logic).
    """
    # --- Striking Elo Update ---
    # Sig Strike Differential + Knockdown weighted bonus
    # We use .get with default 0 to handle missing data safely
    s_succ_f = pd.to_numeric(stat_row.get('f_1_sig_strikes_succ', 0), errors='coerce') or 0
    s_succ_o = pd.to_numeric(stat_row.get('f_2_sig_strikes_succ', 0), errors='coerce') or 0
    
    kd_f = pd.to_numeric(stat_row.get('f_1_knockdowns', 0), errors='coerce') or 0
    kd_o = pd.to_numeric(stat_row.get('f_2_knockdowns', 0), errors='coerce') or 0
    
    str_diff = s_succ_f - s_succ_o
    kd_diff = (kd_f - kd_o) * 10
    
    # Sigmoid for "Actual Score"
    s_striking = 1 / (1 + np.exp(-(str_diff + kd_diff) / 10.0))
    
    # Expected Score
    e_striking = 1 / (1 + 10 ** ((o_curr_elo - f_curr_elo) / 400.0))
    
    # New Rating
    new_str_elo = f_curr_elo + k * (s_striking - e_striking)
    return new_str_elo

def process_features():
    print(f"Loading {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    df['event_date'] = pd.to_datetime(df['event_date'])
    
    print("Initializing Feature Engineering...")
    
    # State tracking
    # Elo: {fighter_name: rating}
    striking_elo = defaultdict(lambda: INITIAL_ELO)
    grappling_elo = defaultdict(lambda: INITIAL_ELO)
    
    # EMA History: {fighter_name: {feature: value}}
    fighter_ema = defaultdict(lambda: {c: 0.0 for c in EMA_COLS_SOURCE})
    
    # Rust: {fighter_name: last_fight_date}
    last_fight_date = {}

    # SOS & Record Tracking
    fighter_record = defaultdict(lambda: {'w': 0, 't': 0})
    fighter_sos = defaultdict(lambda: {'sum_opp_wr': 0.0, 'n_opp': 0})
    
    # Store new columns
    new_features = []
    
    # Iterate chronologically
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        f1 = row['f_1_name']
        f2 = row['f_2_name']
        date = row['event_date']
        
        # 1. RETRIEVE Current State (Pre-Fight)
        f1_str_elo = striking_elo[f1]
        f2_str_elo = striking_elo[f2]
        f1_grp_elo = grappling_elo[f1]
        f2_grp_elo = grappling_elo[f2]
        
        f1_ema = fighter_ema[f1].copy()
        f2_ema = fighter_ema[f2].copy()
        
        # Rust
        f1_days_since = (date - last_fight_date.get(f1, date)).days
        f2_days_since = (date - last_fight_date.get(f2, date)).days
        
        # 2. STORE Features for this row
        feat_row = {
            'f_1_striking_elo': f1_str_elo,
            'f_2_striking_elo': f2_str_elo,
            'f_1_grappling_elo': f1_grp_elo,
            'f_2_grappling_elo': f2_grp_elo,
            'f_1_days_since_last': f1_days_since if f1 in last_fight_date else -1, # -1 for debut
            'f_2_days_since_last': f2_days_since if f2 in last_fight_date else -1,
            'f_1_weight_class_rank': row.get('f_1_weight_class_rank', -1), # Pass through if exists
        }
        
        # --- SOS Feature ---
        # Average Win Rate of Opponents Faced
        f1_sos = (fighter_sos[f1]['sum_opp_wr'] / fighter_sos[f1]['n_opp']) if fighter_sos[f1]['n_opp'] > 0 else 0.5
        f2_sos = (fighter_sos[f2]['sum_opp_wr'] / fighter_sos[f2]['n_opp']) if fighter_sos[f2]['n_opp'] > 0 else 0.5
        
        feat_row['f_1_sos'] = f1_sos
        feat_row['f_2_sos'] = f2_sos
        
        # --- BMI Feature (Weight / Height^2) ---
        # Using lbs from cleaned data
        def calc_bmi(h_cm, w_lbs):
            h_m = float(h_cm) / 100.0
            w_kg = float(w_lbs) * 0.453592
            if h_m > 0 and w_kg > 0:
                return w_kg / (h_m ** 2)
            return 0 # Invalid
            
        feat_row['f_1_bmi'] = calc_bmi(row.get('f_1_fighter_height_cm', 0), row.get('f_1_fighter_weight_lbs', 0))
        feat_row['f_2_bmi'] = calc_bmi(row.get('f_2_fighter_height_cm', 0), row.get('f_2_fighter_weight_lbs', 0))
        
        # Add EMA features (e.g. f_1_ema_sig_strikes_succ)
        for c in EMA_COLS_SOURCE:
            feat_row[f'f_1_ema_{c}'] = f1_ema[c]
            feat_row[f'f_2_ema_{c}'] = f2_ema[c]
            
        new_features.append(feat_row)
        
        # 3. UPDATE State (Post-Fight)
        
        # --- Elo Update (Advanced Margin-Based) ---
        try:
            # 1. Striking Elo Update (Symmetric)
            # F1 Perspective
            row_f1_persp = row  # F1 is F1
            new_f1_str = update_elo_margin(f1_str_elo, f2_str_elo, row_f1_persp)
            
            # F2 Perspective (We flip the inputs)
            # For F2, 'f_1_sig_strikes' is THEIR opponent (F1). We need to verify input map.
            # actually margin function expects 'f_1' keys to be the PRIMARY fighter.
            # So for F2 update, we need to pretend F2 is F1.
            score_diff_f2 = (pd.to_numeric(row.get('f_2_sig_strikes_succ', 0), errors='coerce') - 
                             pd.to_numeric(row.get('f_1_sig_strikes_succ', 0), errors='coerce'))
            kd_diff_f2 = (pd.to_numeric(row.get('f_2_knockdowns', 0), errors='coerce') - 
                          pd.to_numeric(row.get('f_1_knockdowns', 0), errors='coerce')) * 10
            
            s_striking_f2 = 1 / (1 + np.exp(-(score_diff_f2 + kd_diff_f2) / 10.0))
            e_striking_f2 = 1 / (1 + 10 ** ((f1_str_elo - f2_str_elo) / 400.0))
            new_f2_str = f2_str_elo + K_FACTOR * (s_striking_f2 - e_striking_f2)
            
            # 2. Grappling Elo (Simplified control time ratio)
            c1 = pd.to_numeric(row.get('f_1_ctrl_time_sec', 0), errors='coerce') or 0
            c2 = pd.to_numeric(row.get('f_2_ctrl_time_sec', 0), errors='coerce') or 0
            total_ctrl = c1 + c2 + 1.0
            
            # F1 Score
            s_grap_f1 = c1 / total_ctrl
            e_grap_f1 = 1 / (1 + 10 ** ((f2_grp_elo - f1_grp_elo) / 400.0))
            new_f1_grp = f1_grp_elo + K_FACTOR * (s_grap_f1 - e_grap_f1)
            
            # F2 Score
            s_grap_f2 = c2 / total_ctrl
            e_grap_f2 = 1 / (1 + 10 ** ((f1_grp_elo - f2_grp_elo) / 400.0))
            new_f2_grp = f2_grp_elo + K_FACTOR * (s_grap_f2 - e_grap_f2)
            
            # Commit
            striking_elo[f1] = new_f1_str
            striking_elo[f2] = new_f2_str
            grappling_elo[f1] = new_f1_grp
            grappling_elo[f2] = new_f2_grp
            
            # --- EMA Update ---
            for c in EMA_COLS_SOURCE:
                # Get current fight stats
                val1 = get_val(row, f'f_1_{c}')
                val2 = get_val(row, f'f_2_{c}')
                
                # Update
                fighter_ema[f1][c] = (1 - EMA_ALPHA) * f1_ema[c] + EMA_ALPHA * val1
                fighter_ema[f2][c] = (1 - EMA_ALPHA) * f2_ema[c] + EMA_ALPHA * val2
                
            # --- Rust Update ---
            last_fight_date[f1] = date
            last_fight_date[f2] = date
            
        except Exception as e:
            # If data is missing for a row, skip updates but keep prev state
            pass

        # --- SOS & Record Update (Separate Block) ---
        try:
            # 1. Get current win rates (pre-update) to credit to opponent
            f1_wr = (fighter_record[f1]['w'] / fighter_record[f1]['t']) if fighter_record[f1]['t'] > 0 else 0.5
            f2_wr = (fighter_record[f2]['w'] / fighter_record[f2]['t']) if fighter_record[f2]['t'] > 0 else 0.5
            
            # 2. Update SOS accumulators for the fighters involved
            fighter_sos[f1]['sum_opp_wr'] += f2_wr
            fighter_sos[f1]['n_opp'] += 1
            
            fighter_sos[f2]['sum_opp_wr'] += f1_wr
            fighter_sos[f2]['n_opp'] += 1
            
            # 3. Update Wins/Total
            win = row['winner_encoded']
            if win == 1:
                fighter_record[f1]['w'] += 1
            elif win == 0:
                fighter_record[f2]['w'] += 1
            
            fighter_record[f1]['t'] += 1
            fighter_record[f2]['t'] += 1
        except Exception as e:
            print(f"SOS Update Error: {e}")

    # Merge features back
    print("Merging features...")
    feat_df = pd.DataFrame(new_features)
    final_df = pd.concat([df.reset_index(drop=True), feat_df], axis=1)
    
    print(f"Saving to {OUTPUT_FILE}...")
    final_df.to_csv(OUTPUT_FILE, index=False)
    print("Done.")

if __name__ == "__main__":
    process_features()
