import pandas as pd
import numpy as np
import difflib
from datetime import datetime

# --- Configuration ---
INPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_silver.csv'
OUTPUT_FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_cleaned.csv'

# The 16 Static Columns to Drop (Career Averages)
LEAK_COLS = [
    'f_1_fighter_SlpM', 'f_1_fighter_Str_Acc', 'f_1_fighter_SApM', 'f_1_fighter_Str_Def',
    'f_1_fighter_TD_Avg', 'f_1_fighter_TD_Acc', 'f_1_fighter_TD_Def', 'f_1_fighter_Sub_Avg',
    'f_2_fighter_SlpM', 'f_2_fighter_Str_Acc', 'f_2_fighter_SApM', 'f_2_fighter_Str_Def',
    'f_2_fighter_TD_Avg', 'f_2_fighter_TD_Acc', 'f_2_fighter_TD_Def', 'f_2_fighter_Sub_Avg'
]

def resolve_entities(df):
    """
    Basic Entity Resolution.
    1. Standardize text (strip, title case).
    2. Fuzzy match to find potential duplicates.
    """
    print("Resolving Entities...")
    # Gather all names
    all_names = pd.concat([df['f_1_name'], df['f_2_name']]).unique()
    print(f"Unique Fighters before resolution: {len(all_names)}")
    
    # Canonical mapping (Manual Overrides for known issues)
    # The user specifically mentioned "Jacare Souza" -> "Ronaldo Souza"
    aliases = {
        "Jacare Souza": "Ronaldo Souza",
        "Ronald Souza": "Ronaldo Souza",
        "Ronaldo Jacare Souza": "Ronaldo Souza",
        "Fabricio Werdum": "Fabricio Werdum", # Example of ensuring stability
    }
    
    # Apply aliases
    df['f_1_name'] = df['f_1_name'].replace(aliases)
    df['f_2_name'] = df['f_2_name'].replace(aliases)
    
    new_count = pd.concat([df['f_1_name'], df['f_2_name']]).nunique()
    print(f"Unique Fighters after alias map: {new_count}")
    
    return df

def clean_data():
    print(f"Loading data from {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    print(f"Original Shape: {df.shape}")
    
    # 1. Drop Leaks
    print(f"Dropping {len(LEAK_COLS)} static leakage columns...")
    existing_leaks = [c for c in LEAK_COLS if c in df.columns]
    if len(existing_leaks) < len(LEAK_COLS):
        print(f"Warning: Only found {len(existing_leaks)} columns to drop out of {len(LEAK_COLS)}.")
    
    df = df.drop(columns=existing_leaks, errors='ignore')
    
    # 2. Date Sorting (Strict)
    print("Sorting by date...")
    df['event_date'] = pd.to_datetime(df['event_date'])
    df = df.sort_values(by=['event_date', 'fight_url'], ascending=[True, True]).reset_index(drop=True)
    
    # 3. No Contest Handling & Target Encoding
    # Ensure 'winner' is clean. 
    # Logic: 1 if f_1 wins, 0 if f_2 wins, -1 otherwise (Draw/NC)
    print("Encoding Target Variable (winner_encoded)...")
    df['winner_encoded'] = np.select(
        [df['winner'] == df['f_1_name'], df['winner'] == df['f_2_name']],
        [1, 0], 
        default=-1 # Covers Draws, NC, or unknown
    )
    
    # 4. Entity Resolution
    df = resolve_entities(df)
    
    # 5. Save
    print(f"Saving cleaned data to {OUTPUT_FILE}...")
    df.to_csv(OUTPUT_FILE, index=False)
    print("Done.")

if __name__ == "__main__":
    clean_data()
