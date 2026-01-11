import pandas as pd
import numpy as np

def check_slpm_leaks():
    try:
        print("Loading Golden Data...")
        df = pd.read_csv('d:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_golden.csv')
        
        # Identify columns related to SLPM or Total Strikes
        candidates = [c for c in df.columns if 'slpm' in c.lower() or 'total_strikes' in c.lower() or 'sig_strikes' in c.lower()]
        
        print(f"Checking {len(candidates)} SLPM/Strike columns for static behavior...")
        
        leaks = []
        sample_fighters = df['f_1_name'].value_counts().head(5).index.tolist()
        
        for fighter in sample_fighters:
            f1_rows = df[df['f_1_name'] == fighter]
            
            for col in candidates:
                if col not in f1_rows.columns: continue
                # check f_1 vars
                if 'f_1' in col and 'diff' not in col: # Ignore diffs for now, focus on raw stats
                    vals = f1_rows[col].dropna()
                    if len(vals) > 5:
                        # Check if values change over time
                        if vals.nunique() == 1 and vals.iloc[0] != 0:
                            if col not in leaks:
                                leaks.append(col)
                                print(f"⚠️ LEAK: {col} = {vals.iloc[0]} for {fighter}")
                        
                        # Also check if it looks like a career total (monotonic increase is fine for 'total', but 'avg' should fluctuate)
                        # If 'Total Strikes' is CONSTANT, that's a huge leak (career total).
                        
    
        if not leaks:
            print("✅ SLPM and Strike stats are dynamic (safe).")
        else:
            print(f"❌ Found {len(leaks)} static Strike/SLPM columns.")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check_slpm_leaks()
