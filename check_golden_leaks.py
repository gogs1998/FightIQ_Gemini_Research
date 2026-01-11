import pandas as pd
import numpy as np

def check_golden_leaks():
    try:
        print("Loading Golden Data...")
        # Assuming the file name based on the directory listing from earlier
        df = pd.read_csv('d:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_golden.csv')
        
        print(f"Golden Data Shape: {df.shape}")
        
        # We need to be careful. The Golden data SHOULD have static columns like DOB, Height, Reach.
        # We want to find static columns that look like Performance Metrics.
        
        # Filter for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Keywords for performance
        perf_keywords = ['win', 'loss', 'avg', 'acc', 'total', 'count', 'ko', 'sub', 'strike', 'defense']
        # Exclude known static physical traits
        exclude = ['height', 'reach', 'dob', 'age', 'id', 'fight_id']
        
        candidates = [c for c in numeric_cols if any(k in c.lower() for k in perf_keywords) and not any(x in c.lower() for x in exclude)]
        
        print(f"Checking {len(candidates)} performance columns for static behavior...")
        
        leaks = []
        sample_fighters = df['f_1_name'].value_counts().head(5).index.tolist()
        
        for fighter in sample_fighters:
            # We must be careful because in Golden data, rows might be duplicated or structured differently
            # The notebook output had 'fighter' column for the long format, but Golden CSV is likely wide (f_1/f_2)
            
            f1_rows = df[df['f_1_name'] == fighter]
            
            for col in candidates:
                if col not in f1_rows.columns: continue
                # Only check f_1 vars for f_1
                if 'f_1' in col:
                    vals = f1_rows[col].dropna()
                    if len(vals) > 5:
                        # Check strict staticness
                        if vals.nunique() == 1 and vals.iloc[0] != 0:
                            if col not in leaks:
                                leaks.append(col)
                                print(f"⚠️ GOLDEN LEAK: {col} = {vals.iloc[0]} for {fighter}")

        if not leaks:
            print("✅ Golden Data is clean of static performance leaks.")
        else:
            print(f"❌ Found {len(leaks)} static leaks in Golden Data.")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check_golden_leaks()
