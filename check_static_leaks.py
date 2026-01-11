import pandas as pd
import numpy as np

def check_static_leaks():
    try:
        print("Loading Silver Data...")
        df = pd.read_csv('d:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_silver.csv')
        
        # Focus on columns that might represent career totals/averages
        # We exclude 'height', 'reach', 'dob' which SHOULD be static (mostly)
        suspicious_keywords = ['win', 'loss', 'avg', 'total', 'acc', 'career', 'record']
        cols_to_check = [c for c in df.columns if any(k in c.lower() for k in suspicious_keywords)]
        
        # Also exclude the rolling cols we know we engineer later (though these are Silver, so maybe they exist?)
        # Silver usually has 'f_1_slpm' etc which might be static from the scraper
        
        print(f"Checking {len(cols_to_check)} suspicious columns for static values per fighter...")
        
        leaks = []
        
        # Group by fighter and check if these values vary over time
        # We'll just sample 5 prolific fighters to be fast
        sample_fighters = df['f_1_name'].value_counts().head(5).index.tolist()
        
        for fighter in sample_fighters:
            # Get all fights for this fighter (f_1 or f_2)
            f1_rows = df[df['f_1_name'] == fighter][cols_to_check]
            
            for col in cols_to_check:
                if col not in f1_rows.columns: continue
                
                # Check f_1 column for f_1 specific stats
                # (Ignoring f_2 columns when we are f_1)
                if 'f_1' in col:
                    vals = pd.to_numeric(f1_rows[col], errors='coerce').dropna()
                    if len(vals) > 3:
                        # If standard deviation is 0 (all same) AND value is not 0
                        if vals.std() == 0 and vals.mean() != 0:
                            if col not in leaks:
                                leaks.append(col)
                                print(f"⚠️ POTENTIAL LEAK: {col} is static ({vals.iloc[0]}) for {fighter} across {len(vals)} fights.")

        if not leaks:
            print("✅ No static 'career total' leaks found in inspected columns.")
        else:
            print(f"❌ Found {len(leaks)} static columns that might be leaks.")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check_static_leaks()
