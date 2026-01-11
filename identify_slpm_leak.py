import pandas as pd
import numpy as np

def identify_slpm_leak():
    try:
        print("Loading Golden Data...")
        df = pd.read_csv('d:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_golden.csv')
        
        candidates = [c for c in df.columns if 'slpm' in c.lower() or 'total_strikes' in c.lower() or 'sig_strikes' in c.lower()]
        
        leaks = []
        sample_fighters = df['f_1_name'].value_counts().head(5).index.tolist()
        
        for fighter in sample_fighters:
            f1_rows = df[df['f_1_name'] == fighter]
            for col in candidates:
                if col not in f1_rows.columns: continue
                if 'f_1' in col and 'diff' not in col:
                    vals = f1_rows[col].dropna()
                    if len(vals) > 5:
                        if vals.nunique() == 1 and vals.iloc[0] != 0:
                            if col not in leaks:
                                leaks.append(col)
                                print(f"⚠️ LEAK: {col} = {vals.iloc[0]} for {fighter}")

        print(f"\nFinal Leaked SLPM/Strike Columns ({len(leaks)}):")
        for l in leaks:
            print(f"- {l}")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    identify_slpm_leak()
