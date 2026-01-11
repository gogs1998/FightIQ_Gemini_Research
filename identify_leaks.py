import pandas as pd
import numpy as np

def identify_leaks():
    try:
        print("Loading Silver Data...")
        df = pd.read_csv('d:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_silver.csv')
        
        suspicious_keywords = ['win', 'loss', 'avg', 'total', 'acc', 'career', 'record']
        cols_to_check = [c for c in df.columns if any(k in c.lower() for k in suspicious_keywords)]
        
        sample_fighters = df['f_1_name'].value_counts().head(5).index.tolist()
        
        leaks = []
        
        for fighter in sample_fighters:
            f1_rows = df[df['f_1_name'] == fighter][cols_to_check]
            for col in cols_to_check:
                if col not in f1_rows.columns: continue
                if 'f_1' in col:
                    vals = pd.to_numeric(f1_rows[col], errors='coerce').dropna()
                    if len(vals) > 3:
                        if vals.std() == 0 and vals.mean() != 0:
                            if col not in leaks:
                                leaks.append(col)
                                print(f"⚠️ LEAK: {col} = {vals.iloc[0]} for {fighter}")

        print(f"\nFinal Leaked Columns List ({len(leaks)}):")
        for l in leaks:
            print(f"- {l}")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    identify_leaks()
