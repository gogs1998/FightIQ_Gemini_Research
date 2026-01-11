import pandas as pd
import numpy as np

def identify_golden_leaks():
    try:
        print("Loading Golden Data...")
        df = pd.read_csv('d:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_golden.csv')
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        perf_keywords = ['win', 'loss', 'avg', 'acc', 'total', 'count', 'ko', 'sub', 'strike', 'defense']
        exclude = ['height', 'reach', 'dob', 'age', 'id', 'fight_id']
        
        candidates = [c for c in numeric_cols if any(k in c.lower() for k in perf_keywords) and not any(x in c.lower() for x in exclude)]
        
        leaks = []
        sample_fighters = df['f_1_name'].value_counts().head(5).index.tolist()
        
        for fighter in sample_fighters:
            f1_rows = df[df['f_1_name'] == fighter]
            for col in candidates:
                if col not in f1_rows.columns: continue
                if 'f_1' in col:
                    vals = f1_rows[col].dropna()
                    if len(vals) > 5:
                        if vals.nunique() == 1 and vals.iloc[0] != 0:
                            if col not in leaks:
                                leaks.append(col)
                                print(f"⚠️ GOLDEN LEAK: {col} = {vals.iloc[0]} for {fighter}")

        print(f"\nFinal Leaked Columns in GOLDEN ({len(leaks)}):")
        for l in leaks:
            print(f"- {l}")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    identify_golden_leaks()
