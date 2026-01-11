import pandas as pd

def list_silver_columns():
    try:
        df = pd.read_csv('d:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_silver.csv', nrows=1)
        cols = df.columns.tolist()
        
        # We classify them crudely here
        raw_stats = [c for c in cols if '_r1' in c or '_r2' in c or '_r3' in c or '_r4' in c or '_r5' in c]
        profile_stats = [c for c in cols if c not in raw_stats and ('avg' in c.lower() or 'acc' in c.lower() or 'total' in c.lower() or 'slpm' in c.lower() or 'sapm' in c.lower() or 'str' in c.lower() or 'td' in c.lower()) and 'diff' not in c.lower()]
        
        print(f"Total Columns: {len(cols)}")
        print(f"Raw Round Stats (likely safe): {len(raw_stats)}")
        print(f"Potential Profile Leaks (to check): {len(profile_stats)}")
        
        print("\nPotential Leaks List:")
        for c in profile_stats:
            print(c)
            
    except Exception as e:
        print(e)

if __name__ == "__main__":
    list_silver_columns()
