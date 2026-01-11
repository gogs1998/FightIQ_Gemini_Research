import pandas as pd

def verify_clean():
    try:
        df = pd.read_csv('d:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_cleaned.csv')
        
        # Check Leaks
        leaks = ['f_1_fighter_SlpM', 'f_1_fighter_Str_Acc']
        found = [c for c in leaks if c in df.columns]
        
        if not found:
            print("✅ Leaks successfully dropped.")
        else:
            print(f"❌ Leaks still present: {found}")
            
        # Check Sorting
        # Simply check if dates are non-decreasing
        df['event_date'] = pd.to_datetime(df['event_date'])
        if df['event_date'].is_monotonic_increasing:
            print("✅ Data is chronologically sorted.")
        else:
            print("❌ Data is NOT sorted.")
            
    except Exception as e:
        print(e)

if __name__ == "__main__":
    verify_clean()
