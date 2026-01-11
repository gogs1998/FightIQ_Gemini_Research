import pandas as pd

def check_raw_variation():
    try:
        df = pd.read_csv('d:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_silver.csv', usecols=['f_1_name', 'f_1_sig_strikes_succ'])
        
        # Check specific fighter
        fighter = "Jim Miller"
        sub = df[df['f_1_name'] == fighter]
        
        print(f"Stats for {fighter} (Head 5):")
        print(sub['f_1_sig_strikes_succ'].head(5).tolist())
        
        if sub['f_1_sig_strikes_succ'].nunique() > 1:
            print("✅ 'sig_strikes_succ' varies (Per-Fight Data). SAFE.")
        else:
            print("❌ 'sig_strikes_succ' is static. LEAK.")
            
    except Exception as e:
        print(e)

if __name__ == "__main__":
    check_raw_variation()
