import pandas as pd

FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_featured.csv'

def check():
    try:
        df = pd.read_csv(FILE)
        cols = ['f_1_bmi', 'f_2_bmi', 'f_1_sos', 'f_2_sos']
        print(df[cols].describe())
        
        # Check for zeros specifically
        for c in cols:
            zeros = (df[c] == 0).sum()
            print(f"{c}: {zeros} zeros ({zeros/len(df):.1%})")
            
    except Exception as e:
        print(e)

if __name__ == "__main__":
    check()
