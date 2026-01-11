import pandas as pd

FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_cleaned.csv'

def check():
    df = pd.read_csv(FILE, nrows=5)
    print(df.columns.tolist())

if __name__ == "__main__":
    check()
