import pandas as pd
import numpy as np

def check_bias():
    try:
        df = pd.read_csv('d:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_cleaned.csv')
        df['winner_encoded'] = np.select(
            [df['winner'] == df['f_1_name'], df['winner'] == df['f_2_name']],
            [1, 0], 
            default=-1
        )
        
        counts = df['winner_encoded'].value_counts()
        print("Win Counts:")
        print(counts)
        
        f1_wins = counts.get(1, 0)
        total = len(df)
        print(f"F1 Win Rate: {f1_wins/total:.2%}")
        
    except Exception as e:
        print(e)
if __name__ == "__main__":
    check_bias()
