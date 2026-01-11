import pandas as pd

FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_featured.csv'

def check():
    df = pd.read_csv(FILE)
    print(f"Total Rows: {len(df)}")
    print(f"Total Columns: {len(df.columns)}")
    
    # Check Odds
    if 'f_1_odds' in df.columns:
        odds_count = df['f_1_odds'].notna().sum()
        print(f"Rows with Odds (f_1_odds): {odds_count}")
        # Check for -1 or 0 if they are filled
        valid_odds = df[(df['f_1_odds'] > 1) & (df['f_2_odds'] > 1)]
        print(f"Rows with Valid Odds (>1.0): {len(valid_odds)}")
    else:
        print("Column 'f_1_odds' not found.")

    # Check Features used in Boruta
    boruta_feats = [
        'f_1_striking_elo', 'f_1_grappling_elo', 
        'f_2_striking_elo', 'f_1_age', 'f_2_age',
        'f_1_fighter_reach_cm', 'f_2_fighter_reach_cm', 
        'f_1_bmi', 'f_2_bmi', 'f_1_sos'
    ]
    print(f"\nBoruta Selected Features ({len(boruta_feats)}):")
    print(boruta_feats)

if __name__ == "__main__":
    check()
