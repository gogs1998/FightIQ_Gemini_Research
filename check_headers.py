import pandas as pd
try:
    df = pd.read_csv(FILE = r'd:/AntiGravity/FightIQ_Gemini_Reseacrch/data/model_predictions.csv'
, nrows=5)
    print("Headers:", df.columns.tolist())
    print("\nSample Data:\n", df.head(1).T)
except Exception as e:
    print(e)
