import pandas as pd
df = pd.read_csv('d:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_featured.csv', nrows=1)
with open('columns.txt', 'w') as f:
    f.write('\n'.join(df.columns.tolist()))
