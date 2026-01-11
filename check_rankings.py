import pandas as pd
try:
    df = pd.read_csv('d:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_silver.csv', usecols=['event_date', 'f_1_name', 'f_2_name', 'f_1_ranking', 'f_2_ranking'])
    df['event_date'] = pd.to_datetime(df['event_date'])
    df = df.sort_values('event_date')
    
    fighter = "Connor McGregor" # Trying to find a fighter with ranking changes
    # Fuzzy match or just contains
    mask = df['f_1_name'].str.contains("McGregor", na=False) | df['f_2_name'].str.contains("McGregor", na=False)
    sub = df[mask]
    
    print(sub[['event_date', 'f_1_name', 'f_1_ranking', 'f_2_name', 'f_2_ranking']].head(20))
except Exception as e:
    print(e)
