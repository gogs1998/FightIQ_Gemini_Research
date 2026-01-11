import pandas as pd
try:
    df = pd.read_csv('d:/AntiGravity/FightIQ_Gemini_Reseacrch/data/UFC_full_data_silver.csv', usecols=['event_date', 'f_1_name', 'f_2_name', 'f_1_ranking', 'f_2_ranking', 'f_1_odds', 'f_2_odds'])
    df['event_date'] = pd.to_datetime(df['event_date'])
    df = df.sort_values('event_date')
    
    # Check McGregor (known career trajectory)
    mask = df['f_1_name'].str.contains("Conor McGregor", na=False) | df['f_2_name'].str.contains("Conor McGregor", na=False)
    sub = df[mask].copy()
    
    with open('rankings_check.txt', 'w', encoding='utf-8') as f:
        f.write(sub[['event_date', 'f_1_name', 'f_1_ranking', 'f_2_name', 'f_2_ranking', 'f_1_odds', 'f_2_odds']].to_string())
    print("Done writing to rankings_check.txt")

except Exception as e:
    print(e)
