import pandas as pd
import numpy as np

# Mock data creation to test the logic exactly as it is in the notebook
def test_rolling_logic():
    print("Testing Rolling Logic...")
    data = {
        'fighter': ['A', 'A', 'A', 'A', 'A'],
        'event_date': pd.to_datetime(['2020-01-01', '2020-02-01', '2020-03-01', '2020-04-01', '2020-05-01']),
        'is_winner': [1, 0, 1, 1, 0] # Wins: Tilde (W), False (L), W, W, L
    }
    df = pd.DataFrame(data)
    
    # Notebook logic replica
    g = df.sort_values('event_date').reset_index(drop=True)
    n_rows = len(g)
    is_win = g['is_winner'].to_numpy(dtype=int)
    
    def cumsum_with_zero(x):
        cs = np.empty(n_rows + 1, dtype=int)
        cs[0] = 0
        cs[1:] = x.cumsum()
        return cs
        
    cs_win = cumsum_with_zero(is_win)
    
    # Test window of 1 (Last fight)
    n = 1
    idx = np.arange(n_rows)
    prev_idx = np.maximum(0, idx - n) # [0, 0, 1, 2, 3]
    
    # wins_1[0] = cs_win[0] - cs_win[0] = 0 - 0 = 0 (Correct, no history)
    # wins_1[1] = cs_win[1] - cs_win[0] = 1 - 0 = 1 (Correct, won prev)
    # wins_1[2] = cs_win[2] - cs_win[1] = 1 - 1 = 0 (Correct, lost prev)
    # wins_1[3] = cs_win[3] - cs_win[2] = 2 - 1 = 1 (Correct, won prev)
    
    wins_n = cs_win[idx] - cs_win[prev_idx]
    
    print(f"Indices: {idx}")
    print(f"Prev Indices (n={n}): {prev_idx}")
    print(f"CS Win: {cs_win}")
    print(f"Wins Last {n}: {wins_n}")
    
    expected = np.array([0, 1, 0, 1, 1])
    if np.array_equal(wins_n, expected):
        print("✅ Rolling Logic is LEAK-FREE for Lag 1")
    else:
        print("❌ Rolling Logic LEAKS or is WRONG")

if __name__ == "__main__":
    test_rolling_logic()
