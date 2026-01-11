import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add parent dir to path to import main
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import calculate_kelly, feature_engineering

def test_kelly_criterion():
    # Case 1: Even money odds (2.0), 55% prob. Edge = 5%.
    # b=1, q=0.45. f* = (1*0.55 - 0.45)/1 = 0.10.
    # We use 1/8 kelly, so 0.10 * 0.125 = 0.0125
    assert abs(calculate_kelly(0.55, 2.0) - 0.0125) < 0.0001

    # Case 2: Negative Edge. Prob 40%, Odds 2.0.
    # f* should be negative, clipped to 0.
    assert calculate_kelly(0.40, 2.0) == 0.0

    # Case 3: Huge Edge. Prob 90%, Odds 2.0.
    # f* = 0.8. 1/8 = 0.1.
    assert abs(calculate_kelly(0.90, 2.0) - 0.1) < 0.0001

def test_feature_engineering():
    # Mock DF
    data = {
        'event_date': ['2023-01-01'],
        'f_1_fighter_dob': ['1990-01-01'],
        'f_2_fighter_dob': ['1995-01-01'],
        'f_1_striking_elo': [1500],
        'f_2_striking_elo': [1400],
        'f_1_grappling_elo': [1500],
        'f_2_grappling_elo': [1500],
        'f_1_fighter_reach_cm': [180],
        'f_2_fighter_reach_cm': [170],
        # other cols needed for sanitization loop
        'f_1_bmi': [25], 'f_2_bmi': [25], 'f_1_sos': [0.5], 'f_2_sos': [0.5]
    }
    df = pd.DataFrame(data)
    
    df_eng = feature_engineering(df)
    
    # Check Age Diff (approx 5 years)
    assert abs(df_eng['diff_age'].iloc[0] - 5.0) < 0.1
    # Check Striking Diff (100)
    assert df_eng['diff_striking_elo'].iloc[0] == 100
    # Check Reach Diff (10)
    assert df_eng['diff_reach'].iloc[0] == 10
