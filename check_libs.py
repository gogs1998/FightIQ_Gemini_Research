try:
    import xgboost as xgb
    print("XGBoost: Available")
except ImportError:
    print("XGBoost: Missing")

try:
    import lightgbm as lgb
    print("LightGBM: Available")
except ImportError:
    print("LightGBM: Missing")
