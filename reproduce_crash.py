import pandas as pd
from catboost import CatBoostClassifier

def reproduce():
    print("Loading debug data...")
    df = pd.read_csv('debug_calib_2010-04-11.csv')
    
    y = df['target']
    X = df.drop(columns=['target'])
    
    print(f"Data Shape: {X.shape}")
    print("Dtypes:")
    print(X.dtypes)
    
    # Force ALL to numeric and drop anything else
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce').fillna(-1).astype(float)
        
    print("Sanitized Dtypes:")
    print(X.dtypes)
    
    # Check Target
    print(f"Target Unique: {y.unique()}")
    print(f"Target Dtype: {y.dtype}")
    
    from catboost import Pool
    train_pool = Pool(X, y)
    print("Pool created successfully.")
    
    model = CatBoostClassifier(iterations=10, thread_count=1, verbose=True)
    print("Attempting fit...")
    model.fit(train_pool)
    print("✅ Fit Success!")

if __name__ == "__main__":
    reproduce()
