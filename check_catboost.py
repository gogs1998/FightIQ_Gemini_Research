from catboost import CatBoostClassifier
import pandas as pd
import numpy as np

def check():
    print("Checking CatBoost...")
    X = pd.DataFrame(np.random.rand(100, 5), columns=[f'f{i}' for i in range(5)])
    y = np.random.randint(0, 2, 100)
    
    model = CatBoostClassifier(iterations=10, verbose=False)
    try:
        model.fit(X, y)
        print("✅ CatBoost Fit Success")
        preds = model.predict_proba(X)
        print(f"✅ Predict Success. Shape: {preds.shape}")
    except Exception as e:
        print(f"❌ CatBoost Failed: {e}")

if __name__ == "__main__":
    check()
